"""Gloss sequence -> natural sentence, with a local LLM (Ollama) that is not trusted.

The model only rephrases: its output is parsed against a JSON schema and rejected if it adds a
content word not traceable to a recognised sign, or drops too many signs. On rejection, timeout
or any error the plain gloss text is used, so the conversation never stalls or crashes.
Defaults to qwen2.5:1.5b (Apache 2.0): about 0.2 s per sentence on an M3 CPU/GPU.
"""

from __future__ import annotations

import json
import re
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass

SYSTEM = (
    "You turn sign language glosses (sign-by-sign words, sign language word order) into one "
    "short, natural sentence in {langs}. Keep the meaning of every "
    "gloss. Add only small words such as {small}. Never add new "
    "meaning. Questions end with '?'."
)
SHOTS = [
    ("where toilet", "Where is the toilet?", "शौचालय कहाँ है?"),
    ("you name what", "What is your name?", "आपका नाम क्या है?"),
    ("i fever have", "I have a fever.", "मुझे बुखार है।"),
    ("doctor come when", "When will the doctor come?", "डॉक्टर कब आएंगे?"),
]
# Words the model may add without a sign behind them.
FUNCTION_WORDS = set(
    """a an the is are am was were be been will would can could do does did have has had
    to of in on at for from with by and or but so because if not no yes
    i me my mine you your yours he him his she her it its we us our they them their
    this that these those there here what where when who how why which
    please some any very much many more one
    don't doesn't didn't isn't aren't can't won't i'm you're it's""".split()
)
_GLOSS_OK = re.compile(r"^[a-z0-9' -]{1,40}$")
_DEVANAGARI = re.compile(r"^[ऀ-ॿ\s.,?!।]+$")


@dataclass
class Sentence:
    english: str
    hindi: str | None  # None when off (the default) or when it failed the script check
    glosses: list[str]
    source: str  # "llm" or "fallback"


def _related(word: str, gloss: str) -> bool:
    """Same word or a simple inflection/compound: 'needs'~'need', 'headache'~'head'."""
    n = min(len(word), len(gloss), 4)
    return word == gloss or (n >= 3 and (word.startswith(gloss[:n]) or gloss.startswith(word[:n])))


def faithful(english: str, glosses: list[str], min_coverage: float = 0.8) -> bool:
    toks = [t for g in glosses for t in g.split()]
    words = re.findall(r"[a-z']+", english.lower())
    if not words or len(english) > 200:
        return False
    for w in words:
        if w not in FUNCTION_WORDS and not any(_related(w, t) for t in toks):
            return False  # invented content
    content = [t for t in toks if t not in FUNCTION_WORDS] or toks
    covered = sum(any(_related(w, t) for w in words) for t in content)
    return covered / len(content) >= min_coverage


def fallback(glosses: list[str]) -> Sentence:
    text = " ".join(glosses)
    return Sentence(text[:1].upper() + text[1:], None, glosses, "fallback")


def _ollama(url: str, body: dict, timeout: float) -> str:
    req = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return str(json.load(r)["message"]["content"])


class SentenceBuilder:
    def __init__(
        self,
        model: str = "qwen2.5:1.5b",
        url: str = "http://localhost:11434/api/chat",
        timeout: float = 2.0,
        hindi: bool = False,  # opt-in: the 1.5B model's Hindi is often wrong (D37)
        transport: Callable[[str, dict, float], str] = _ollama,
    ) -> None:
        self.model, self.url, self.timeout, self.transport = model, url, timeout, transport
        self.hindi = hindi

    def build(self, glosses: list[str]) -> Sentence:
        # Input sanitising: glosses come from our own label list, but never trust them blindly.
        glosses = [g.strip().lower() for g in glosses if _GLOSS_OK.match(g.strip().lower())][:20]
        if not glosses:
            return fallback([])
        system = SYSTEM.format(
            langs="English and in Hindi (Devanagari)" if self.hindi else "English",
            small="is, the, a, my, your" + (", है, का, में" if self.hindi else ""),
        )
        keys = ["english", "hindi"] if self.hindi else ["english"]
        msgs = [{"role": "system", "content": system}]
        for g, e, h in SHOTS:
            msgs.append({"role": "user", "content": g})
            reply = json.dumps(dict(zip(keys, (e, h), strict=False)), ensure_ascii=False)
            msgs.append({"role": "assistant", "content": reply})
        msgs.append({"role": "user", "content": " ".join(glosses)})
        body = {
            "model": self.model,
            "stream": False,
            "keep_alive": "30m",
            "format": {
                "type": "object",
                "properties": {k: {"type": "string"} for k in keys},
                "required": keys,
            },
            "options": {"temperature": 0},
            "messages": msgs,
        }
        try:
            out = json.loads(self.transport(self.url, body, self.timeout))
            english, hindi = out["english"], out["hindi"] if self.hindi else ""
            if not isinstance(english, str) or not isinstance(hindi, str):
                return fallback(glosses)
        except Exception:  # timeout, server down, bad JSON: plain glosses, never a crash
            return fallback(glosses)
        english = english.strip()
        if not faithful(english, glosses):
            return fallback(glosses)
        hindi = hindi.strip()
        return Sentence(english, hindi if _DEVANAGARI.match(hindi) else None, glosses, "llm")

    def warm_up(self) -> None:
        self.build(["hello"])  # loads the model so the first real sentence is fast
