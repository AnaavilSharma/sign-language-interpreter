"""Reverse channel, step 1: English text -> plan of glosses we can show, plus fingerspelling.

A deterministic matcher finds what to show: longest known phrase first, small words skipped,
other words fingerspelled ("#RAVI"). The local LLM may only put those same items into sign
order (question words last); a reply that adds, drops or changes any item is discarded.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable

from inference.sentence import FUNCTION_WORDS, _ollama

SYSTEM = (
    "Convert English into a sequence of Indian Sign Language glosses. Use ONLY glosses from the "
    "allowed list, in sign language order (question words last). Drop small words. Any name or "
    "word with no gloss is fingerspelled as # followed by the word in capitals, e.g. #RAVI."
)
SCHEMA = {
    "type": "object",
    "properties": {"glosses": {"type": "array", "items": {"type": "string"}}},
    "required": ["glosses"],
}


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())[:40]


def match(text: str, vocab: set[str]) -> list[str]:
    toks, out, i = words(text), [], 0
    longest = max((len(g.split()) for g in vocab), default=1)
    while i < len(toks):
        for n in range(min(longest, len(toks) - i), 0, -1):
            g = " ".join(toks[i : i + n])
            if g in vocab:
                out.append(g)
                i += n
                break
        else:
            w = toks[i]
            if w not in FUNCTION_WORDS:
                out.append("#" + re.sub(r"[^a-z]", "", w).upper())
            i += 1
    return [x for x in out if x != "#"]


def valid(plan: object, text: str, vocab: set[str]) -> bool:
    if not isinstance(plan, list) or not plan or len(plan) > 40:
        return False
    src = set(words(text))
    for x in plan:
        if not isinstance(x, str):
            return False
        if x.startswith("#"):
            if x[1:].lower() not in src or not x[1:].isalpha():
                return False  # may only spell words the person actually said
        elif x not in vocab:
            return False
    return True


class TextToGloss:
    def __init__(
        self,
        vocab: set[str],
        model: str = "qwen2.5:1.5b",
        url: str = "http://localhost:11434/api/chat",
        timeout: float = 2.0,
        transport: Callable[[str, dict, float], str] = _ollama,
        use_llm: bool = True,
    ) -> None:
        self.vocab, self.model, self.url, self.timeout = vocab, model, url, timeout
        self.transport, self.use_llm = transport, use_llm

    def convert(self, text: str) -> tuple[list[str], str]:
        """Returns (plan, source) with source "llm" or "match"."""
        text = text.strip()[:300]
        fallback = match(text, self.vocab)
        if not self.use_llm or not text:
            return fallback, "match"
        allowed = ", ".join(sorted(self.vocab))
        body = {
            "model": self.model,
            "stream": False,
            "keep_alive": "30m",
            "format": SCHEMA,
            "options": {"temperature": 0},
            "messages": [
                {"role": "system", "content": f"{SYSTEM}\nAllowed glosses: {allowed}"},
                {"role": "user", "content": f"{text}\nItems to order: {json.dumps(fallback)}"},
            ],
        }
        try:
            plan = json.loads(self.transport(self.url, body, self.timeout))["glosses"]
        except Exception:
            return fallback, "match"
        if not valid(plan, text, self.vocab) or sorted(plan) != sorted(fallback):
            return fallback, "match"  # the LLM may reorder, never add, drop or change
        return [str(x) for x in plan], "llm"
