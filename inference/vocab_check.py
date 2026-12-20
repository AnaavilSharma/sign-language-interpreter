"""Vocabulary check between recognition and speech.

Each accepted sign arrives with the model's top candidates. We rescore them with a bigram prior
built from the language's example phrases (configs/lang/*.yaml `phrases:`), drop signs that are
too uncertain, map labels to their spoken form (`spoken:`), and only then hand a sentence to
text-to-speech. Pure Python on a handful of numbers: microseconds per sign.
"""

from __future__ import annotations

import math
import platform
import shutil
import subprocess
from collections import Counter
from dataclasses import dataclass, field


@dataclass
class Checked:
    word: str  # spoken form
    label: str  # chosen model label
    original: str  # model's own top-1
    confidence: float

    @property
    def changed(self) -> bool:
        return self.label != self.original


@dataclass
class VocabChecker:
    vocabulary: set[str]
    phrases: list[str] = field(default_factory=list)
    spoken: dict[str, str] = field(default_factory=dict)
    weight: float = 0.5  # how much the phrase prior counts against the model's probability
    min_conf: float = 0.25  # below this (after rescoring) the sign is dropped, not spoken

    def __post_init__(self) -> None:
        self.bigrams: Counter[tuple[str, str]] = Counter()
        self.unigrams: Counter[str] = Counter()
        for ph in self.phrases:
            toks = ["<s>", *[t.strip().lower() for t in ph.split("|")]]
            self.unigrams.update(toks[:-1])
            self.bigrams.update(zip(toks, toks[1:], strict=False))
        self.prev = "<s>"

    def _prior(self, w: str) -> float:
        v = len(self.vocabulary) or 1  # add-one smoothing: unseen pairs are allowed, just rarer
        return (self.bigrams[(self.prev, w)] + 1) / (self.unigrams[self.prev] + v)

    def check(self, candidates: list[tuple[str, float]]) -> Checked | None:
        """candidates: [(label, prob)] best first. Returns None when nothing is safe to say."""
        cands = [(lab, p) for lab, p in candidates if lab.lower() in self.vocabulary]
        if not cands:
            return None
        best_lab, best_p = max(
            cands,
            key=lambda c: math.log(max(c[1], 1e-6))
            + self.weight * math.log(self._prior(c[0].lower())),
        )
        if best_p < self.min_conf:
            return None
        self.prev = best_lab.lower()
        return Checked(self.spoken.get(best_lab, best_lab), best_lab, candidates[0][0], best_p)

    def reset(self) -> None:
        self.prev = "<s>"


def from_language_config(cfg: dict, labels: list[str]) -> VocabChecker:
    return VocabChecker(
        vocabulary={lab.lower() for lab in labels},
        phrases=list(cfg.get("phrases", [])),
        spoken={str(k): str(v) for k, v in (cfg.get("spoken") or {}).items()},
    )


def speak(text: str) -> subprocess.Popen[bytes] | None:
    """Offline system voice, in the background so the video loop never waits.
    shortcut: macOS `say` / espeak-ng; Piper voices (English + Hindi) replace this in Phase 4."""
    cmd = "say" if platform.system() == "Darwin" else "espeak-ng"
    if not text or shutil.which(cmd) is None:
        return None
    return subprocess.Popen([cmd, text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
