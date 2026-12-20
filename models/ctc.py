"""CTC decoding and word error rate."""

from __future__ import annotations

import numpy as np


def ctc_greedy(logprobs: np.ndarray, length: int | None = None) -> list[int]:
    """(T, 1 + n) -> gloss indices (0-based, blank removed, repeats collapsed)."""
    best = logprobs[: length or len(logprobs)].argmax(-1)
    out, prev = [], 0
    for b in best.tolist():
        if b != prev and b != 0:
            out.append(b - 1)
        prev = b
    return out


def edit_distance(a: list, b: list) -> int:
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]


def wer(refs: list[list], hyps: list[list]) -> float:
    """Word (gloss) error rate over a corpus: edits / reference words."""
    n = sum(len(r) for r in refs)
    return sum(edit_distance(r, h) for r, h in zip(refs, hyps, strict=True)) / max(n, 1)
