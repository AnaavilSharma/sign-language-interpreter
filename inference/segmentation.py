"""Sign boundary detection from hand motion energy, and prediction smoothing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from data import layout as L


@dataclass
class SegmenterConfig:
    start_energy: float = 0.025  # motion (shoulder widths per frame) needed to start a sign
    end_energy: float = 0.012  # lower than start: hysteresis
    start_frames: int = 2
    # 480 ms of stillness at 25 FPS ends a sign. INCLUDE signers hold for 6-8 frames inside
    # signs (HELLO, HOW ARE YOU), so 6 frames cut most signs in two (tuned on train/val, D30).
    end_frames: int = 12
    pre_roll: int = 4
    min_len: int = 8
    max_len: int = 90


def motion_energy(prev: np.ndarray | None, cur: np.ndarray) -> tuple[float, bool]:
    """Mean hand-point displacement between selected-point frames (73, 2), in shoulder widths."""
    hands = slice(0, 42)
    if not (~np.isnan(cur[hands, 0])).any():
        return 0.0, False
    sw = np.linalg.norm(cur[L.P_LSHOULDER] - cur[L.P_RSHOULDER])
    scale = sw if np.isfinite(sw) and sw > 1e-3 else 0.25
    if prev is None or np.isnan(prev[hands, 0]).all():
        return 1.0, True  # a hand entering the frame counts as motion
    d = np.linalg.norm(cur[hands] - prev[hands], axis=-1)
    d = d[np.isfinite(d)]
    return (float(d.mean() / scale) if len(d) else 0.0), True


class MotionSegmenter:
    """Feed one frame of selected points at a time; returns a finished segment or None."""

    def __init__(self, cfg: SegmenterConfig | None = None) -> None:
        self.cfg = cfg or SegmenterConfig()
        self.reset()

    def reset(self) -> None:
        self.history: list[np.ndarray] = []
        self.active = False
        self.above = self.below = 0
        self.start = 0
        self.prev: np.ndarray | None = None
        self.n = 0  # frames pushed so far
        self.last_span: tuple[int, int] = (0, 0)  # frame range [start, end) of the last segment

    def push(self, pts: np.ndarray) -> np.ndarray | None:
        c = self.cfg
        energy, hands = motion_energy(self.prev, pts)
        self.prev = pts
        self.history.append(pts)
        self.n += 1
        if not self.active:
            self.above = self.above + 1 if hands and energy >= c.start_energy else 0
            if self.above >= c.start_frames:
                self.active, self.below = True, 0
                self.start = max(0, len(self.history) - c.start_frames - c.pre_roll)
            elif len(self.history) > c.pre_roll + c.start_frames:
                self.history.pop(0)
            return None
        self.below = self.below + 1 if (not hands or energy < c.end_energy) else 0
        length = len(self.history) - self.start
        if self.below >= c.end_frames or length >= c.max_len:
            end = len(self.history) - self.below
            seg = np.stack(self.history[self.start : end])
            first = self.n - len(self.history)  # global index of history[0]
            self.last_span = (first + self.start, first + end)
            self.active, self.above = False, 0
            self.history = self.history[-1:]
            return seg if len(seg) >= c.min_len else None
        return None


@dataclass
class Accepted:
    label: str
    confidence: float


class PredictionSmoother:
    """Confidence threshold plus repeat suppression for segment-level predictions."""

    def __init__(self, threshold: float = 0.5, repeat_gap_s: float = 1.0) -> None:
        self.threshold, self.repeat_gap_s = threshold, repeat_gap_s
        self.last: tuple[str, float] | None = None

    def accept(self, label: str, confidence: float, now_s: float) -> Accepted | None:
        if confidence < self.threshold:
            return None
        if self.last and self.last[0] == label and now_s - self.last[1] < self.repeat_gap_s:
            self.last = (label, now_s)
            return None
        self.last = (label, now_s)
        return Accepted(label, confidence)
