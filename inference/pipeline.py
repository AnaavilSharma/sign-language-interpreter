"""Real-time isolated-sign pipeline: raw landmark frames in, accepted predictions out."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnxruntime as ort

from data.preprocess import build_features, canonicalize, fit_length, normalize, select_points
from inference.segmentation import Accepted, MotionSegmenter, PredictionSmoother, SegmenterConfig


class OnnxClassifier:
    def __init__(self, model_dir: str | Path, int8: bool = True, threads: int = 2) -> None:
        d = Path(model_dir)
        card = json.loads((d / "card.json").read_text())
        self.labels: list[str] = json.loads((d / "labels.json").read_text())
        self.max_len: int = card["max_len"]
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        path = d / ("model.int8.onnx" if int8 else "model.onnx")
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

    def predict_points(self, pts: np.ndarray) -> np.ndarray:
        """Selected points (T, 73, 2) -> class probabilities."""
        x, m = fit_length(*build_features(normalize(canonicalize(pts))), self.max_len)
        out: np.ndarray = self.sess.run(None, {"x": x[None], "mask": m[None]})[0][0]
        return out

    def warm_up(self, n: int = 5) -> None:
        pts = np.random.default_rng(0).random((30, 73, 2)).astype(np.float32)
        for _ in range(n):
            self.predict_points(pts)


class Resampler:
    """Turns frames arriving at any rate into a steady stream at the training frame rate.

    The segmenter and the velocity features count frames, so a browser running MediaPipe at
    12 FPS would otherwise look like signing at double speed.
    """

    def __init__(self, fps: float = 25.0, max_gap_ms: float = 1000.0) -> None:
        self.dt, self.max_gap = 1000.0 / fps, max_gap_ms
        self.prev: tuple[float, np.ndarray] | None = None
        self.next_t = 0.0

    def push(self, t_ms: float, x: np.ndarray) -> list[np.ndarray]:
        if self.prev is None or t_ms - self.prev[0] > self.max_gap:  # start, or tab was hidden
            self.prev, self.next_t = (t_ms, x), t_ms + self.dt
            return [x]
        t0, x0 = self.prev
        if t_ms <= t0:
            return []
        out = []
        while self.next_t <= t_ms:
            a = (self.next_t - t0) / (t_ms - t0)
            y = x0 + a * (x - x0)
            gap = np.isnan(y)  # a point seen on only one side: take the nearer frame's value
            y[gap] = (x if a >= 0.5 else x0)[gap]
            out.append(y)
            self.next_t += self.dt
        self.prev = (t_ms, x)
        return out


@dataclass
class FrameResult:
    top3: list[tuple[str, float]] = field(default_factory=list)  # last segment's top 3
    accepted: Accepted | None = None
    signing: bool = False
    model_ms: float = 0.0


class LiveRecognizer:
    def __init__(
        self, clf: OnnxClassifier, seg: SegmenterConfig | None = None, threshold: float = 0.5
    ) -> None:
        self.clf = clf
        self.segmenter = MotionSegmenter(seg)
        self.smoother = PredictionSmoother(threshold)
        self.top3: list[tuple[str, float]] = []

    def push(self, raw_frame: np.ndarray, now_s: float | None = None) -> FrameResult:
        """raw_frame: one (543, 3) landmark frame, NaN where missing."""
        seg = self.segmenter.push(select_points(raw_frame[None])[0])
        res = FrameResult(top3=self.top3, signing=self.segmenter.active)
        if seg is None:
            return res
        t0 = time.perf_counter()
        p = self.clf.predict_points(seg)
        res.model_ms = (time.perf_counter() - t0) * 1000
        best = np.argsort(p)[::-1][:3]
        self.top3 = res.top3 = [(self.clf.labels[i], float(p[i])) for i in best]
        label, conf = self.top3[0]
        res.accepted = self.smoother.accept(label, conf, time.time() if now_s is None else now_s)
        return res
