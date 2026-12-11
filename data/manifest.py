"""Landmark cache manifest: one row per sample, one compressed .npz (key "landmarks") per sample."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np


@dataclass
class Sample:
    sample_id: str
    path: str  # relative to the manifest's folder
    language: str
    gloss: str
    signer_id: str
    source: str
    licence: str
    n_frames: int


FIELDS = [f.name for f in fields(Sample)]


def read_manifest(path: str | Path) -> list[Sample]:
    with open(path, newline="") as f:
        return [
            Sample(**{**r, "n_frames": int(r["n_frames"])})  # type: ignore[arg-type]
            for r in csv.DictReader(f)
        ]


def append_samples(path: str | Path, samples: list[Sample]) -> None:
    path = Path(path)
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(asdict(s) for s in samples)


def save_landmarks(root: str | Path, rel: str, landmarks: np.ndarray) -> None:
    p = Path(root) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, landmarks=landmarks.astype(np.float32))


def load_landmarks(root: str | Path, rel: str) -> np.ndarray:
    with np.load(Path(root) / rel) as z:
        return z["landmarks"]
