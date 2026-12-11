"""Synthetic landmark clips for tests and pipeline smoke runs. NOT sign language data.

Each class is a fixed hand shape moving along a fixed path; signers vary in body size,
position, speed and handedness. Numbers measured on this data say nothing about real accuracy.

Usage: python -m data.synthetic --out cache/landmarks/synthetic --classes 10 --signers 8 --reps 12
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from data import layout as L
from data.manifest import Sample, append_samples, save_landmarks
from data.preprocess import mirror


@dataclass
class Signer:
    sid: str
    scale: float
    cx: float
    cy: float
    left_handed: bool
    speed: float


def make_signers(n: int, seed: int = 0) -> list[Signer]:
    r = np.random.default_rng(seed)
    return [
        Signer(
            f"syn{i:02d}",
            r.uniform(0.8, 1.2),
            r.uniform(0.4, 0.6),
            r.uniform(0.55, 0.7),
            bool(i % 4 == 3),
            r.uniform(0.8, 1.25),
        )
        for i in range(n)
    ]


def _class_params(c: int) -> dict[str, np.ndarray | float | bool]:
    r = np.random.default_rng(1000 + c)
    return {
        "shape": r.normal(0, 1, (21, 2)),
        "loc": np.array([r.uniform(-0.15, 0.1), r.uniform(-0.35, 0.05)]),
        "amp": np.array([r.uniform(0.02, 0.12), r.uniform(0.02, 0.12)]),
        "freq": r.uniform(0.5, 2.0),
        "phase": r.uniform(0, 2 * np.pi),
        "two_handed": bool(r.random() < 0.4),
    }


def generate_clip(c: int, signer: Signer, rng: np.random.Generator, pad: int = 4) -> np.ndarray:
    """One clip (T, 543, 3), hands absent for `pad` frames at each end."""
    p = _class_params(c)
    n = int(rng.integers(30, 55) / signer.speed)
    t = np.linspace(0, 1, n)
    s, centre = signer.scale, np.array([signer.cx, signer.cy])
    sel = np.full((n + 2 * pad, L.N_SEL, 2), np.nan, np.float32)

    w = 2 * np.pi * float(p["freq"])  # type: ignore[arg-type]
    path = np.stack([np.cos(w * t + p["phase"]), np.sin(2 * w * t)], 1) * p["amp"]
    wrist = centre + s * (p["loc"] + path)  # type: ignore[operator]
    hand = wrist[:, None] + s * 0.03 * p["shape"][None]  # type: ignore[index]
    sel[pad : pad + n, L.SL_RH] = hand
    if p["two_handed"]:
        lh = hand.copy()
        lh[..., 0] = 2 * centre[0] - lh[..., 0]
        sel[pad : pad + n, L.SL_LH] = lh

    body = sel[:, L.SL_POSE]
    for k, (dx, dy) in zip(
        L.POSE_IDX,
        [
            (0, -0.3),
            (0.12, 0),
            (-0.12, 0),
            (0.18, 0.15),
            (-0.18, 0.15),
            (0.15, 0.3),
            (-0.15, 0.3),
            (0.1, 0.5),
            (-0.1, 0.5),
        ],
        strict=True,
    ):
        body[:, L.POSE_IDX.index(k)] = centre + s * np.array([dx, dy])
    face_r = np.random.default_rng(7)
    sel[:, L.SL_FACE] = centre + s * (np.array([0, -0.3]) + face_r.normal(0, 0.04, (22, 2)))

    sel += rng.normal(0, 0.002, sel.shape).astype(np.float32)
    if signer.left_handed:
        sel = mirror(sel, centre_x=float(centre[0]))
    raw = np.full((len(sel), L.N_RAW, 3), np.nan, np.float32)
    raw[:, L.SELECTED, :2] = sel
    raw[:, L.SELECTED, 2] = 0.0
    raw[np.isnan(raw[..., 0])] = np.nan
    return raw


def write_dataset(out: Path, classes: int, signers: int, reps: int, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    rows = []
    for sg in make_signers(signers, seed):
        for c in range(classes):
            for k in range(reps):
                rel = f"{sg.sid}/c{c:03d}_{k:02d}.npz"
                clip = generate_clip(c, sg, rng)
                save_landmarks(out, rel, clip)
                rows.append(
                    Sample(
                        f"{sg.sid}_c{c}_{k}",
                        rel,
                        "synthetic",
                        f"sign_{c:03d}",
                        sg.sid,
                        "synthetic",
                        "n/a (generated)",
                        len(clip),
                    )
                )
    manifest = out / "manifest.csv"
    manifest.unlink(missing_ok=True)
    append_samples(manifest, rows)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="cache/landmarks/synthetic")
    ap.add_argument("--classes", type=int, default=10)
    ap.add_argument("--signers", type=int, default=8)
    ap.add_argument("--reps", type=int, default=12)
    a = ap.parse_args()
    print("wrote", write_dataset(Path(a.out), a.classes, a.signers, a.reps))


if __name__ == "__main__":
    main()
