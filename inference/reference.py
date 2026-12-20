"""Reference sign library for the reverse channel (landmarks only, no video).

For every gloss the exported model knows, keep the dataset clip the model recognises most
confidently, trimmed to the frames with a visible hand. Saved to assets/reference/<lang>/ with
an index.json recording each clip's source and licence (INCLUDE: CC BY 4.0, attribution).
Usage: python -m inference.reference --manifest cache/landmarks/include/manifest.csv \
         --model artifacts/isl_isolated --out assets/reference/isl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.manifest import Sample, load_landmarks, read_manifest
from data.preprocess import canonicalize, select_points
from inference.pipeline import OnnxClassifier


def trim(pts: np.ndarray, margin: int = 3) -> np.ndarray:
    hand = ~np.isnan(pts[:, :42, 0]).all(1)
    if not hand.any():
        return pts
    i, j = np.flatnonzero(hand)[[0, -1]]
    return pts[max(0, i - margin) : j + margin + 1]


def build(manifest: str, model: str, out: str) -> dict[str, dict[str, object]]:
    clf = OnnxClassifier(model)
    want = {g: i for i, g in enumerate(clf.labels)}
    root = Path(manifest).parent
    best: dict[str, tuple[float, np.ndarray, Sample]] = {}
    for s in read_manifest(manifest):
        if s.gloss not in want:
            continue
        pts = canonicalize(select_points(load_landmarks(root, s.path)))
        p = float(clf.predict_points(pts)[want[s.gloss]])
        if s.gloss not in best or p > best[s.gloss][0]:
            best[s.gloss] = (p, pts, s)
    d = Path(out)
    d.mkdir(parents=True, exist_ok=True)
    index = {}
    for g, (p, pts, smp) in sorted(best.items()):
        f = g.replace(" ", "_") + ".npz"
        np.savez_compressed(d / f, pts=trim(pts).astype(np.float16))
        index[g] = {
            "file": f,
            "confidence": round(p, 3),
            "source": f"{smp.source}:{smp.path}",
            "licence": smp.licence,
        }
    (d / "index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n")
    return index


def load(d: str | Path) -> dict[str, np.ndarray]:
    d = Path(d)
    if not (d / "index.json").exists():
        return {}
    index = json.loads((d / "index.json").read_text())
    return {g: np.load(d / v["file"])["pts"].astype(np.float32) for g, v in index.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    idx = build(a.manifest, a.model, a.out)
    for g, v in idx.items():
        print(f"{g:20s} {v['confidence']:.3f}  {v['source']}")


if __name__ == "__main__":
    main()
