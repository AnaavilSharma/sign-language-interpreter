"""Google - American Sign Language Fingerspelling (Kaggle "asl-fingerspelling") -> landmarks.

Each parquet file holds many sequences in wide format (one row per frame, columns like
x_right_hand_0 ... z_face_467); train.csv gives each sequence's phrase and participant.
Phrases become the "gloss" of a manifest row, the participant the signer ID.

Download (accept the competition rules on kaggle.com first; licence: competition rules):
  uv run --with kaggle --with six python -m data.import_kaggle_fingerspell --download 3
  (fetches train.csv + the first N of ~68 landmark files, ~1,000 phrases each; resumable)
Import an existing copy:
  python -m data.import_kaggle_fingerspell --root datasets/asl-fingerspelling
"""

from __future__ import annotations

import argparse
import csv
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from data import layout as L
from data.manifest import Sample, append_samples, read_manifest, save_landmarks

COMP = "asl-fingerspelling"
PARTS = {"face": (L.FACE0, 468), "left_hand": (L.LHAND0, 21), "pose": (L.POSE0, 33),
         "right_hand": (L.RHAND0, 21)}  # fmt: skip


def columns() -> list[str]:
    return [f"{a}_{k}_{i}" for k, (_, n) in PARTS.items() for i in range(n) for a in "xyz"]


def wide_to_array(table: dict[str, np.ndarray], n_frames: int) -> np.ndarray:
    """Wide columns for one sequence -> (T, 543, 3), NaN where missing."""
    out = np.full((n_frames, L.N_RAW, 3), np.nan, np.float32)
    for k, (off, n) in PARTS.items():
        for i in range(n):
            for j, a in enumerate("xyz"):
                col = table.get(f"{a}_{k}_{i}")
                if col is not None:
                    out[:, off + i, j] = col
    return out


def import_file(parquet: Path, meta: dict[int, dict[str, str]], out: Path) -> list[Sample]:
    cols = [c for c in columns() if c in pq.read_schema(parquet).names]
    t = pq.read_table(parquet, columns=["sequence_id", "frame", *cols])
    seq = t["sequence_id"].to_numpy()
    frame = t["frame"].to_numpy()
    data = {c: t[c].to_numpy(zero_copy_only=False).astype(np.float32) for c in cols}
    rows = []
    for sid in np.unique(seq):  # no pandas: group by sorting
        m = meta.get(int(sid))
        if m is None:
            continue
        idx = np.flatnonzero(seq == sid)
        idx = idx[np.argsort(frame[idx], kind="stable")]
        arr = wide_to_array({c: v[idx] for c, v in data.items()}, len(idx))
        rel = f"{parquet.stem}/{sid}.npz"
        save_landmarks(out, rel, arr)
        src, lic = "kaggle-asl-fingerspelling", "Kaggle competition rules"
        phrase, who = m["phrase"].lower(), m["participant_id"]
        rows.append(Sample(str(sid), rel, "asl", phrase, who, src, lic, len(arr)))
    return rows


def read_meta(train_csv: Path) -> dict[int, dict[str, str]]:
    with open(train_csv, newline="") as f:
        return {int(r["sequence_id"]): r for r in csv.DictReader(f)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets/asl-fingerspelling")
    ap.add_argument("--out", default="cache/landmarks/asl_fingerspell")
    ap.add_argument("--download", type=int, default=0, help="fetch this many landmark files")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    if a.download:
        from data.download_kaggle_asl_subset import _api, fetch

        if not (root / "train.csv").exists():
            _api().competition_download_file(COMP, "train.csv", path=str(root), quiet=True)
            z = root / "train.csv.zip"
            if z.exists():
                shutil.unpack_archive(z, root)
                z.unlink()
    meta = read_meta(root / "train.csv")
    files = sorted({r["path"] for r in meta.values()})
    manifest = out / "manifest.csv"
    done = {Path(s.path).parts[0] for s in read_manifest(manifest)} if manifest.exists() else set()
    todo = [f for f in files if Path(f).stem not in done]
    if a.download:
        todo = todo[: max(0, a.download - len(done))]
    for f in todo:
        local = root / f
        tmp = None
        if not local.exists():
            if not a.download:
                continue
            tmp = Path(tempfile.mkdtemp())
            local = fetch(f, tmp, comp=COMP)
        rows = import_file(local, meta, out)
        append_samples(manifest, rows)
        print(f"{f}: {len(rows)} phrases")
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)  # landmarks kept, raw file not


if __name__ == "__main__":
    main()
