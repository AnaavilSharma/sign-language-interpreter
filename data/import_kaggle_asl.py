"""Import the Google Kaggle "Isolated Sign Language Recognition" ASL data (250 signs, 21 signers).

The competition files need a Kaggle account. Manual steps:
  1. Sign in at kaggle.com and accept the rules at
     https://www.kaggle.com/competitions/asl-signs/rules
  2. Create an API token (kaggle.com > Settings > API) and save it as ~/.kaggle/kaggle.json.
  3. uv run --with kaggle --with six kaggle competitions download -c asl-signs -p datasets/asl-signs
Then (reads the zip directly, no unzip needed; scripts/get_kaggle_asl.sh does all steps):
  uv run python -m data.import_kaggle_asl --input datasets/asl-signs/asl-signs.zip \
      --output cache/landmarks/asl_kaggle
The parquet files are already MediaPipe Holistic landmarks in our 543-point layout (D3).
"""

from __future__ import annotations

import argparse
import csv
import io
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from data import layout as L
from data.manifest import Sample, append_samples, read_manifest, save_landmarks

TYPE_OFFSET = {"face": L.FACE0, "left_hand": L.LHAND0, "pose": L.POSE0, "right_hand": L.RHAND0}
LICENCE = "Kaggle asl-signs competition data licence (see docs/DATASETS.md)"


def parquet_to_array(path: str | Path | pa.NativeFile) -> np.ndarray:
    """One Kaggle sequence parquet -> (T, 543, 3) float32, NaN where missing."""
    t = pq.read_table(path, columns=["frame", "type", "landmark_index", "x", "y", "z"])
    frame = t["frame"].to_numpy()
    kinds = t["type"].to_pylist()
    idx = t["landmark_index"].to_numpy() + np.array([TYPE_OFFSET[k] for k in kinds])
    xyz = np.stack([t[c].to_numpy(zero_copy_only=False) for c in ("x", "y", "z")], 1)
    frames, row = np.unique(frame, return_inverse=True)
    out = np.full((len(frames), L.N_RAW, 3), np.nan, np.float32)
    out[row, idx] = xyz
    return out


_zips: dict[Path, zipfile.ZipFile] = {}  # one open handle per worker process


def _source(root: Path, member: str) -> Path | pa.NativeFile:
    """A file under a folder, or a member of the Kaggle zip read without unzipping it."""
    if root.suffix != ".zip":
        return root / member
    if root not in _zips:
        _zips[root] = zipfile.ZipFile(root)
    return pa.BufferReader(_zips[root].read(member))


def _job(args: tuple[Path, Path, str, str]) -> tuple[str, int | str]:
    root, out_root, member, rel = args
    try:
        arr = parquet_to_array(_source(root, member))
        save_landmarks(out_root, rel, arr)
        return rel, len(arr)
    except Exception as e:  # one bad file must not stop the import
        return rel, f"{type(e).__name__}: {e}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="asl-signs.zip, or the folder it unzips to")
    ap.add_argument("--output", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    src, out = Path(a.input), Path(a.output)
    manifest = out / "manifest.csv"
    done = {s.path for s in read_manifest(manifest)} if manifest.exists() else set()
    if src.suffix == ".zip":
        with zipfile.ZipFile(src) as z:
            rows = list(csv.DictReader(io.StringIO(z.read("train.csv").decode())))
    else:
        with open(src / "train.csv", newline="") as f:
            rows = list(csv.DictReader(f))
    meta, jobs = {}, []
    for r in rows:
        rel = str(Path(r["path"]).with_suffix(".npz"))
        if rel not in done:
            meta[rel] = r
            jobs.append((src, out, r["path"], rel))
    print(f"{len(rows)} sequences, {len(jobs)} to import")
    batch: list[Sample] = []
    with Pool(a.workers) as pool:
        for k, (rel, res) in enumerate(pool.imap_unordered(_job, jobs, chunksize=64), 1):
            if isinstance(res, str):
                print(f"FAILED {rel}: {res}")
                continue
            r = meta[rel]
            batch.append(
                Sample(
                    f"kaggle_{r['sequence_id']}",
                    rel,
                    "asl",
                    r["sign"].lower(),
                    f"kaggle_{r['participant_id']}",
                    "kaggle-asl-signs",
                    LICENCE,
                    res,
                )
            )
            if len(batch) >= 1000 or k == len(jobs):
                append_samples(manifest, batch)
                batch = []
                print(f"{k}/{len(jobs)}")
    if batch:
        append_samples(manifest, batch)


if __name__ == "__main__":
    main()
