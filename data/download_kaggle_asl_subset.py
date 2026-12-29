"""Download part of Kaggle asl-signs file by file: chosen signs, every signer, landmarks only.

The full set is about 71 GB as one zip. This fetches one parquet at a time, converts it to our
cache and deletes it, so disk use stays at a few GB. Needs a Kaggle login and the competition
rules accepted (https://www.kaggle.com/competitions/asl-signs/rules). Re-running resumes.

  uv run --with kaggle --with six python -m data.download_kaggle_asl_subset --signs 50
  uv run --with kaggle --with six python -m data.download_kaggle_asl_subset --sign-list dog,TV
"""

from __future__ import annotations

import argparse
import csv
import shutil
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from data import layout as L
from data.import_kaggle_asl import LICENCE, parquet_to_array
from data.manifest import Sample, append_samples, read_manifest, save_landmarks

COMP = "asl-signs"
_local = threading.local()


def choose_signs(rows: list[dict[str, str]], n: int, names: list[str] | None = None) -> set[str]:
    """Explicit names, else the n signs with the most clips (ties broken by name)."""
    signs = {r["sign"] for r in rows}
    if names:
        missing = set(names) - signs
        if missing:
            raise ValueError(f"not in asl-signs: {sorted(missing)}")
        return set(names)
    counts = Counter(r["sign"] for r in rows)
    return {s for s, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]}


def keep_selected(arr: np.ndarray) -> np.ndarray:
    """NaN every point the model does not use: the cache shrinks about tenfold.
    shortcut: drops the unused face points, re-download if the model ever needs them."""
    out = np.full_like(arr, np.nan)
    out[:, L.SELECTED] = arr[:, L.SELECTED]
    return out


def limit_waits(seconds: float = 60) -> None:
    """Kaggle's client sets no timeout, so a connection that dies while the laptop sleeps hangs
    the download for ever. With one, the request fails and `fetch` tries again."""
    from requests.adapters import HTTPAdapter

    send = HTTPAdapter.send

    def send_with_timeout(self: Any, request: Any, *args: Any, **kw: Any) -> Any:
        kw["timeout"] = kw.get("timeout") or seconds
        return send(self, request, *args, **kw)

    HTTPAdapter.send = send_with_timeout  # type: ignore[method-assign]


def _api() -> Any:
    if not hasattr(_local, "api"):
        from kaggle.api.kaggle_api_extended import KaggleApi

        _local.api = KaggleApi()
        _local.api.authenticate()
    return _local.api


def fetch(member: str, tmp: Path, attempts: int = 10, comp: str = COMP) -> Path:
    """Download one file, waiting through network drops (up to ~8 min) instead of failing."""
    for k in range(attempts):
        d = Path(tempfile.mkdtemp(dir=tmp))
        try:
            _api().competition_download_file(comp, member, path=str(d), quiet=True, unzip=True)
            (p,) = d.rglob("*.parquet")
            return p
        except Exception as e:
            shutil.rmtree(d, ignore_errors=True)
            status = getattr(getattr(e, "response", None), "status_code", None)
            # Kaggle answers throttling with 429, then 404 for files that exist; only 401/403 mean
            # we are truly refused.
            if status in (401, 403) or k == attempts - 1:
                raise
            time.sleep(min(120, 2 ** (k + 3)) if status in (404, 429) else min(60, 2**k))
    raise AssertionError("unreachable")


def _job(member: str, out: Path, rel: str, tmp: Path) -> int:
    p = fetch(member, tmp)
    try:
        arr = keep_selected(parquet_to_array(p))
        save_landmarks(out, rel, arr)
        return len(arr)
    finally:
        shutil.rmtree(p.parent, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--signs", type=int, default=50)
    ap.add_argument("--sign-list", help="comma-separated sign names (overrides --signs)")
    ap.add_argument("--output", default="cache/landmarks/asl_kaggle")
    ap.add_argument("--meta", default="datasets/asl-signs")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out, meta = Path(a.output), Path(a.meta)
    limit_waits()

    if not (meta / "train.csv").exists():
        meta.mkdir(parents=True, exist_ok=True)
        _api().competition_download_file(COMP, "train.csv", path=str(meta), quiet=True, unzip=True)
    with open(meta / "train.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    names = [s.strip() for s in a.sign_list.split(",")] if a.sign_list else None
    signs = choose_signs(rows, a.signs, names)
    manifest = out / "manifest.csv"
    done = {s.path for s in read_manifest(manifest)} if manifest.exists() else set()
    todo = []
    for r in rows:
        rel = str(Path(r["path"]).with_suffix(".npz"))
        if r["sign"] in signs and rel not in done:
            todo.append((r, rel))
    print(f"{len(signs)} signs, {len(todo)} clips to fetch ({len(done)} already done)", flush=True)

    tmp = Path(tempfile.mkdtemp(prefix="asl_dl_"))
    batch: list[Sample] = []
    failed = 0
    pool = ThreadPoolExecutor(a.workers)
    try:
        futs = {pool.submit(_job, r["path"], out, rel, tmp): (r, rel) for r, rel in todo}
        for k, fut in enumerate(as_completed(futs), 1):
            r, rel = futs[fut]
            try:
                n = fut.result()
            except Exception as e:  # one failed file must not stop hours of downloading
                failed += 1
                print(f"FAILED {r['path']}: {type(e).__name__}: {e}", flush=True)
                continue
            batch.append(Sample(f"kaggle_{r['sequence_id']}", rel, "asl", r["sign"].lower(),
                                f"kaggle_{r['participant_id']}", "kaggle-asl-signs", LICENCE,
                                n))  # fmt: skip
            if len(batch) >= 50:
                append_samples(manifest, batch)
                batch = []
                print(f"{k}/{len(todo)} fetched, {failed} failed", flush=True)
    finally:
        # On Ctrl-C: drop queued files, let running ones finish.
        pool.shutdown(wait=True, cancel_futures=True)
        if batch:  # never lose finished clips from the manifest, even on Ctrl-C
            append_samples(manifest, batch)
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"done: {len(todo) - failed} fetched, {failed} failed; re-run to retry failures")


if __name__ == "__main__":
    main()
