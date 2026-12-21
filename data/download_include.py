"""Download the INCLUDE ISL dataset from Zenodo record 4010759 (CC BY 4.0, about 57 GB in total).

Usage:
  python -m data.download_include --list
  python -m data.download_include --out ~/datasets/INCLUDE [--only Greetings,People]
Re-running skips zips whose MD5 already matches, then unzips each into --out.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
import zipfile
from pathlib import Path

RECORD = "https://zenodo.org/api/records/4010759"


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dst: Path, size: int, attempts: int = 20, timeout: int = 60) -> None:
    """Download with a read timeout, retrying and resuming from the bytes already on disk."""
    for k in range(attempts):
        have = dst.stat().st_size if dst.exists() else 0
        if have >= size:
            return
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                resumed = r.status == 206  # 200 means the server ignored Range: start over
                with open(dst, "ab" if resumed else "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
        except OSError as e:  # timeouts, dropped connections, HTTP errors
            print(f"  attempt {k + 1}: {e}; retrying in {min(60, 2**k)} s", flush=True)
            time.sleep(min(60, 2**k))
    if not dst.exists() or dst.stat().st_size < size:
        raise SystemExit(f"could not download {dst.name} after {attempts} attempts")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="datasets/INCLUDE")
    ap.add_argument("--only", help="comma-separated categories, e.g. Greetings,People")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    with urllib.request.urlopen(RECORD, timeout=60) as r:
        files = json.load(r)["files"]
    zips = [f for f in files if f["key"].endswith(".zip")]
    if a.only:
        wanted = {c.strip() for c in a.only.split(",")}
        zips = [f for f in zips if f["key"].rsplit("_", 1)[0] in wanted]
    print(f"{len(zips)} zips, {sum(f['size'] for f in zips) / 1e9:.1f} GB")
    if a.list:
        for f in sorted(zips, key=lambda f: f["key"]):
            print(f"  {f['key']:45s} {f['size'] / 1e9:6.2f} GB")
        return

    out = Path(a.out).expanduser()
    (out / "_zips").mkdir(parents=True, exist_ok=True)
    for f in sorted(zips, key=lambda f: f["key"]):
        dst = out / "_zips" / f["key"]
        want = f["checksum"].split(":", 1)[1]
        if not (dst.exists() and md5(dst) == want):
            print("downloading", f["key"], flush=True)
            fetch(f["links"]["self"], dst, f["size"])
            if md5(dst) != want:
                dst.unlink()  # corrupt: the next run starts this file from scratch
                raise SystemExit(f"MD5 mismatch for {dst}; deleted it, re-run")
        with zipfile.ZipFile(dst) as z:
            z.extractall(out)
    print("done:", out)


if __name__ == "__main__":
    main()
