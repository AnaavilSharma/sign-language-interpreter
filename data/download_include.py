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
            print("downloading", f["key"])
            urllib.request.urlretrieve(f["links"]["self"], dst)
            if md5(dst) != want:
                raise SystemExit(f"MD5 mismatch for {dst}; delete it and re-run")
        with zipfile.ZipFile(dst) as z:
            z.extractall(out)
    print("done:", out)


if __name__ == "__main__":
    main()
