"""Fixed signer-independent splits, committed under data/splits/.

Usage: python -m data.splits --manifest cache/landmarks/isl/manifest.csv --out data/splits/isl.json
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from data.manifest import Sample, read_manifest


def make_split(
    samples: list[Sample], seed: int = 0, val: float = 0.15, test: float = 0.15
) -> dict[str, object]:
    signers = sorted({s.signer_id for s in samples})
    if len(signers) < 3:
        raise ValueError(
            f"only {len(signers)} signer(s); a signer-independent split needs at least 3. "
            "Record more signers or fix the signer IDs in the manifest."
        )
    random.Random(seed).shuffle(signers)
    n_test = max(1, round(len(signers) * test))
    n_val = max(1, round(len(signers) * val))
    return {
        "signer_independent": True,
        "seed": seed,
        "test": sorted(signers[:n_test]),
        "val": sorted(signers[n_test : n_test + n_val]),
        "train": sorted(signers[n_test + n_val :]),
    }


def clip_split(
    samples: list[Sample], test_paths: set[str], seed: int = 0, val: float = 0.15
) -> dict[str, object]:
    """Split by clip, for datasets without signer IDs (INCLUDE). NOT signer-independent:
    the same person can appear in train and test, so results overstate unseen-signer accuracy."""
    rest = sorted(s.path for s in samples if s.path not in test_paths)
    random.Random(seed).shuffle(rest)
    n_val = round(len(rest) * val)
    return {
        "signer_independent": False,
        "by": "clip",
        "seed": seed,
        "test": sorted(s.path for s in samples if s.path in test_paths),
        "val": sorted(rest[:n_val]),
        "train": sorted(rest[n_val:]),
    }


def _key(path: str) -> str:
    """Last folder + file stem, lower case: 'Greetings/48. Hello/MVI_0029.MOV' -> '48. hello/mvi_0029'."""
    parts = Path(path.replace("\\", "/")).with_suffix("").parts
    return "/".join(parts[-2:]).lower()


def _match_test_list(samples: list[Sample], csvs: list[str]) -> set[str]:
    import csv

    want = set()
    for c in csvs:
        for row in csv.reader(open(c, newline="")):
            want |= {_key(v) for v in row if "/" in v or "\\" in v}
    test = {s.path for s in samples if _key(s.path) in want}
    if not test:
        raise ValueError(f"no manifest clip matches the test list {csvs}")
    return test


def apply_split(samples: list[Sample], split: dict[str, object], part: str) -> list[Sample]:
    keep = set(split[part])  # type: ignore[call-overload]
    if split.get("by") == "clip":
        return [s for s in samples if s.path in keep]
    return [s for s in samples if s.signer_id in keep]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--test-list",
        nargs="+",
        help="CSV(s) naming the test videos (dataset authors' split); used when signer IDs are missing",
    )
    a = ap.parse_args()
    samples = read_manifest(a.manifest)
    if len({s.signer_id for s in samples} - {"unknown"}) >= 3 or not a.test_list:
        split = make_split(samples, a.seed)
    else:
        split = clip_split(samples, _match_test_list(samples, a.test_list), a.seed)
        print(
            "WARNING: no signer IDs; clip split from the authors' test list, NOT signer-independent"
        )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(split, indent=2) + "\n")
    sizes = ", ".join(f"{k}={len(split[k])} signers" for k in ("train", "val", "test"))  # type: ignore[arg-type]
    print(f"wrote {a.out}: {sizes}")


if __name__ == "__main__":
    main()
