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


def apply_split(samples: list[Sample], split: dict[str, object], part: str) -> list[Sample]:
    keep = set(split[part])  # type: ignore[call-overload]
    return [s for s in samples if s.signer_id in keep]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    split = make_split(read_manifest(a.manifest), a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(split, indent=2) + "\n")
    sizes = ", ".join(f"{k}={len(split[k])} signers" for k in ("train", "val", "test"))  # type: ignore[arg-type]
    print(f"wrote {a.out}: {sizes}")


if __name__ == "__main__":
    main()
