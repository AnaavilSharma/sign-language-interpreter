#!/usr/bin/env bash
# End-to-end check without real data: synthetic clips -> split -> train -> export.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python -m data.synthetic --out cache/landmarks/synthetic
uv run python -m data.splits --manifest cache/landmarks/synthetic/manifest.csv --out data/splits/synthetic.json
scripts/train.sh configs/experiment/synthetic_smoke.yaml
