#!/usr/bin/env bash
# ISL alone vs ASL pre-training + ISL fine-tuning, same data, split and seed.
# Needs artifacts/asl_isolated (scripts/train.sh configs/experiment/asl_isolated.yaml).
# Usage: scripts/compare_pretraining.sh [isl_config] [isl_from_asl_config]
set -euo pipefail
cd "$(dirname "$0")/.."
A=${1:-configs/experiment/isl_isolated.yaml}
B=${2:-configs/experiment/isl_isolated_from_asl.yaml}
RA=$(uv run python -m models.train --config "$A" | sed -n 's/^run: //p')
RB=$(uv run python -m models.train --config "$B" | sed -n 's/^run: //p')
uv run python - "$RA" "$RB" <<'PY'
import json, sys
print(f"{'run':55s} {'init':30s} test_top1 test_top5")
for r in sys.argv[1:]:
    s = json.load(open(f"{r}/summary.json"))
    print(f"{r:55s} {str(s.get('init_from')):30s} {s['test']['top1']:.4f}    {s['test']['top5']:.4f}")
PY
