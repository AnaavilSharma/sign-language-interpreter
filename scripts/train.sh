#!/usr/bin/env bash
# Train, then export + quantise the best checkpoint.  Usage: scripts/train.sh configs/experiment/isl_isolated.yaml
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=$(uv run python -m models.train --config "$1" | tee /dev/stderr | sed -n 's/^run: //p')
uv run python -m models.export --run $RUN  # several runs for an ensemble config
