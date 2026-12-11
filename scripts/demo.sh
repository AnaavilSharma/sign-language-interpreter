#!/usr/bin/env bash
# Live webcam demo. Usage: scripts/demo.sh [artifacts/isl_isolated]
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python -m inference.live_demo --model "${1:-artifacts/isl_isolated}"
