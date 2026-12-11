#!/usr/bin/env bash
# Live webcam demo with every language whose model is exported. Usage: scripts/demo.sh [--lang asl] [--model DIR]
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python -m inference.live_demo "$@"
