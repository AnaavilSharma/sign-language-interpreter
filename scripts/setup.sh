#!/usr/bin/env bash
# One-command setup: Python env with pinned deps (uv.lock) and the MediaPipe Holistic model.
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync
MODEL=assets/mediapipe/holistic_landmarker.task
SHA=e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8
if [ ! -f "$MODEL" ] || [ "$(shasum -a 256 "$MODEL" | cut -d' ' -f1)" != "$SHA" ]; then
  mkdir -p "$(dirname "$MODEL")"
  curl -sSfL -o "$MODEL" https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task
  echo "$SHA  $MODEL" | shasum -a 256 -c - || echo "WARNING: Google updated the 'latest' model; check it and update SHA in scripts/setup.sh"
fi
echo "setup done"
