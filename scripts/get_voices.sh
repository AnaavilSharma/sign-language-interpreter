#!/usr/bin/env bash
# Piper voices from https://huggingface.co/rhasspy/piper-voices (about 63 MB each).
#   English: en_US-ljspeech-medium (LJSpeech data, public domain) - always.
#   Hindi:   HINDI=1 adds hi_IN-pratham-medium (CC BY-NC-SA 4.0: non-commercial use only).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p assets/voices
get() {  # $1 = path in the voices repo, $2 = file stem
  for f in "$2.onnx" "$2.onnx.json"; do
    [ -f "assets/voices/$f" ] || curl -fsSL -o "assets/voices/$f" \
      "https://huggingface.co/rhasspy/piper-voices/resolve/main/$1/$f"
  done
}
get en/en_US/ljspeech/medium en_US-ljspeech-medium
[ "${HINDI:-0}" = 1 ] && get hi/hi_IN/pratham/medium hi_IN-pratham-medium
ls -la assets/voices
