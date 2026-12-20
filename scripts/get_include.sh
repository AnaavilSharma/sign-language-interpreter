#!/usr/bin/env bash
# INCLUDE (ISL, CC BY 4.0) one category at a time: download -> landmarks -> delete videos and zips.
# Usage: scripts/get_include.sh Greetings Pronouns People   (default: the help-desk categories)
# Re-running skips finished categories. Only landmarks stay (cache/landmarks/include).
set -euo pipefail
cd "$(dirname "$0")/.."
CATS=${*:-Greetings Pronouns Days_and_Time Places People}
OUT=cache/landmarks/include
mkdir -p "$OUT"
for c in $CATS; do
  [ -f "$OUT/.done_$c" ] && { echo "skip $c (done)"; continue; }
  echo "== $c: download"
  uv run python -m data.download_include --out datasets/INCLUDE --only "$c"
  rm -rf datasets/INCLUDE/_zips
  echo "== $c: landmarks"
  uv run python -m data.extract --input datasets/INCLUDE --output "$OUT" --language isl \
    --source INCLUDE --licence "CC BY 4.0" --workers 4
  # Keep the authors' split files, delete the videos (landmarks only, as everywhere else).
  find datasets/INCLUDE -iname '*.csv' -exec cp {} "$OUT/" \;
  find datasets/INCLUDE -mindepth 1 -maxdepth 1 ! -name _zips -exec rm -rf {} +
  touch "$OUT/.done_$c"
done
echo "INCLUDE landmarks: $(($(wc -l < "$OUT/manifest.csv") - 1)) clips"
