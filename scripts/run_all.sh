#!/usr/bin/env bash
# Whole data -> model pipeline, one command, safe to re-run (every step resumes or skips):
#   1. ISL: INCLUDE videos (CC BY 4.0) -> landmarks -> split           (scripts/get_include.sh)
#   2. ASL: Kaggle asl-signs subset -> split -> train -> export        (needs Kaggle access)
#   3. ISL: train from scratch AND from the ASL encoder; export the one with the better
#      validation accuracy to artifacts/isl_isolated (the test set is never used to choose).
# Usage: scripts/run_all.sh            env: INCLUDE_CATS="Greetings People"  SIGNS=50  SKIP_ASL=1
set -euo pipefail
cd "$(dirname "$0")/.."
PY="uv run python"
best_val() { $PY -c "import json,sys; print(json.load(open(sys.argv[1]+'/summary.json'))['best_val_top1'])" "$1"; }
train() { $PY -m models.train --config "$1" | tee /dev/stderr | sed -n 's/^run: //p'; }

if [ "${SKIP_ASL:-0}" != 1 ]; then  # Kaggle download runs alongside INCLUDE (different servers)
  echo "### ASL download started in the background (log: cache/asl_download.log)"
  uv run -q --with kaggle --with six python -m data.download_kaggle_asl_subset \
    --signs "${SIGNS:-50}" --workers 2 >> cache/asl_download.log 2>&1 &
  ASL_PID=$!
fi

echo "### 1. ISL data (INCLUDE)"
scripts/get_include.sh ${INCLUDE_CATS:-}
# Rebuilt every run: it follows the authors' test list, so adding categories keeps it consistent.
$PY -m data.splits --manifest cache/landmarks/include/manifest.csv \
  --out data/splits/include.json --test-list cache/landmarks/include/*test*.csv

if [ "${SKIP_ASL:-0}" != 1 ]; then
  echo "### 2. ASL model (waiting for the Kaggle download)"
  wait "$ASL_PID"
  [ -f data/splits/asl_kaggle.json ] || $PY -m data.splits \
    --manifest cache/landmarks/asl_kaggle/manifest.csv --out data/splits/asl_kaggle.json
  ASL_RUN=$(train configs/experiment/asl_isolated.yaml)
  $PY -m models.export --run "$ASL_RUN"
fi

echo "### 3. ISL models"
RUN_A=$(train configs/experiment/include_scratch.yaml)
BEST=$RUN_A
if [ -f artifacts/asl_isolated/best.pt ]; then
  RUN_B=$(train configs/experiment/include_isolated.yaml)
  A=$(best_val "$RUN_A"); B=$(best_val "$RUN_B")
  echo "ISL val top-1: scratch $A, ASL-pretrained $B"
  $PY -c "import sys; sys.exit(0 if float(sys.argv[2]) > float(sys.argv[1]) else 1)" "$A" "$B" && BEST=$RUN_B
fi
$PY -m models.export --run "$BEST" --out artifacts/isl_isolated
echo "### 4. Continuous ISL (CTC on stitched clips)"
$PY -m models.train_ctc --config configs/experiment/isl_continuous.yaml
echo "### done. ISL model: $BEST -> artifacts/isl_isolated. Live demo: scripts/demo.sh"
