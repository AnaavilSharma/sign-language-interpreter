#!/usr/bin/env bash
# Kaggle asl-signs (ASL, 250 signs, 21 signers): download -> import landmarks -> signer split -> train.
# Needs your own Kaggle API token at ~/.kaggle/kaggle.json and the competition rules accepted.
# Re-running skips finished steps. SKIP_TRAIN=1 stops before training.
set -euo pipefail
cd "$(dirname "$0")/.."
KAGGLE="uv run -q --with kaggle --with six kaggle"
DIR=datasets/asl-signs
ZIP=$DIR/asl-signs.zip

if ! $KAGGLE competitions list -s asl-signs >/dev/null 2>&1; then
  cat <<'MSG'
No Kaggle API token found. Do this once yourself:
  1. Sign in at https://www.kaggle.com and accept the rules at
     https://www.kaggle.com/competitions/asl-signs/rules
  2. Either sign in through the browser (credentials are cached for you):
       uv run --with kaggle --with six kaggle auth login
     or generate a token at https://www.kaggle.com/settings/api and save it, in your own
     terminal, to ~/.kaggle/access_token (then: chmod 600 ~/.kaggle/access_token)
Then run this script again.
MSG
  exit 1
fi

if [ ! -f "$ZIP" ]; then
  echo "Competition files (sizes from Kaggle):"
  $KAGGLE competitions files -c asl-signs | head -8 || {
    echo "Kaggle refused: accept the rules at https://www.kaggle.com/competitions/asl-signs/rules"; exit 1; }
  echo "Free disk here: $(df -h . | awk 'NR==2 {print $4}')"
  $KAGGLE competitions download -c asl-signs -p "$DIR"
fi

uv run python -m data.import_kaggle_asl --input "$ZIP" --output cache/landmarks/asl_kaggle --workers 6
[ -f data/splits/asl_kaggle.json ] || uv run python -m data.splits \
  --manifest cache/landmarks/asl_kaggle/manifest.csv --out data/splits/asl_kaggle.json
echo "Landmarks are in cache/landmarks/asl_kaggle; you can delete $ZIP to free space."
[ "${SKIP_TRAIN:-0}" = 1 ] || scripts/train.sh configs/experiment/asl_isolated.yaml
