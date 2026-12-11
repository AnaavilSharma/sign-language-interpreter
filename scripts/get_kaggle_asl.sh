#!/usr/bin/env bash
# Kaggle asl-signs (ASL, 21 signers): download SIGNS signs (default 50) -> signer split -> train.
# Needs your own Kaggle login (kaggle auth login) and the competition rules accepted.
# Re-running skips finished steps. SKIP_TRAIN=1 stops before training.
set -euo pipefail
cd "$(dirname "$0")/.."
KAGGLE="uv run -q --with kaggle --with six kaggle"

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

# File by file, landmarks only: the full zip is ~71 GB (DATASETS.md). SIGNS=250 fetches everything.
uv run --with kaggle --with six python -m data.download_kaggle_asl_subset --signs "${SIGNS:-50}"
[ -f data/splits/asl_kaggle.json ] || uv run python -m data.splits \
  --manifest cache/landmarks/asl_kaggle/manifest.csv --out data/splits/asl_kaggle.json
[ "${SKIP_TRAIN:-0}" = 1 ] || scripts/train.sh configs/experiment/asl_isolated.yaml
