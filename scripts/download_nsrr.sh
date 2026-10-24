#!/bin/bash
# Download NSRR datasets onto the MAK Drive. Resume-safe (--fast = size check).
# Token is read from .nsrr_token (gitignored). Do not put the token on the command line.
set -euo pipefail

ROOT="/Volumes/MAK Drive/kite"
TOKEN_FILE="$ROOT/.nsrr_token"
DEST="$ROOT/data/nsrr"
export PATH="/opt/homebrew/opt/ruby/bin:/opt/homebrew/lib/ruby/gems/4.0.0/bin:$PATH"

DATASETS=(abc apples cfs homepap mesa naps wsc)

if [[ ! -f "$TOKEN_FILE" ]]; then
  echo "Missing $TOKEN_FILE — put your NSRR token in that file (chmod 600) and rerun." >&2
  exit 1
fi
TOKEN="$(tr -d '[:space:]' < "$TOKEN_FILE")"
if [[ -z "$TOKEN" ]]; then
  echo "Token file is empty: $TOKEN_FILE" >&2
  exit 1
fi

mkdir -p "$DEST"
cd "$DEST"

echo "nsrr $(nsrr version)  dest=$DEST"
for ds in "${DATASETS[@]}"; do
  echo ""
  echo "========================================================================"
  echo "=== $(date '+%Y-%m-%d %H:%M:%S')  $ds"
  echo "========================================================================"
  # Official CLI flag. stdin cannot be used: the gem calls IO#noecho (needs a TTY).
  nsrr download "$ds" --fast --token="$TOKEN" || echo "WARNING: $ds exited $?"
  echo "=== done $ds ==="
done

echo ""
echo "NSRR DOWNLOADS DONE $(date)"
