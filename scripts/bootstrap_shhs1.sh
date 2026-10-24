#!/bin/bash
# Recover EDFs from the truncated SharePoint zip, then finish SHHS1 via NSRR.
# Resume-safe: extract skips complete files; nsrr --fast skips matching sizes.
set -euo pipefail

ROOT="/Volumes/MAK Drive/kite"
ZIP="/Volumes/MAK Drive/kite shhs1 dataset.zip"
EDF_DIR="$ROOT/data/nsrr/shhs/polysomnography/edfs/shhs1"
SINGLE="/Volumes/MAK Drive/shhs1-200539.edf"
export PATH="/opt/homebrew/opt/ruby/bin:/opt/homebrew/lib/ruby/gems/4.0.0/bin:$PATH"

mkdir -p "$EDF_DIR"

echo "$(date '+%F %T') extract truncated zip -> $EDF_DIR"
python3 -u "$ROOT/scripts/extract_shhs1_zip.py" --zip "$ZIP" --dest "$EDF_DIR"

if [[ -f "$SINGLE" ]]; then
  dest="$EDF_DIR/shhs1-200539.edf"
  if [[ ! -f "$dest" ]] || [[ "$(stat -f%z "$SINGLE")" -gt "$(stat -f%z "$dest" 2>/dev/null || echo 0)" ]]; then
    echo "$(date '+%F %T') copy shhs1-200539.edf ($(stat -f%z "$SINGLE") bytes)"
    cp -f "$SINGLE" "$dest"
  fi
fi

TOKEN_FILE="$ROOT/.nsrr_token"
if [[ ! -f "$TOKEN_FILE" ]]; then
  echo "Missing $TOKEN_FILE" >&2
  exit 1
fi
TOKEN="$(tr -d '[:space:]' < "$TOKEN_FILE")"
NSRR_DEST="$ROOT/data/nsrr"
mkdir -p "$NSRR_DEST"
cd "$NSRR_DEST"

echo "$(date '+%F %T') NSRR resume of remaining SHHS1 EDFs + annotations"
# CLI (not the gem API): stdin token prompt needs a TTY, so pass --token=.
nsrr download shhs/polysomnography/edfs/shhs1 --fast --token="$TOKEN"
nsrr download shhs/polysomnography/annotations-events-nsrr/shhs1 --fast --token="$TOKEN"

n_edf=$(find "$EDF_DIR" -name 'shhs1-*.edf' ! -name '._*' | wc -l | tr -d ' ')
n_xml=$(find "$ROOT/data/nsrr/shhs/polysomnography/annotations-events-nsrr/shhs1" -name 'shhs1-*-nsrr.xml' 2>/dev/null | wc -l | tr -d ' ')
echo "$(date '+%F %T') SHHS1 bootstrap done  edfs=$n_edf  xml=$n_xml"
