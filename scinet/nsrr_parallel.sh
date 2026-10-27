#!/bin/bash
# Download a list of SHHS files from NSRR, N at a time (sleepdata.org serves about 1.5 MB/s per connection, so
# parallel single-file downloads are much faster than one folder download). Resume-safe: --fast skips files whose
# size already matches. Runs on a login node (compute nodes have no internet); see nsrr_download.sh for the token
# and certificate setup.
#   bash scinet/nsrr_parallel.sh LIST_FILE NSRR_FOLDER [N]     (LIST_FILE: one file name per line)
set -euo pipefail
list="$1"; folder="$2"; n="${3:-8}"
module load ruby/3.2.2
export PATH="$HOME/.local/share/gem/ruby/3.2.0/bin:$PATH"
export SSL_CERT_FILE="$HOME/.certs/nsrr-bundle.pem"
export NSRR_TOKEN="$(tr -d '[:space:]' < "$HOME/.nsrr_token")"
DATA=/scratch/sarapr06/kite_data
LOG=/scratch/sarapr06/kite_logs/nsrr_$(echo "$folder" | tr / _).log
mkdir -p "$DATA/nsrr" "$(dirname "$LOG")"
cd "$DATA/nsrr"
echo "$(date '+%F %T') start $folder: $(wc -l < "$list") files, $n at a time" >> "$LOG"
xargs -P "$n" -I{} sh -c 'nsrr download "$1/$2" --fast --token="$NSRR_TOKEN" > /dev/null 2>&1 \
    && echo "ok $2" || echo "FAILED $2"' _ "$folder" {} < "$list" >> "$LOG"
echo "$(date '+%F %T') done  $folder: $(grep -c '^ok' "$LOG") ok, $(grep -c '^FAILED' "$LOG") failed" >> "$LOG"
if [[ "$folder" == */edfs/shhs2 ]]; then
  # The pipeline reads SHHS2 EDFs from data/edf (the layout on the MAK drive): hard-link the downloaded ones in.
  m=0
  for f in "$DATA/nsrr/$folder"/*.edf; do
    [ -e "$DATA/edf/$(basename "$f")" ] || { ln "$f" "$DATA/edf/"; m=$((m + 1)); }
  done
  echo "$(date '+%F %T') linked $m SHHS2 EDFs into data/edf" >> "$LOG"
fi
echo "$(date '+%F %T') ALL DONE" >> "$LOG"
