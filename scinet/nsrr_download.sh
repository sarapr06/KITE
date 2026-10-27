#!/bin/bash
# Download one SHHS folder from NSRR onto Trillium scratch (resume-safe, --fast = size check). The NSRR tool fetches
# one file at a time with a few seconds of overhead per file, so run one tmux session per folder in parallel.
# Run on a login node (compute nodes have no internet). Token: ~/.nsrr_token (chmod 600, put there by the account
# owner). sleepdata.org does not send its intermediate certificate, so the Sectigo DV R36 intermediate is added to
# the system CA bundle (~/.certs/nsrr-bundle.pem); verification stays on.
#   for p in shhs/polysomnography/annotations-events-nsrr/shhs1 shhs/polysomnography/edfs/shhs2 \
#            shhs/polysomnography/edfs/shhs1; do
#     tmux new -d -s "nsrr-$(basename $(dirname $p))-$(basename $p)" "bash scinet/nsrr_download.sh $p"; done
set -euo pipefail
path="$1"
module load ruby/3.2.2
export PATH="$HOME/.local/share/gem/ruby/3.2.0/bin:$PATH"
export SSL_CERT_FILE="$HOME/.certs/nsrr-bundle.pem"
TOKEN="$(tr -d '[:space:]' < "$HOME/.nsrr_token")"
DATA=/scratch/sarapr06/kite_data
LOG=/scratch/sarapr06/kite_logs/nsrr_$(echo "$path" | tr / _).log
mkdir -p "$DATA/nsrr" "$(dirname "$LOG")"
cd "$DATA/nsrr"
echo "$(date '+%F %T') start $path" >> "$LOG"
nsrr download "$path" --fast --token="$TOKEN" >> "$LOG" 2>&1 || echo "$(date '+%F %T') WARNING exited $?" >> "$LOG"
echo "$(date '+%F %T') done  $path ($(ls "$path" | wc -l) files)" >> "$LOG"
if [[ "$path" == */edfs/shhs2 ]]; then
  # The pipeline reads SHHS2 EDFs from data/edf (the layout on the MAK drive): hard-link the downloaded ones in.
  mkdir -p "$DATA/edf"
  n=0
  for f in "$DATA/nsrr/$path"/*.edf; do
    [ -e "$DATA/edf/$(basename "$f")" ] || { ln "$f" "$DATA/edf/"; n=$((n + 1)); }
  done
  echo "$(date '+%F %T') linked $n SHHS2 EDFs into data/edf" >> "$LOG"
fi
echo "$(date '+%F %T') ALL DONE" >> "$LOG"
