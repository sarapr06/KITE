#!/bin/zsh
# Copy the SHHS data to Trillium's private scratch folder; safe to re-run (finished files are skipped).
set -e
cd "/Volumes/MAK Drive/kite/data"
L="/Volumes/MAK Drive/kite/pipeline_outputs/scinet_copy.log"
D=trillium:/scratch/sarapr06/kite_data
for d in annotations edf nsrr/shhs/polysomnography/annotations-events-nsrr/shhs1 nsrr/shhs/polysomnography/edfs/shhs1; do
  echo "$(date '+%F %T') start $d ($(ls $d | wc -l | tr -d ' ') files)" >> "$L"
  ssh trillium "mkdir -p /scratch/sarapr06/kite_data/$d" 2>/dev/null
  rsync -a "$d/" "$D/$d/"
  echo "$(date '+%F %T') done  $d" >> "$L"
done
echo "$(date '+%F %T') ALL DONE" >> "$L"
