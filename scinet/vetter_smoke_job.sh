#!/bin/bash
# Smoke test of E27/E28 code on a throwaway split (results discarded): train, evaluate, whole-night scoring.
#SBATCH --account=def-azauft
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=192
#SBATCH --time=00:45:00
#SBATCH --job-name=kite-vetter-smoke
#SBATCH --output=/scratch/sarapr06/kite_logs/%x-%j.out
source /project/def-azauft/sarapr06/kite/scinet/env.sh
export VETTER_THREADS=4
set -e
SPLIT=/scratch/sarapr06/kite_logs/smoke_split_shhs2.json
python - <<PY
import json, glob, os
r = sorted(os.path.basename(p)[:-4] for p in glob.glob("cache/vetter/shhs2/v3w10/*.npz"))
json.dump({"train": r[:150], "val": r[150:180], "test": r[180:210]}, open("$SPLIT", "w"))
PY
for run in paper_lag15 v3w10; do
  python -u -m analysis.vetter_nam --phase train --cohort shhs2 --run $run --seeds 0 --split-file $SPLIT --limit 150
done
python -u -m analysis.vetter_nam --phase eval --limit 1
python -c "import pandas as pd; pd.set_option('display.width', 250); print(pd.read_csv('pipeline_outputs/vetter2/smoke/vetter_metrics.csv')[['run','test_lag','comparison','auc','lo','hi','mean_recording_auc','n_pos','n_neg']])"
export STRIDE_SMOKE=$SPLIT
python -u -m analysis.stride_sweep --phase check --cohort shhs2 --run v3w10
python -u -m analysis.stride_sweep --phase score --cohort shhs2 --run v3w10 --workers 12 --limit 6 --val-nights 6
python -u -m analysis.stride_sweep --phase events --run v3w10
python -c "import pandas as pd; pd.set_option('display.width', 250); print(pd.read_csv('pipeline_outputs/stride2/smoke/stride_events_v3w10.csv').drop(columns=['run','cohort']).round(3))"
STRIDE_THREADS=4 python -u -m analysis.stride_sweep --phase timing --cohort shhs2 --run v3w10 --nights 1 | tail -3
