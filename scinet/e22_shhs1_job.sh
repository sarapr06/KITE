#!/bin/bash
# E22/E23 on SHHS1 again with the airflow channel fixed (analysis/modality_ablation.py CHANNELS), into
# pipeline_outputs/modality_ablation/cohorts2/shhs1: window build, all 30 models (10 configs x 3 seeds, each also
# trained 5 s early where E23 does) in parallel, then one pass that scores them. Evaluation runs on the Mac, which
# has the SHHS2 context files.
#   sbatch scinet/e22_shhs1_job.sh            (sbatch --partition=debug --time=00:50:00 scinet/e22_shhs1_job.sh smoke: a dry run)
#SBATCH --account=def-azauft
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=192
#SBATCH --time=06:00:00
#SBATCH --job-name=kite-e22-shhs1
#SBATCH --output=/scratch/sarapr06/kite_logs/%x-%j.out
source /project/def-azauft/sarapr06/kite/scinet/env.sh
set -e
SMOKE=${SMOKE:-$1}; LIMIT=0; [ -n "$SMOKE" ] && LIMIT=12
LOGS=/scratch/sarapr06/kite_logs/e22_shhs1${SMOKE:+_smoke}
mkdir -p "$LOGS"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -u -m analysis.modality_cohort --phase build --cohort shhs1 --workers 180 --limit $LIMIT
CONFIGS="emg resp emg_resp all spo2 ecg eeg all_no_spo2 all_no_ecg all_no_eeg"
[ -n "$SMOKE" ] && CONFIGS="resp emg"
pids=()
for c in $CONFIGS; do
  for s in 0 1 2; do
    OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 python -u -m analysis.modality_cohort --phase train --cohort shhs1 \
      --device cpu --limit $LIMIT --configs $c --seeds $s --train-only > "$LOGS/train_${c}_s$s.log" 2>&1 &
    pids+=($!)
  done
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
[ $fail = 0 ] || { echo "a training process failed, see $LOGS"; exit 1; }
args=(); [ -n "$SMOKE" ] && args=(--configs $CONFIGS)
OMP_NUM_THREADS=48 python -u -m analysis.modality_cohort --phase train --cohort shhs1 --device cpu --limit $LIMIT "${args[@]}"
echo done
