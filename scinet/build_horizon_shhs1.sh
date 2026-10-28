#!/bin/bash
# SHHS1 window stores for the retraining runs (after scinet/build_v3_shhs1.sh): test positives moved h s before
# onset (analysis.v3_horizon, cache/v3_horizon<h>) and training/validation positives for the h<h> runs
# (analysis.retrain_cnn, cache/v3_retrain/h<h>). Resumable. The arousal-matched (ctx) stores need the patient
# passes and are built by scinet/build_ctx_shhs1.sh.
#   sbatch scinet/build_horizon_shhs1.sh
#SBATCH --account=def-azauft
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=192
#SBATCH --time=06:00:00
#SBATCH --job-name=kite-horizon-shhs1
#SBATCH --output=/scratch/sarapr06/kite_logs/%x-%j.out
set -e
source /project/def-azauft/sarapr06/kite/scinet/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for h in 1 5 10; do
  python -u -m analysis.v3_horizon --phase build --datasets shhs1 --horizon $h --workers 180
done
python -u -m analysis.retrain_cnn --phase build --cohort shhs1 --kinds h5 --families stft scalogram features_mu --workers 180
python -u -m analysis.retrain_cnn --phase build --cohort shhs1 --kinds h1 h10 --families stft --workers 180
