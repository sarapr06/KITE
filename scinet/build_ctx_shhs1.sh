#!/bin/bash
# SHHS1 arousal-matched (ctx) window stores for analysis.retrain_cnn (train, validation and test; STFT). Needs the
# v3 caches (scinet/build_v3_shhs1.sh) and the patient passes copied from the Mac. Resumable.
#   sbatch scinet/build_ctx_shhs1.sh
#SBATCH --account=def-azauft
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=192
#SBATCH --time=03:00:00
#SBATCH --job-name=kite-ctx-shhs1
#SBATCH --output=/scratch/sarapr06/kite_logs/%x-%j.out
set -e
source /project/def-azauft/sarapr06/kite/scinet/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u -m analysis.retrain_cnn --phase build --cohort shhs1 --kinds ctx --workers 180
