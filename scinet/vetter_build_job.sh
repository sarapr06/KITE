#!/bin/bash
# E27: preprocessed windows for the Vetter et al. neural additive model, both visits (analysis/vetter_nam.py).
#   sbatch scinet/vetter_build_job.sh
#SBATCH --account=def-azauft
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=192
#SBATCH --time=01:00:00
#SBATCH --job-name=kite-vetter-build
#SBATCH --output=/scratch/sarapr06/kite_logs/%x-%j.out
source /project/def-azauft/sarapr06/kite/scinet/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for c in shhs2 shhs1; do
  python -u -m analysis.vetter_nam --phase build --cohort $c --workers 180
done
