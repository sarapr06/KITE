#!/bin/bash
# E27/E28 v2: everything again with the SHHS1 airflow channel fixed (analysis/vetter_nam.py CHANNELS), into
# cache/vetter2, pipeline_outputs/vetter2 and pipeline_outputs/stride2: window build, then scinet/vetter_train_job.sh.
#   sbatch scinet/vetter2_job.sh
#SBATCH --account=def-azauft
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=192
#SBATCH --time=04:00:00
#SBATCH --job-name=kite-vetter2
#SBATCH --output=/scratch/sarapr06/kite_logs/%x-%j.out
source /project/def-azauft/sarapr06/kite/scinet/env.sh
set -e
for c in shhs2 shhs1; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u -m analysis.vetter_nam --phase build --cohort $c --workers 180
done
bash scinet/vetter_train_job.sh
