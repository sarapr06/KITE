#!/bin/bash
# E29: whole-night scores of the chin EfficientNet and the E22 small models on every test night and 150 validation
# nights per visit, then the event-level chance test (analysis/event_chance.py) into pipeline_outputs/event_chance.
#   sbatch scinet/e29_job.sh            (sbatch --partition=debug --time=00:50:00 scinet/e29_job.sh smoke: a dry run)
#SBATCH --account=def-azauft
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=192
#SBATCH --time=04:00:00
#SBATCH --job-name=kite-e29
#SBATCH --output=/scratch/sarapr06/kite_logs/%x-%j.out
source /project/def-azauft/sarapr06/kite/scinet/env.sh
set -e
LIMIT=0; [ "$1" = smoke ] && LIMIT=3
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for c in shhs1 shhs2; do
  python -u -m analysis.event_chance --phase score --cohort $c --workers 180 --limit $LIMIT
done
python -u -m analysis.event_chance --phase chance --workers 180
echo done
