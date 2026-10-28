#!/bin/bash
# E27: every Vetter et al. model, both visits, 3 seeds, 48 runs at a time with 4 threads each; then the
# evaluation, then E28 whole-night scoring for the stride analysis. Needs the v3 patient splits
# (pipeline_outputs/split.json for SHHS2, pipeline_outputs/shhs1/split.json for SHHS1, from the MAK drive). Finished runs are skipped, so it is safe to resubmit.
#   sbatch scinet/vetter_train_job.sh
#SBATCH --account=def-azauft
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=192
#SBATCH --time=06:00:00
#SBATCH --job-name=kite-vetter-train
#SBATCH --output=/scratch/sarapr06/kite_logs/%x-%j.out
source /project/def-azauft/sarapr06/kite/scinet/env.sh
set -e
export VETTER_THREADS=4 OMP_NUM_THREADS=4
runs=()
for c in shhs2 shhs1; do
  for r in paper_lag15 v3w10 v3w30 paper_lag0 paper_lag30 paper_lag60 paper_lag90 paper_lag120 paper_lag150 \
           paper_lag15_gap_airflow paper_lag15_gap_effort paper_lag15_gap_hr paper_lag15_gap_spo2 \
           v3w10_gap_airflow v3w10_gap_effort v3w10_gap_hr v3w10_gap_spo2; do
    for s in 0 1 2; do runs+=("$c $r $s"); done
  done
done
printf '%s\n' "${runs[@]}" | xargs -P 48 -L 1 sh -c \
  'python -u -m analysis.vetter_nam --phase train --cohort $0 --run $1 --seeds $2 > /scratch/sarapr06/kite_logs/vetter2_$0_$1_s$2.log 2>&1 \
   && echo "ok $0 $1 s$2" || echo "FAILED $0 $1 s$2"'
python -u -m analysis.vetter_nam --phase eval
export STRIDE_THREADS=4
for c in shhs2 shhs1; do
  python -u -m analysis.stride_sweep --phase score --cohort $c --run v3w10 --workers 46
done
python -u -m analysis.stride_sweep --phase events --run v3w10
python -u -m analysis.stride_sweep --phase chance --run v3w10 --workers 48
python -u -m analysis.stride_sweep --phase timing --cohort shhs2 --run v3w10 --nights 3
