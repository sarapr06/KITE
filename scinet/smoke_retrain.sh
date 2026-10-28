#!/bin/bash
# Smoke test and timing of analysis.retrain_cnn on a CPU node: one epoch on a few recordings per split, then
# scoring and evaluation into the smoke outputs (pipeline_outputs/v3_retrain/smoke).
#   sbatch scinet/smoke_retrain.sh
#SBATCH --account=def-azauft
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=192
#SBATCH --time=01:00:00
#SBATCH --job-name=kite-smoke-retrain
#SBATCH --output=/scratch/sarapr06/kite_logs/%x-%j.out
source /project/def-azauft/sarapr06/kite/scinet/env.sh
R="python -u -m analysis.retrain_cnn --cohort shhs1 --device cpu --limit 60"
# timing: one EfficientNet run at 4, 16 and 48 threads, side by side with the other networks at 16
for t in 4 16 48; do
  (export OMP_NUM_THREADS=$t; /usr/bin/time -f "efficientnet h0rerun_s$t: %e s, %M KB" \
     $R --phase train --model efficientnet --variant h0rerun_s$t) > /scratch/sarapr06/kite_logs/smoke_eff_t$t.log 2>&1 &
done
for m in mobilenet resnet50 vgg16 dcnn_scalogram rf_mu; do
  (export OMP_NUM_THREADS=16; /usr/bin/time -f "$m h0rerun: %e s, %M KB" \
     $R --phase train --model $m --variant h0rerun) > /scratch/sarapr06/kite_logs/smoke_$m.log 2>&1 &
done
wait
grep -h " s, " /scratch/sarapr06/kite_logs/smoke_*.log
export OMP_NUM_THREADS=16
for m in efficientnet mobilenet resnet50 vgg16 dcnn_scalogram rf_mu; do $R --phase score --model $m; done
$R --phase eval
