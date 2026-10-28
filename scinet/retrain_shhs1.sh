#!/bin/bash
# E25 on SHHS1, as on SHHS2: every network re-trained on positives 5 s before onset (h5), and EfficientNet re-run at
# onset and at 5 s with seeds 1 and 2 (h0rerun, h0rerun_s1/_s2, h5_s1/_s2) and trained at 1 s and 10 s (h1, h10).
# The seed-42 EfficientNet h5 and ctx runs come from the Mac. Twelve trainings side by side at 16 threads each
# (one node), then scoring per network, then the evaluation over both cohorts. Resumable: trained variants and
# existing prediction files are skipped.
#   sbatch scinet/retrain_shhs1.sh
#SBATCH --account=def-azauft
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=192
#SBATCH --time=10:00:00
#SBATCH --job-name=kite-retrain-shhs1
#SBATCH --output=/scratch/sarapr06/kite_logs/%x-%j.out
source /project/def-azauft/sarapr06/kite/scinet/env.sh
LOGS=/scratch/sarapr06/kite_logs/retrain_shhs1
mkdir -p $LOGS
R="python -u -m analysis.retrain_cnn --cohort shhs1 --device cpu"
run() {  # model variant
  OMP_NUM_THREADS=16 $R --phase train --model $1 --variant $2 > $LOGS/train_$1_$2.log 2>&1 \
    && echo "$(date +%T) trained $1 $2" || echo "$(date +%T) FAILED $1 $2"
}
for v in h0rerun h0rerun_s1 h0rerun_s2 h5_s1 h5_s2 h1 h10; do run efficientnet $v & done
for m in mobilenet resnet50 vgg16 dcnn_scalogram rf_mu; do run $m h5 & done
wait
for m in efficientnet mobilenet resnet50 vgg16 dcnn_scalogram rf_mu; do
  (OMP_NUM_THREADS=32 $R --phase score --model $m > $LOGS/score_$m.log 2>&1 \
     && echo "$(date +%T) scored $m" || echo "$(date +%T) FAILED score $m") &
done
wait
python -u -m analysis.retrain_cnn --phase eval > $LOGS/eval.log 2>&1 && echo "$(date +%T) evaluated" || echo "$(date +%T) FAILED eval"
