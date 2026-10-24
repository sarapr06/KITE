#!/usr/bin/env bash
set -euo pipefail
ROOT="/Volumes/MAK Drive/kite"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"
export KITE_DATA_ROOT="$ROOT/data"
export KITE_CACHE_ROOT="$ROOT/cache/v2"
export KITE_OUTPUT_ROOT="$ROOT/pipeline_outputs"
LOG="$ROOT/pipeline_outputs/full_pipeline.log"

log() { echo "$(date '+%Y-%m-%d %H:%M:%S') | $*" | tee -a "$LOG"; }

MODELS=(efficientnet mobilenet mlp vgg16 resnet50 rf_mu svm_mu cnn_lstm dcnn_scalogram rf_eeg_emg)

log "=== PREPROCESS all families ==="
python -u -m pipeline.preprocess --family all --workers 2 --resume 2>&1 | tee -a "$LOG"

log "=== TRAIN + EVALUATE all models ==="
for m in "${MODELS[@]}"; do
  log "--- train $m ---"
  python -u -m pipeline.train --model "$m" 2>&1 | tee -a "$LOG"
  log "--- evaluate $m ---"
  python -u -m pipeline.evaluate --model "$m" --target-sensitivity 0.90 2>&1 | tee -a "$LOG"
done

log "=== COMPARE ==="
python -u -m pipeline.compare 2>&1 | tee -a "$LOG"
log "=== PIPELINE COMPLETE ==="
