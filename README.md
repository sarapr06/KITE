# Pre-Apnea / Pre-Hypopnea Detection — Multi-Model Pipeline (SHHS2)

Detects the **60 seconds immediately preceding** apnea/hypopnea events on SHHS2
PSG recordings. Implements the top-10 research architectures from the KITE
literature table, adapted to channels SHHS2 provides (chin EMG, ECG, EEG) while
keeping the **pre-apnea** labeling (not the papers' during-event labels).

The previous MobileNet-only code lives in [`draft1/`](draft1/).

## Models

| Rank | CLI name | Representation | Trainer |
|------|----------|----------------|---------|
| 1 | `efficientnet` | Chin EMG STFT spectrogram | PyTorch |
| 2 | `mobilenet` | Chin EMG STFT spectrogram | PyTorch |
| 3 | `mlp` | EMG+ECG+EEG wavelet features | sklearn |
| 4 | `vgg16` | Chin EMG STFT spectrogram | PyTorch |
| 5 | `resnet50` | Chin EMG STFT spectrogram | PyTorch |
| 6 | `rf_mu` | Chin EMG MU-proxy SEMG features | sklearn |
| 7 | `svm_mu` | Chin EMG MU-proxy SEMG features | sklearn |
| 8 | `cnn_lstm` | ECG+EMG sequences | PyTorch |
| 9 | `dcnn_scalogram` | Chin EMG CWT scalogram | PyTorch |
| 10 | `rf_eeg_emg` | EEG+EMG handcrafted features | sklearn |

Intentional deviations (documented in `pipeline/config.py` `MODEL_SPECS`):
- Pre-apnea 60 s windows instead of paper event-detection labels.
- SHHS2 only (proprietary paper datasets not available).
- `rf_mu` / `svm_mu` use SEMG feature proxies (bipolar chin cannot do HD-EMG MU decomposition).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run modules from the **project root** so `pipeline` imports resolve.

## Usage

```bash
# 1. Extract archives (optional; EDFs may already be under data/edf/)
python -m pipeline.extract_data

# 2. Build representation caches (smoke-test with --limit)
python -m pipeline.preprocess --family stft --limit 50
python -m pipeline.preprocess --family scalogram --limit 50
python -m pipeline.preprocess --family features_mu --limit 50
python -m pipeline.preprocess --family features_wavelet --limit 50
python -m pipeline.preprocess --family features_eeg_emg --limit 50
python -m pipeline.preprocess --family sequences --limit 50
# or: python -m pipeline.preprocess --family all --limit 50

# 3. Train (shared patient split written to pipeline_outputs/split.json)
python -m pipeline.train --model efficientnet
python -m pipeline.train --model mobilenet
python -m pipeline.train --model mlp
# ... any name from the table

# 4. Evaluate held-out test patients
python -m pipeline.evaluate --model mobilenet --target-sensitivity 0.90

# 5. Compare all evaluated models into one table
python -m pipeline.compare
```

## Layout

```
kite/
├── draft1/                 # archived MobileNet-only pipeline
├── pipeline/               # multi-model system
│   ├── config.py
│   ├── io/                 # EDF + NSRR XML
│   ├── windows.py          # shared pre-apnea windowing
│   ├── representations/    # STFT, CWT, features, sequences
│   ├── models/             # architecture registry
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   └── compare.py
├── data/                   # EDFs + annotations
├── cache/v2/               # representation caches
├── pipeline_outputs/       # per-model checkpoints + comparison.csv
├── outputs/                # draft1 training artifacts (untouched)
└── requirements.txt
```

## Metric philosophy

Sensitivity / F2 / PR-AUC drive model selection; accuracy is reported for the
research-table comparison but not used for early stopping.
