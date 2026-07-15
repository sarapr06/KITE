"""ECG+EMG sequence packaging for CNN-LSTM (ICITEE CNN-LSTM style).

Paper: DOI 10.1109/ICITEE66631.2025.11338465 used 30 s event slices.
Here we keep KITE pre-apnea 60 s windows and stack ECG+EMG as channels.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

from pipeline.config import CONFIG, Config


def pack_ecg_emg_sequence(
    channels: Dict[str, np.ndarray],
    cfg: Config = CONFIG,
) -> np.ndarray:
    """Return float32 array shaped (2, T) = [ECG, EMG], optionally subsampled."""
    ecg = channels["ecg"].astype(np.float32)
    emg = channels["emg"].astype(np.float32)
    n = min(len(ecg), len(emg))
    ecg, emg = ecg[:n], emg[:n]
    # Per-window z-score normalization (paper-style normalize).
    def _z(x: np.ndarray) -> np.ndarray:
        mu, sd = float(x.mean()), float(x.std())
        return (x - mu) / (sd + 1e-8)

    stacked = np.stack([_z(ecg), _z(emg)], axis=0)
    sub = max(1, cfg.cnn_lstm.subsample)
    return stacked[:, ::sub].astype(np.float32)
