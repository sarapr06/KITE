"""Wavelet nonlinear features on EMG+ECG+EEG for MLP (KBEI 2019 style).

Paper: Karimi Moridani et al., 5th KBEI Conf., 2019 — multi-signal wavelet
features into an MLP. Adapted to SHHS2 pre-apnea windows.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

FEATURE_NAMES: List[str] = []  # filled lazily after first extract


def _wavelet_channel_features(x: np.ndarray, wavelet: str = "db4", level: int = 4) -> np.ndarray:
    import pywt

    x = x.astype(np.float64)
    max_level = pywt.dwt_max_level(len(x), pywt.Wavelet(wavelet).dec_len)
    level = min(level, max_level) if max_level > 0 else 1
    coeffs = pywt.wavedec(x, wavelet, level=level)
    feats: List[float] = []
    for c in coeffs:
        c = np.asarray(c, dtype=np.float64)
        energy = float(np.sum(c ** 2))
        abs_c = np.abs(c) + 1e-12
        p = abs_c / np.sum(abs_c)
        entropy = float(-np.sum(p * np.log(p)))
        feats.extend(
            [
                energy,
                entropy,
                float(np.mean(c)),
                float(np.std(c)),
                float(np.max(abs_c)),
            ]
        )
    return np.asarray(feats, dtype=np.float32)


def extract_wavelet_multimodal_features(
    channels: Dict[str, np.ndarray], order: tuple = ("emg", "ecg", "eeg")
) -> np.ndarray:
    parts = []
    names: List[str] = []
    for key in order:
        if key not in channels:
            raise KeyError(f"Missing channel '{key}' for wavelet features")
        f = _wavelet_channel_features(channels[key])
        parts.append(f)
        for i in range(len(f)):
            names.append(f"{key}_{i}")
    global FEATURE_NAMES
    FEATURE_NAMES = names
    return np.concatenate(parts).astype(np.float32)
