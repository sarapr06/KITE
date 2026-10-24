"""CWT scalograms for DCNN (EMBC 2024 style).

Paper: Rehman et al., EMBC 2024 (DOI 10.1109/EMBC53108.2024.10781604).
Chin EMG -> continuous wavelet transform -> deep CNN.
"""
from __future__ import annotations

import numpy as np

from pipeline.config import CONFIG, Config


def signal_to_scalogram(window: np.ndarray, fs: float, cfg: Config = CONFIG) -> np.ndarray:
    """Return normalized log-magnitude CWT scalogram (n_scales, time)."""
    import pywt

    f_min = cfg.cwt.f_min
    f_max = min(cfg.cwt.f_max, 0.45 * fs)
    freqs = np.linspace(f_min, f_max, cfg.cwt.n_scales)
    # Scale for Morlet: scale = fc * fs / f
    wavelet = cfg.cwt.wavelet
    try:
        fc = pywt.central_frequency(wavelet)
    except Exception:
        fc = 0.8125  # common default for morl
    scales = fc * fs / np.maximum(freqs, 1e-6)
    # precision=10 is what the v3 caches (and the trained DCNN) were built with;
    # PyWavelets now defaults to 12, which changes the low-frequency rows.
    coef, _ = pywt.cwt(window.astype(np.float64), scales, wavelet, sampling_period=1.0 / fs, precision=10)
    mag = np.abs(coef)
    log_spec = 20.0 * np.log10(mag + 1e-10)
    log_spec = np.maximum(log_spec, log_spec.max() - cfg.cwt.top_db)
    spec_min, spec_max = log_spec.min(), log_spec.max()
    if spec_max - spec_min < 1e-8:
        norm = np.zeros_like(log_spec)
    else:
        norm = (log_spec - spec_min) / (spec_max - spec_min)
    return norm.astype(np.float32)
