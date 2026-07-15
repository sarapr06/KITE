"""Handcrafted EEG+EMG features for Random Forest (NZRSI / bioRxiv 2024 style).

Paper: DOI 10.1101/2024.10.24.24316077. Adapted to SHHS2 pre-apnea windows.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy.signal import welch

FEATURE_NAMES: List[str] = [
    "emg_rms",
    "emg_mav",
    "emg_var",
    "emg_mean_freq",
    "emg_median_freq",
    "eeg_rms",
    "eeg_mav",
    "eeg_var",
    "eeg_delta",
    "eeg_theta",
    "eeg_alpha",
    "eeg_beta",
    "eeg_mean_freq",
    "ratio_emg_eeg_rms",
]


def _bandpower(freqs: np.ndarray, psd: np.ndarray, fmin: float, fmax: float) -> float:
    mask = (freqs >= fmin) & (freqs < fmax)
    if not np.any(mask):
        return 0.0
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(psd[mask], freqs[mask]))


def _spectral_stats(x: np.ndarray, fs: float):
    nperseg = min(256, len(x))
    freqs, psd = welch(x.astype(np.float64), fs=fs, nperseg=nperseg)
    psd = np.maximum(psd, 1e-18)
    psum = float(np.sum(psd))
    mean_f = float(np.sum(freqs * psd) / psum)
    cum = np.cumsum(psd)
    med_f = float(freqs[np.searchsorted(cum, 0.5 * cum[-1])])
    return freqs, psd, mean_f, med_f


def extract_eeg_emg_features(
    channels: Dict[str, np.ndarray], fs_emg: float, fs_eeg: float
) -> np.ndarray:
    emg = channels["emg"].astype(np.float64)
    eeg = channels["eeg"].astype(np.float64)

    emg_rms = float(np.sqrt(np.mean(emg ** 2)))
    emg_mav = float(np.mean(np.abs(emg)))
    emg_var = float(np.var(emg))
    _, _, emg_mf, emg_med = _spectral_stats(emg, fs_emg)

    eeg_rms = float(np.sqrt(np.mean(eeg ** 2)))
    eeg_mav = float(np.mean(np.abs(eeg)))
    eeg_var = float(np.var(eeg))
    freqs, psd, eeg_mf, _ = _spectral_stats(eeg, fs_eeg)
    delta = _bandpower(freqs, psd, 0.5, 4.0)
    theta = _bandpower(freqs, psd, 4.0, 8.0)
    alpha = _bandpower(freqs, psd, 8.0, 13.0)
    beta = _bandpower(freqs, psd, 13.0, 30.0)
    ratio = emg_rms / (eeg_rms + 1e-8)

    return np.asarray(
        [
            emg_rms,
            emg_mav,
            emg_var,
            emg_mf,
            emg_med,
            eeg_rms,
            eeg_mav,
            eeg_var,
            delta,
            theta,
            alpha,
            beta,
            eeg_mf,
            ratio,
        ],
        dtype=np.float32,
    )
