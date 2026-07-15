"""MU-proxy SEMG features for RF / SVM (EAAI 2024 style).

Paper: DOI 10.1016/j.engappai.2024.109534 used motor-unit decomposition from
chin EMG. SHHS2 bipolar chin cannot faithfully run HD-EMG MU decomposition, so
we extract paper-like SEMG time/frequency statistics as an intentional proxy.
"""
from __future__ import annotations

from typing import List

import numpy as np
from scipy.signal import welch

FEATURE_NAMES: List[str] = [
    "rms",
    "mav",
    "zc",
    "ssc",
    "wl",
    "var",
    "mean_freq",
    "median_freq",
    "spec_moment1",
    "spec_moment2",
    "peak_freq",
    "band_energy_low",
    "band_energy_high",
]


def _zero_crossings(x: np.ndarray, thr: float = 1e-6) -> int:
    s = np.sign(x)
    s[s == 0] = 1
    return int(np.sum(((s[1:] * s[:-1]) < 0) & (np.abs(np.diff(x)) >= thr)))


def _slope_sign_changes(x: np.ndarray, thr: float = 1e-6) -> int:
    d = np.diff(x)
    return int(np.sum(((d[1:] * d[:-1]) < 0) & (np.abs(d[1:]) >= thr) & (np.abs(d[:-1]) >= thr)))


def extract_mu_proxy_features(window: np.ndarray, fs: float) -> np.ndarray:
    x = window.astype(np.float64)
    rms = float(np.sqrt(np.mean(x ** 2)))
    mav = float(np.mean(np.abs(x)))
    zc = float(_zero_crossings(x))
    ssc = float(_slope_sign_changes(x))
    wl = float(np.sum(np.abs(np.diff(x))))
    var = float(np.var(x))

    nperseg = min(256, len(x))
    freqs, psd = welch(x, fs=fs, nperseg=nperseg)
    psd = np.maximum(psd, 1e-18)
    psum = float(np.sum(psd))
    mean_freq = float(np.sum(freqs * psd) / psum)
    cum = np.cumsum(psd)
    median_freq = float(freqs[np.searchsorted(cum, 0.5 * cum[-1])])
    m1 = float(np.sum(freqs * psd) / psum)
    m2 = float(np.sum((freqs ** 2) * psd) / psum)
    peak_freq = float(freqs[int(np.argmax(psd))])
    low = float(np.sum(psd[freqs <= 30.0]))
    high = float(np.sum(psd[freqs > 30.0]))

    return np.asarray(
        [rms, mav, zc, ssc, wl, var, mean_freq, median_freq, m1, m2, peak_freq, low, high],
        dtype=np.float32,
    )
