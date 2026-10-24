"""Surface-EMG feature set of Rehman et al. (EAAI 2025 Table 2; ESWA 2027 Table 1).

Definitions follow Phinyomark et al. (Expert Syst Appl 2012) and the equations
printed in those tables, with three deliberate choices:

* Features are computed on the band-passed chin EMG in microvolts. Rehman et
  al. z-scored each epoch first, which forces RMS/SD to ~1 and discards the
  amplitude information that chin-EMG tone carries.
* Threshold counts (ZC, SSC, WAMP, MYOP, PHASIC) use a per-patient threshold
  relative to that patient's event-free-sleep RMS, so they are comparable
  across SHHS1 (125 Hz, +/-31.25 uV) and SHHS2 (128 Hz, +/-31.5 uV) hardware.
* MMAV2 uses the symmetric taper |4(i-N)/N| on the last quarter; the printed
  equation gives negative weights there, which is not a meaningful MAV.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
from scipy.signal import welch

FEATURES: List[Tuple[str, str, str]] = [
    # (abbreviation, name, equation as printed in the feature table)
    ("MAV", "Mean absolute value", "(1/N) sum|x_i|"),
    ("RMS", "Root mean square", "sqrt((1/N) sum x_i^2)"),
    ("VAR", "Variance of EMG", "(1/(N-1)) sum x_i^2"),
    ("SD", "Standard deviation", "sqrt((1/(N-1)) sum (x_i-mu)^2)"),
    ("WL", "Waveform length", "sum|x_{i+1}-x_i|"),
    ("IEMG", "Integrated EMG", "sum|x_i|"),
    ("SSI", "Simple square integral", "sum x_i^2"),
    ("LOG", "Log detector", "exp((1/N) sum log|x_i|)"),
    ("AAC", "Average amplitude change", "(1/N) sum|x_{i+1}-x_i|"),
    ("DASDV", "Difference absolute standard deviation value", "sqrt((1/(N-1)) sum (x_{i+1}-x_i)^2)"),
    ("MMAV1", "Modified mean absolute value 1", "(1/N) sum w_i|x_i|, w=1 in [0.25N,0.75N] else 0.5"),
    ("MMAV2", "Modified mean absolute value 2", "(1/N) sum w_i|x_i|, trapezoidal w"),
    ("EMAV", "Enhanced mean absolute value", "(1/N) sum |x_i|^p, p=0.75 in [0.2N,0.8N] else 0.5"),
    ("EWL", "Enhanced wavelength", "sum |x_{i+1}-x_i|^p, p as EMAV"),
    ("ZC", "Zero crossings", "#{x_i x_{i+1}<0 and |x_i-x_{i+1}|>=T}"),
    ("SSC", "Slope sign changes", "#{(x_i-x_{i-1})(x_i-x_{i+1})>=T^2}"),
    ("WAMP", "Willison amplitude", "#{|x_i-x_{i+1}|>=T}"),
    ("MYOP", "Myopulse percentage rate", "(1/N) #{|x_i|>=T_myo}"),
    ("TM3", "Third temporal moment", "|(1/N) sum x_i^3|"),
    ("V3", "V-order (v=3)", "((1/N) sum |x_i|^3)^(1/3)"),
    ("SKEW", "Skewness", "(1/N) sum ((x_i-mu)/sigma)^3"),
    ("KURT", "Kurtosis", "(1/N) sum ((x_i-mu)/sigma)^4"),
    ("MFL", "Maximum fractal length", "log10(sqrt(sum (x_{i+1}-x_i)^2))"),
    ("LTKEO", "Log Teager-Kaiser energy operator", "ln(sum x_i^2 - x_{i-1}x_{i+1})"),
    ("HMOB", "Hjorth mobility", "sqrt(var(x')/var(x))"),
    ("HCOMP", "Hjorth complexity", "mobility(x')/mobility(x)"),
    ("MNF", "Mean frequency", "sum f P(f) / sum P(f)"),
    ("MDF", "Median frequency", "f at half of cumulative power"),
    ("PKF", "Peak frequency", "argmax_f P(f)"),
    ("TTP", "Total power (10-57.6 Hz)", "sum P(f)"),
    ("SPEN", "Spectral entropy (normalised)", "-sum p(f) log p(f) / log K"),
    ("PRHL", "High/low band power ratio", "P(30-57.6 Hz) / P(10-30 Hz)"),
    ("PHASIC", "Phasic burst fraction", "fraction of 0.25-s sub-windows with RMS > 2 RMS_ref"),
]
NAMES: List[str] = [f[0] for f in FEATURES]

BAND = (10.0, 57.6)  # effective pass band of the pipeline filter at 128 Hz


def semg_features(X: np.ndarray, fs: float, rms_ref: float) -> np.ndarray:
    """Return (n_windows, len(NAMES)) features for equal-length windows X (uV)."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    n, N = X.shape
    if n == 0:
        return np.zeros((0, len(NAMES)), dtype=np.float32)
    eps = 1e-12
    thr = 0.25 * rms_ref        # difference threshold for ZC / SSC / WAMP
    thr_myo = 1.0 * rms_ref     # amplitude threshold for MYOP

    ax = np.abs(X)
    dx = np.diff(X, axis=1)
    adx = np.abs(dx)
    x2 = X * X
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, ddof=1, keepdims=True) + eps
    idx = np.arange(N)

    mav = ax.mean(1)
    rms = np.sqrt(x2.mean(1))
    var = x2.sum(1) / (N - 1)
    sdv = sd[:, 0]
    wl = adx.sum(1)
    iemg = ax.sum(1)
    ssi = x2.sum(1)
    logd = np.exp(np.log(ax + eps).mean(1))
    aac = adx.mean(1)
    dasdv = np.sqrt((dx * dx).sum(1) / (N - 1))

    w1 = np.where((idx >= 0.25 * N) & (idx <= 0.75 * N), 1.0, 0.5)
    mmav1 = (ax * w1).mean(1)
    w2 = np.where(idx < 0.25 * N, 4.0 * idx / N, np.where(idx > 0.75 * N, np.abs(4.0 * (idx - N) / N), 1.0))
    mmav2 = (ax * w2).mean(1)
    p = np.where((idx >= 0.2 * N) & (idx <= 0.8 * N), 0.75, 0.5)
    emav = (ax ** p).mean(1)
    ewl = (adx ** p[:-1]).sum(1)

    zc = (((X[:, :-1] * X[:, 1:]) < 0) & (adx >= thr)).sum(1)
    ssc = ((-dx[:, :-1] * dx[:, 1:]) >= thr * thr).sum(1)
    wamp = (adx >= thr).sum(1)
    myop = (ax >= thr_myo).mean(1)

    tm3 = np.abs((X ** 3).mean(1))
    v3 = np.cbrt((ax ** 3).mean(1))
    z = (X - mu) / sd
    skew = (z ** 3).mean(1)
    kurt = (z ** 4).mean(1)
    mfl = np.log10(np.sqrt((dx * dx).sum(1)) + eps)
    tkeo = (x2[:, 1:-1] - X[:, :-2] * X[:, 2:]).sum(1)
    ltkeo = np.log(np.maximum(tkeo, eps))

    var_x = X.var(1) + eps
    var_d = dx.var(1) + eps
    ddx = np.diff(dx, axis=1)
    mob = np.sqrt(var_d / var_x)
    comp = np.sqrt((ddx.var(1) + eps) / var_d) / mob

    nper = min(256, N)
    f, P = welch(X, fs=fs, window="hamming", nperseg=nper, noverlap=nper // 2, axis=-1)
    band = (f >= BAND[0]) & (f <= BAND[1])
    fb, Pb = f[band], np.maximum(P[:, band], 1e-30)
    tot = Pb.sum(1)
    mnf = (fb * Pb).sum(1) / tot
    cum = np.cumsum(Pb, axis=1)
    mdf = fb[np.argmax(cum >= 0.5 * cum[:, -1:], axis=1)]
    pkf = fb[np.argmax(Pb, axis=1)]
    pn = Pb / tot[:, None]
    spen = -(pn * np.log(pn)).sum(1) / np.log(Pb.shape[1])
    lo = Pb[:, fb < 30.0].sum(1)
    hi = Pb[:, fb >= 30.0].sum(1)
    prhl = hi / (lo + 1e-30)

    sub = int(round(0.25 * fs))
    nsub = N // sub
    if nsub > 0:
        sr = np.sqrt((x2[:, : nsub * sub].reshape(n, nsub, sub)).mean(2))
        phasic = (sr > 2.0 * rms_ref).mean(1)
    else:
        phasic = np.zeros(n)

    out = np.column_stack(
        [mav, rms, var, sdv, wl, iemg, ssi, logd, aac, dasdv, mmav1, mmav2, emav, ewl,
         zc, ssc, wamp, myop, tm3, v3, skew, kurt, mfl, ltkeo, mob, comp,
         mnf, mdf, pkf, tot, spen, prhl, phasic]
    )
    return out.astype(np.float32)
