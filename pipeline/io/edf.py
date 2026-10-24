"""Multi-channel EDF loading for SHHS2 (chin EMG, ECG, EEG)."""
from __future__ import annotations

import warnings
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from pipeline.config import CONFIG, Config
from pipeline.utils import get_logger

LOG = get_logger("pipeline.io.edf")


def find_channel(channel_names: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    lowered = {name.lower(): name for name in channel_names}
    for cand in candidates:
        if cand.lower() in lowered:
            return lowered[cand.lower()]
    for cand in candidates:
        for low, orig in lowered.items():
            if cand.lower() in low:
                return orig
    return None


def resample_to(signal: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    if abs(fs_in - fs_out) < 1e-6:
        return signal
    from scipy.signal import resample_poly

    frac = Fraction(fs_out / fs_in).limit_denominator(1000)
    return resample_poly(signal, frac.numerator, frac.denominator)


def apply_filters(
    signal: np.ndarray,
    fs: float,
    bp_low: float,
    bp_high: float,
    cfg: Config = CONFIG,
) -> np.ndarray:
    from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos

    nyq = fs / 2.0
    if cfg.signal.notch_freq < nyq:
        b, a = iirnotch(cfg.signal.notch_freq, cfg.signal.notch_q, fs)
        signal = sosfiltfilt(tf2sos(b, a), signal)

    high = min(bp_high, 0.45 * fs)
    low = bp_low
    if high <= low:
        LOG.warning("Invalid band (%.1f-%.1f Hz) at fs=%.1f; skipping BP.", low, high, fs)
        return signal.astype(np.float32)
    sos_bp = butter(
        cfg.signal.bp_order,
        [low / nyq, high / nyq],
        btype="bandpass",
        output="sos",
    )
    return sosfiltfilt(sos_bp, signal).astype(np.float32)


def read_edf_header(edf_path):
    """Minimal EDF header: labels, samples per record, scaling, record layout."""
    with open(edf_path, "rb") as fh:
        hdr = fh.read(256)
        ns = int(hdr[252:256].decode().strip())
        sh = fh.read(ns * 256)

    def col(off: int, width: int, cast=str):
        return [cast(sh[off * ns + i * width: off * ns + (i + 1) * width].decode("latin-1").strip())
                for i in range(ns)]

    return {
        "n_records": int(hdr[236:244].decode().strip()),
        "record_sec": float(hdr[244:252].decode().strip()),
        "header_bytes": 256 + ns * 256,
        "labels": col(0, 16),
        "pmin": col(104, 8, float), "pmax": col(112, 8, float),
        "dmin": col(120, 8, float), "dmax": col(128, 8, float),
        "nsamp": col(216, 8, int),
    }


def read_channel_fast(edf_path, label: str, header=None) -> Tuple[np.ndarray, float]:
    """One channel via a single sequential read.

    pyedflib's readSignal fetches a channel record by record (~40,000 small
    reads per night), which took ~3 s per file over USB; this takes ~0.1 s and
    returns bit-identical physical values (checked against pyedflib).
    """
    h = header or read_edf_header(edf_path)
    ch = h["labels"].index(label)
    total = sum(h["nsamp"])
    with open(edf_path, "rb") as fh:
        fh.seek(h["header_bytes"])
        data = np.fromfile(fh, dtype="<i2", count=h["n_records"] * total)
    n_rec = data.size // total
    off = sum(h["nsamp"][:ch])
    dig = data[: n_rec * total].reshape(n_rec, total)[:, off:off + h["nsamp"][ch]].reshape(-1).astype(np.float64)
    gain = (h["pmax"][ch] - h["pmin"][ch]) / (h["dmax"][ch] - h["dmin"][ch])
    offset = h["pmax"][ch] / gain - h["dmax"][ch]
    return gain * (dig + offset), h["nsamp"][ch] / h["record_sec"]


def _read_channels_fast(edf_path, needed: Dict[str, Sequence[str]]) -> Dict[str, Tuple[np.ndarray, float]]:
    h = read_edf_header(edf_path)
    out: Dict[str, Tuple[np.ndarray, float]] = {}
    for key, candidates in needed.items():
        ch = find_channel(h["labels"], candidates)
        if ch is not None:
            out[key] = read_channel_fast(edf_path, ch, h)
    return out


def _read_channels_pyedflib(
    edf_path, needed: Dict[str, Sequence[str]]
) -> Dict[str, Tuple[np.ndarray, float]]:
    try:
        return _read_channels_fast(edf_path, needed)
    except Exception as exc:  # unusual header: fall back to pyedflib
        LOG.debug("fast EDF read failed for %s (%s); using pyedflib", edf_path, exc)
    import pyedflib

    reader = pyedflib.EdfReader(str(edf_path))
    out: Dict[str, Tuple[np.ndarray, float]] = {}
    try:
        labels = reader.getSignalLabels()
        for key, candidates in needed.items():
            ch = find_channel(labels, candidates)
            if ch is None:
                continue
            idx = labels.index(ch)
            fs = float(reader.getSampleFrequency(idx))
            out[key] = (reader.readSignal(idx), fs)
    finally:
        reader.close()
    return out


def _read_channels_mne(
    edf_path, needed: Dict[str, Sequence[str]]
) -> Dict[str, Tuple[np.ndarray, float]]:
    import mne

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = mne.io.read_raw_edf(edf_path, preload=False, verbose="ERROR")
    out: Dict[str, Tuple[np.ndarray, float]] = {}
    picks: List[str] = []
    key_for: Dict[str, str] = {}
    for key, candidates in needed.items():
        ch = find_channel(raw.ch_names, candidates)
        if ch is None:
            continue
        picks.append(ch)
        key_for[ch] = key
    if not picks:
        return out
    raw.pick(picks)
    raw.load_data(verbose="ERROR")
    data = raw.get_data()
    fs = float(raw.info["sfreq"])
    for i, ch in enumerate(picks):
        out[key_for[ch]] = (data[i], fs)
    return out


def load_channels(
    edf_path,
    channels: Sequence[str] = ("emg",),
    cfg: Config = CONFIG,
) -> Dict[str, Tuple[np.ndarray, float]]:
    """Load, filter, and resample requested channels.

    Returns mapping channel_key -> (signal float32, target_fs).
    Raises ValueError if a required channel is missing.
    """
    cand_map = {
        "emg": cfg.signal.emg_channel_candidates,
        "ecg": cfg.signal.ecg_channel_candidates,
        "eeg": cfg.signal.eeg_channel_candidates,
    }
    needed = {k: cand_map[k] for k in channels if k in cand_map}
    try:
        raw = _read_channels_pyedflib(edf_path, needed)
    except ImportError:
        raw = _read_channels_mne(edf_path, needed)

    filter_params = {
        "emg": (cfg.signal.emg_target_fs, cfg.signal.emg_bp_low, cfg.signal.emg_bp_high),
        "ecg": (cfg.signal.ecg_target_fs, cfg.signal.ecg_bp_low, cfg.signal.ecg_bp_high),
        "eeg": (cfg.signal.eeg_target_fs, cfg.signal.eeg_bp_low, cfg.signal.eeg_bp_high),
    }

    out: Dict[str, Tuple[np.ndarray, float]] = {}
    for key in channels:
        if key not in raw:
            raise ValueError(f"Missing channel '{key}' in {edf_path}")
        sig, fs_native = raw[key]
        target_fs, lo, hi = filter_params[key]
        sig = resample_to(sig.astype(np.float64), fs_native, target_fs)
        sig = apply_filters(sig, target_fs, lo, hi, cfg)
        out[key] = (sig, target_fs)
    return out


def load_emg_signal(edf_path, cfg: Config = CONFIG) -> Tuple[np.ndarray, float]:
    ch = load_channels(edf_path, ("emg",), cfg)
    return ch["emg"]
