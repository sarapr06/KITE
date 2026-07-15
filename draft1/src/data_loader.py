"""EDF/annotation parsing, EMG filtering, windowing, STFT, and the torch Dataset.

This module is intentionally split into pure functions (usable during
preprocessing) plus a thin ``EMGSpectrogramDataset`` that only touches the
cached ``.npy`` spectrograms at training time.
"""
from __future__ import annotations

import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from config import CONFIG, Config
from utils import get_logger

LOG = get_logger("data")


# ===========================================================================
# Annotation parsing (NSRR XML)
# ===========================================================================

@dataclass
class ScoredEvent:
    """A single scored event from an NSRR annotation file."""

    concept: str  # raw EventConcept string, e.g. "Hypopnea|Hypopnea"
    start: float  # seconds from recording start
    duration: float  # seconds

    @property
    def end(self) -> float:
        return self.start + self.duration


def parse_annotations(xml_path: Path) -> List[ScoredEvent]:
    """Parse an NSRR ``-nsrr.xml`` file into a list of ScoredEvent objects.

    The NSRR schema is::

        <PSGAnnotation>
          <ScoredEvents>
            <ScoredEvent>
              <EventType>Respiratory|Respiratory</EventType>
              <EventConcept>Hypopnea|Hypopnea</EventConcept>
              <Start>123.4</Start>
              <Duration>15.0</Duration>
              ...
    """
    events: List[ScoredEvent] = []
    tree = ET.parse(xml_path)
    root = tree.getroot()
    for se in root.iter("ScoredEvent"):
        concept_el = se.find("EventConcept")
        start_el = se.find("Start")
        dur_el = se.find("Duration")
        if concept_el is None or start_el is None or dur_el is None:
            continue
        try:
            start = float(start_el.text)
            duration = float(dur_el.text)
        except (TypeError, ValueError):
            continue
        events.append(
            ScoredEvent(
                concept=(concept_el.text or "").strip(),
                start=start,
                duration=duration,
            )
        )
    return events


def filter_respiratory_events(
    events: Sequence[ScoredEvent], cfg: Config = CONFIG
) -> List[ScoredEvent]:
    """Return only apnea/hypopnea events (the positive-class triggers)."""
    keywords = cfg.window.apnea_keywords + cfg.window.hypopnea_keywords
    out = []
    for ev in events:
        low = ev.concept.lower()
        if any(k in low for k in keywords):
            out.append(ev)
    return sorted(out, key=lambda e: e.start)


def event_label(concept: str, cfg: Config = CONFIG) -> str:
    """Coarse label for a respiratory event concept ('apnea' or 'hypopnea')."""
    low = concept.lower()
    if any(k in low for k in cfg.window.hypopnea_keywords):
        return "hypopnea"
    if any(k in low for k in cfg.window.apnea_keywords):
        return "apnea"
    return "other"


# ===========================================================================
# EDF reading + filtering
# ===========================================================================

def _find_emg_channel(channel_names: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    """Case-insensitive substring match of a chin-EMG channel."""
    lowered = {name.lower(): name for name in channel_names}
    # Exact (case-insensitive) match first.
    for cand in candidates:
        if cand.lower() in lowered:
            return lowered[cand.lower()]
    # Then substring match.
    for cand in candidates:
        for low, orig in lowered.items():
            if cand.lower() in low:
                return orig
    return None


def _resample_to(signal: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    """Resample a 1D signal to fs_out using polyphase filtering."""
    if abs(fs_in - fs_out) < 1e-6:
        return signal
    from fractions import Fraction

    from scipy.signal import resample_poly

    frac = Fraction(fs_out / fs_in).limit_denominator(1000)
    return resample_poly(signal, frac.numerator, frac.denominator)


def load_emg_signal(
    edf_path: Path, cfg: Config = CONFIG
) -> Tuple[np.ndarray, float]:
    """Load and preprocess the chin-EMG channel from an EDF file.

    Reads ONLY the chin-EMG channel at its native rate via ``pyedflib`` (much
    faster than ``mne`` for multi-rate EDFs, which would upsample every channel
    to the maximum rate). Falls back to ``mne`` if pyedflib is unavailable.

    Returns ``(signal, fs)`` filtered and resampled to ``cfg.signal.target_fs``.
    Raises ValueError if no EMG channel is found.
    """
    try:
        signal, fs_native = _read_emg_pyedflib(edf_path, cfg)
    except ImportError:
        signal, fs_native = _read_emg_mne(edf_path, cfg)

    signal = _resample_to(signal.astype(np.float64), fs_native, cfg.signal.target_fs)
    fs = cfg.signal.target_fs
    signal = apply_filters(signal, fs, cfg)
    return signal, fs


def _read_emg_pyedflib(edf_path: Path, cfg: Config) -> Tuple[np.ndarray, float]:
    """Read just the EMG channel using pyedflib (single-signal read)."""
    import pyedflib

    reader = pyedflib.EdfReader(str(edf_path))
    try:
        labels = reader.getSignalLabels()
        ch = _find_emg_channel(labels, cfg.signal.emg_channel_candidates)
        if ch is None:
            raise ValueError(
                f"No EMG channel in {edf_path.name}. Channels: {labels}"
            )
        idx = labels.index(ch)
        fs_native = float(reader.getSampleFrequency(idx))
        signal = reader.readSignal(idx)
    finally:
        reader.close()
    return signal, fs_native


def _read_emg_mne(edf_path: Path, cfg: Config) -> Tuple[np.ndarray, float]:
    """Fallback EMG reader using mne."""
    import mne

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = mne.io.read_raw_edf(edf_path, preload=False, verbose="ERROR")
    ch = _find_emg_channel(raw.ch_names, cfg.signal.emg_channel_candidates)
    if ch is None:
        raise ValueError(f"No EMG channel in {edf_path.name}. Channels: {raw.ch_names}")
    raw.pick([ch])
    raw.load_data(verbose="ERROR")
    return raw.get_data()[0], float(raw.info["sfreq"])


def apply_filters(signal: np.ndarray, fs: float, cfg: Config = CONFIG) -> np.ndarray:
    """Apply a notch + adaptive bandpass to a 1D EMG signal."""
    from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos

    nyq = fs / 2.0

    # Powerline notch (skip if above Nyquist).
    if cfg.signal.notch_freq < nyq:
        b, a = iirnotch(cfg.signal.notch_freq, cfg.signal.notch_q, fs)
        sos_notch = tf2sos(b, a)
        signal = sosfiltfilt(sos_notch, signal)

    # Adaptive bandpass: cap the high cutoff below Nyquist.
    high = min(cfg.signal.bp_high, 0.45 * fs)
    low = cfg.signal.bp_low
    if high <= low:
        LOG.warning("Invalid band (%.1f-%.1f Hz) at fs=%.1f; skipping BP.", low, high, fs)
        return signal.astype(np.float32)
    sos_bp = butter(
        cfg.signal.bp_order,
        [low / nyq, high / nyq],
        btype="bandpass",
        output="sos",
    )
    signal = sosfiltfilt(sos_bp, signal)
    return signal.astype(np.float32)


# ===========================================================================
# Windowing
# ===========================================================================

def _overlaps_any(start: float, end: float, events: Sequence[ScoredEvent], guard: float = 0.0) -> bool:
    """True if [start-guard, end+guard] intersects any event interval."""
    for ev in events:
        if end + guard > ev.start and start - guard < ev.end:
            return True
    return False


def extract_positive_windows(
    signal: np.ndarray,
    fs: float,
    resp_events: Sequence[ScoredEvent],
    cfg: Config = CONFIG,
) -> List[Tuple[np.ndarray, str]]:
    """Extract the 60 s window immediately preceding each respiratory event.

    Returns a list of ``(window_signal, event_type)`` tuples. Windows that run
    off the start of the recording, or that overlap a *prior* respiratory
    event, are skipped to avoid leaking event physiology into the label.
    """
    win_len = int(round(cfg.window.window_sec * fs))
    gap = int(round(cfg.window.pre_event_gap_sec * fs))
    out: List[Tuple[np.ndarray, str]] = []

    for ev in resp_events:
        end_idx = int(round(ev.start * fs)) - gap
        start_idx = end_idx - win_len
        if start_idx < 0 or end_idx > len(signal):
            continue
        w_start = start_idx / fs
        w_end = end_idx / fs
        # The pre-event window itself must be free of other events.
        if _overlaps_any(w_start, w_end, resp_events):
            continue
        window = signal[start_idx:end_idx]
        if len(window) != win_len:
            continue
        out.append((window.copy(), event_label(ev.concept, cfg)))
    return out


def extract_negative_windows(
    signal: np.ndarray,
    fs: float,
    resp_events: Sequence[ScoredEvent],
    cfg: Config = CONFIG,
    rng: Optional[np.random.Generator] = None,
) -> List[np.ndarray]:
    """Randomly sample 60 s windows with no respiratory event within +/-120 s."""
    if rng is None:
        rng = np.random.default_rng(cfg.split.seed)

    win_len = int(round(cfg.window.window_sec * fs))
    guard = cfg.window.negative_guard_sec
    n_samples = len(signal)
    if n_samples <= win_len:
        return []

    max_neg = cfg.window.max_negatives_per_patient
    out: List[np.ndarray] = []
    attempts = 0
    max_attempts = (max_neg or 50) * 20

    while (max_neg is None or len(out) < max_neg) and attempts < max_attempts:
        attempts += 1
        start_idx = int(rng.integers(0, n_samples - win_len))
        w_start = start_idx / fs
        w_end = (start_idx + win_len) / fs
        if _overlaps_any(w_start, w_end, resp_events, guard=guard):
            continue
        out.append(signal[start_idx : start_idx + win_len].copy())
    return out


# ===========================================================================
# STFT spectrogram
# ===========================================================================

def signal_to_spectrogram(window: np.ndarray, fs: float, cfg: Config = CONFIG) -> np.ndarray:
    """Convert a 1D window to a normalized log-magnitude STFT spectrogram.

    Returns a float32 2D array in [0, 1] with shape (freq_bins, time_frames).
    """
    from scipy.signal import stft

    nperseg = min(cfg.stft.nperseg, len(window))
    noverlap = min(cfg.stft.noverlap, nperseg - 1)
    _, _, zxx = stft(
        window,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=cfg.stft.nfft,
        boundary=None,
        padded=False,
    )
    mag = np.abs(zxx)
    # Log power in dB, clipped to a fixed dynamic range for stable scaling.
    log_spec = 20.0 * np.log10(mag + 1e-10)
    log_spec = np.maximum(log_spec, log_spec.max() - cfg.stft.top_db)
    # Normalize to [0, 1].
    spec_min, spec_max = log_spec.min(), log_spec.max()
    if spec_max - spec_min < 1e-8:
        norm = np.zeros_like(log_spec)
    else:
        norm = (log_spec - spec_min) / (spec_max - spec_min)
    return norm.astype(np.float32)


# ===========================================================================
# Torch Dataset (reads the cache only)
# ===========================================================================

class EMGSpectrogramDataset:
    """Torch Dataset over cached ``.npy`` spectrograms listed in a manifest.

    Defined lazily (torch imported inside methods) so this module imports even
    where torch is unavailable, e.g. during pure preprocessing.
    """

    def __init__(self, rows: List[dict], cfg: Config = CONFIG, augment: bool = False):
        self.rows = rows
        self.cfg = cfg
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        import torch
        import torch.nn.functional as F

        row = self.rows[idx]
        spec = np.load(row["npy_path"]).astype(np.float32)
        label = int(row["label"])

        tensor = torch.from_numpy(spec).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
        h, w = self.cfg.model.image_size
        tensor = F.interpolate(tensor, size=(h, w), mode="bilinear", align_corners=False)
        tensor = tensor.squeeze(0)  # (1, H, W)

        if self.cfg.model.in_channels == 3:
            tensor = tensor.repeat(3, 1, 1)  # (3, H, W)

        if self.augment:
            tensor = _spec_augment(tensor)

        return tensor, torch.tensor(label, dtype=torch.float32)


def _spec_augment(tensor):
    """Light SpecAugment-style masking for training robustness."""
    import torch

    c, h, w = tensor.shape
    out = tensor.clone()
    # Frequency mask.
    if torch.rand(1).item() < 0.5:
        f = int(torch.randint(0, max(1, h // 8), (1,)).item())
        f0 = int(torch.randint(0, max(1, h - f), (1,)).item())
        out[:, f0 : f0 + f, :] = 0.0
    # Time mask.
    if torch.rand(1).item() < 0.5:
        t = int(torch.randint(0, max(1, w // 8), (1,)).item())
        t0 = int(torch.randint(0, max(1, w - t), (1,)).item())
        out[:, :, t0 : t0 + t] = 0.0
    return out


def make_dataloader(dataset: "EMGSpectrogramDataset", cfg: Config = CONFIG, shuffle: bool = False, sampler=None):
    """Build a torch DataLoader for an EMGSpectrogramDataset."""
    from torch.utils.data import DataLoader

    return DataLoader(
        dataset,
        batch_size=cfg.train.batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=cfg.train.num_workers,
        pin_memory=True,
        drop_last=False,
    )
