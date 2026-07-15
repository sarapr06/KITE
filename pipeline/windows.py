"""Pre-apnea / pre-hypopnea window extraction (shared across all models)."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from pipeline.config import CONFIG, Config
from pipeline.io.annotations import ScoredEvent, event_label


def overlaps_any(
    start: float, end: float, events: Sequence[ScoredEvent], guard: float = 0.0
) -> bool:
    for ev in events:
        if end + guard > ev.start and start - guard < ev.end:
            return True
    return False


def extract_positive_indices(
    n_samples: int,
    fs: float,
    resp_events: Sequence[ScoredEvent],
    cfg: Config = CONFIG,
) -> List[Tuple[int, int, str]]:
    """Return (start_idx, end_idx, event_type) for valid pre-event windows."""
    win_len = int(round(cfg.window.window_sec * fs))
    gap = int(round(cfg.window.pre_event_gap_sec * fs))
    out: List[Tuple[int, int, str]] = []
    for ev in resp_events:
        end_idx = int(round(ev.start * fs)) - gap
        start_idx = end_idx - win_len
        if start_idx < 0 or end_idx > n_samples:
            continue
        w_start = start_idx / fs
        w_end = end_idx / fs
        if overlaps_any(w_start, w_end, resp_events):
            continue
        out.append((start_idx, end_idx, event_label(ev.concept, cfg)))
    return out


def extract_negative_indices(
    n_samples: int,
    fs: float,
    resp_events: Sequence[ScoredEvent],
    cfg: Config = CONFIG,
    rng: Optional[np.random.Generator] = None,
) -> List[Tuple[int, int]]:
    if rng is None:
        rng = np.random.default_rng(cfg.split.seed)
    win_len = int(round(cfg.window.window_sec * fs))
    guard = cfg.window.negative_guard_sec
    if n_samples <= win_len:
        return []
    max_neg = cfg.window.max_negatives_per_patient
    out: List[Tuple[int, int]] = []
    attempts = 0
    max_attempts = (max_neg or 50) * 20
    while (max_neg is None or len(out) < max_neg) and attempts < max_attempts:
        attempts += 1
        start_idx = int(rng.integers(0, n_samples - win_len))
        end_idx = start_idx + win_len
        w_start = start_idx / fs
        w_end = end_idx / fs
        if overlaps_any(w_start, w_end, resp_events, guard=guard):
            continue
        out.append((start_idx, end_idx))
    return out


def extract_positive_windows(
    signal: np.ndarray,
    fs: float,
    resp_events: Sequence[ScoredEvent],
    cfg: Config = CONFIG,
) -> List[Tuple[np.ndarray, str]]:
    out = []
    for start, end, ev_type in extract_positive_indices(len(signal), fs, resp_events, cfg):
        window = signal[start:end]
        if len(window) == end - start:
            out.append((window.copy(), ev_type))
    return out


def extract_negative_windows(
    signal: np.ndarray,
    fs: float,
    resp_events: Sequence[ScoredEvent],
    cfg: Config = CONFIG,
    rng: Optional[np.random.Generator] = None,
) -> List[np.ndarray]:
    out = []
    for start, end in extract_negative_indices(len(signal), fs, resp_events, cfg, rng):
        out.append(signal[start:end].copy())
    return out


def slice_multichannel(
    channels: Dict[str, Tuple[np.ndarray, float]],
    start_idx: int,
    end_idx: int,
    ref_key: str = "emg",
) -> Dict[str, np.ndarray]:
    """Slice all channels using indices computed on the reference channel's fs.

    Assumes all channels share the same target_fs (enforced in config).
    """
    ref_sig, ref_fs = channels[ref_key]
    out: Dict[str, np.ndarray] = {}
    for key, (sig, fs) in channels.items():
        if abs(fs - ref_fs) > 1e-6:
            # Map time range if rates differ.
            t0 = start_idx / ref_fs
            t1 = end_idx / ref_fs
            s0 = int(round(t0 * fs))
            s1 = int(round(t1 * fs))
            out[key] = sig[s0:s1].copy()
        else:
            out[key] = sig[start_idx:end_idx].copy()
    return out
