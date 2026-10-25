"""Corrected ("v3") pre-apnea window sampling.

Fixes the confounds found in the October 2026 review of the v2 results:

1. Sleep stage. v2 negatives were drawn anywhere >=120 s from an event,
   including wake (~39% of SHHS1 and ~56% of SHHS2 negatives), while
   positives were REM-heavy; chin-EMG tone differs strongly by stage. v3 takes
   windows only from scored sleep and pairs every positive with a negative of
   the same stage from the same patient.
2. Post-event contamination. v2 positives only had to avoid overlapping the
   previous event, so ~25% of 10 s windows began within ~6 s of the previous
   event's end (recovery breathing / arousal). v3 requires
   ``min_prev_gap_sec`` of event-free time before the window starts.
3. Patient confounding. v2 kept every positive but capped negatives at 20 per
   patient, so severe OSA dominated the positive class. v3 keeps at most
   ``max_pairs_per_patient`` stage-matched pairs per patient (1:1).
4. Reproducibility. Seeds come from crc32(patient, window, design) instead of
   Python's per-process salted ``hash()``, so every representation family
   (STFT, scalogram, MU features) is built from the same windows.

Central apneas are not positives (no upper-airway mechanism) but, like
"Unsure" events, they still keep windows away from them.

``horizon_sec`` (default 0) ends each positive window that many seconds
before event onset, i.e. [onset - horizon - W, onset - horizon], so a
hand-scored onset that is a few seconds late cannot put the event inside the
window. The ``min_prev_gap_sec`` rule still applies before the window start,
so a positive needs W + horizon + gap event-free seconds before onset.
Negatives do not depend on it.

``context`` (default None) is an optional function of the window end time
(seconds) returning a label such as the pre-event context of
``analysis.common.pre_event_context`` (arousal / wake / consolidated / other).
When given, each positive is paired with a negative of the same stage *and*
the same label, so a cue that precedes the window (an arousal burst) is
equally common in both classes. Without it the sampler is unchanged.
"""
from __future__ import annotations

import zlib
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from pipeline.config import Config
from pipeline.io.annotations import (
    EPOCH_SEC,
    SLEEP_STAGES,
    STAGE_UNSCORED,
    ScoredEvent,
    event_kind,
    filter_guard_events,
)


def stable_seed(patient_id: str, window_sec: float, design: str, horizon_sec: float = 0.0) -> int:
    """Process-independent seed (Python's str hash is salted per process).

    The horizon only enters the key when it is > 0, so horizon-0 seeds (and
    windows) are unchanged.
    """
    key = f"{patient_id}|{float(window_sec):g}|{design}"
    if horizon_sec > 0:
        key += f"|h{float(horizon_sec):g}"
    return zlib.crc32(key.encode())


@dataclass
class V3Window:
    start_idx: int
    end_idx: int
    label: int          # 1 = pre-event, 0 = event-free sleep
    event_type: str     # OA / MA / H for positives, "normal" for negatives
    stage: int          # majority AASM stage of the window
    t_start: float      # seconds from recording start
    prev_gap: float     # positives: event-free seconds before the window


def _stage_info(hyp: np.ndarray, t0: float, t1: float):
    """(majority stage, every overlapped epoch is sleep)."""
    e0 = int(t0 // EPOCH_SEC)
    e1 = int((t1 - 1e-9) // EPOCH_SEC)
    if e0 < 0 or e1 >= hyp.size:
        return STAGE_UNSCORED, False
    weights: Dict[int, float] = defaultdict(float)
    all_sleep = True
    for e in range(e0, e1 + 1):
        code = int(hyp[e])
        all_sleep &= code in SLEEP_STAGES
        weights[code] += min(t1, (e + 1) * EPOCH_SEC) - max(t0, e * EPOCH_SEC)
    return max(weights, key=weights.get), all_sleep


def _candidates(n_samples, fs, events, hyp, cfg: Config, rng, horizon_sec: float = 0.0):
    win = cfg.window
    W = float(win.window_sec)
    win_len = int(round(W * fs))
    horizon_len = int(round(float(horizon_sec) * fs))
    rec_sec = n_samples / fs
    guard_ev = filter_guard_events(events, cfg, include_unsure=win.guard_includes_unsure)
    g_s = np.array([e.start for e in guard_ev], dtype=np.float64)
    g_e = np.array([e.end for e in guard_ev], dtype=np.float64)

    positives: List[V3Window] = []
    for ev in guard_ev:
        kind = event_kind(ev.concept)
        if kind not in win.positive_kinds:
            continue
        end_idx = int(round(ev.start * fs)) - horizon_len
        start_idx = end_idx - win_len
        t0 = start_idx / fs
        if t0 - win.min_prev_gap_sec < 0 or end_idx > n_samples:
            continue
        # Any event (other than this one) overlapping [t0 - gap, onset)? With a
        # horizon this also covers the gap between the window end and onset.
        before = g_s < ev.start
        if np.any(before & (g_e > t0 - win.min_prev_gap_sec)):
            continue
        stage, all_sleep = _stage_info(hyp, t0, end_idx / fs)
        if win.require_sleep and not all_sleep:
            continue
        prev_end = g_e[before].max() if before.any() else -np.inf
        positives.append(V3Window(start_idx, end_idx, 1, kind, stage, t0, float(t0 - prev_end)))

    negatives: List[V3Window] = []
    phase = float(rng.uniform(0.0, W))
    for t0 in np.arange(phase, rec_sec - W, W):
        t1 = t0 + W
        if np.any((g_s < t1 + win.negative_guard_sec) & (g_e > t0 - win.negative_guard_sec)):
            continue
        stage, all_sleep = _stage_info(hyp, t0, t1)
        if win.require_sleep and not all_sleep:
            continue
        s0 = int(round(t0 * fs))
        if s0 + win_len > n_samples:
            continue
        negatives.append(V3Window(s0, s0 + win_len, 0, "normal", stage, s0 / fs, float("nan")))
    return positives, negatives


def extract_windows_v3(
    n_samples: int,
    fs: float,
    events: Sequence[ScoredEvent],
    hypnogram: np.ndarray,
    cfg: Config,
    rng: np.random.Generator,
    horizon_sec: float = 0.0,
    context: Optional[Callable[[float], str]] = None,
) -> List[V3Window]:
    """Stage-matched (and optionally context-matched), patient-balanced windows: positives first, then negatives."""
    positives, negatives = _candidates(n_samples, fs, events, hypnogram, cfg, rng, horizon_sec)
    cap = cfg.window.max_pairs_per_patient
    if cfg.window.stage_match:
        if context is None:
            key = lambda w: w.stage
        else:
            W = float(cfg.window.window_sec)
            key = lambda w: (w.stage, context(w.t_start + W))
        pos_by, neg_by = defaultdict(list), defaultdict(list)
        for w in positives:
            pos_by[key(w)].append(w)
        for w in negatives:
            neg_by[key(w)].append(w)
        pairs = []
        for stage in sorted(pos_by):  # a stage, or (stage, context)
            P, N = pos_by[stage], neg_by.get(stage, [])
            k = min(len(P), len(N))
            if k == 0:
                continue
            pi = rng.choice(len(P), size=k, replace=False)
            ni = rng.choice(len(N), size=k, replace=False)
            pairs.extend((P[i], N[j]) for i, j in zip(pi, ni))
    else:
        k = min(len(positives), len(negatives))
        pi = rng.choice(len(positives), size=k, replace=False) if k else []
        ni = rng.choice(len(negatives), size=k, replace=False) if k else []
        pairs = [(positives[i], negatives[j]) for i, j in zip(pi, ni)]
    if cap and len(pairs) > cap:
        keep = rng.choice(len(pairs), size=cap, replace=False)
        pairs = [pairs[i] for i in sorted(keep)]
    pos = sorted((p for p, _ in pairs), key=lambda w: w.start_idx)
    neg = sorted((n for _, n in pairs), key=lambda w: w.start_idx)
    return pos + neg


def candidate_counts(n_samples, fs, events, hypnogram, cfg: Config, rng,
                     horizon_sec: float = 0.0) -> Dict[str, Dict[int, int]]:
    """Per-stage candidate pool sizes before matching (for reporting losses)."""
    positives, negatives = _candidates(n_samples, fs, events, hypnogram, cfg, rng, horizon_sec)
    out: Dict[str, Dict[int, int]] = {"pos": defaultdict(int), "neg": defaultdict(int)}
    for w in positives:
        out["pos"][w.stage] += 1
    for w in negatives:
        out["neg"][w.stage] += 1
    return {k: dict(v) for k, v in out.items()}
