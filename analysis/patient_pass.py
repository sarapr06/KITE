"""Per-recording pass: one EDF read per SHHS1/SHHS2 recording.

From the same filtered chin EMG the models saw (pipeline loader settings) it
computes and stores, per recording:

* sleep / respiratory summary from the NSRR XML (TST, stages, AHI variants)
* EMG quality metrics on the raw channel (clipping, line noise, 1-s RMS)
* whole-night 1-s RMS envelope and 30-s hypnogram (per-patient figures)
* event table: type, stage, gaps, desaturation, arousal, pre/during/post
  chin-EMG level in dB re. the patient's event-free sleep
* event-locked RMS profiles (onset- and offset-locked) for several subsets
* Welch PSDs before / during / after events vs event-free sleep and wake
* event-locked spectrogram (dB re. the baseline spectrum)
* 33 sEMG features (analysis.semg_features) for every event's 10-s pre-event
  window and for stage-labelled event-free windows
* the event index behind every cached v2 positive (so model errors can be
  stratified by stage / gap / event type), checked against the pipeline
* test-set recordings: new reproducible stage-labelled negative windows for
  every window length (STFT + MU-proxy features) for the stage-controlled
  re-evaluation of the existing models
* v3 (corrected-design) training caches via pipeline.preprocess_v3

Usage::

    python -m analysis.patient_pass --workers 2
"""
from __future__ import annotations

import argparse
import math
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Tuple

import numpy as np
from scipy.signal import spectrogram, welch

from analysis.common import (
    EPOCH_SEC,
    PASS_DIR,
    REM,
    SLEEP_CODES,
    STAGE_ORDER,
    UNSCORED,
    WINDOWS,
    W as WAKE,
    edf_and_xml,
    epoch_stage_at,
    eval_store_dir,
    load_emg,
    parse_annotations_full,
    pass_path,
    record_splits,
    save_pickle,
    window_stage,
)
from analysis.semg_features import semg_features
from pipeline.cache_io import is_cached, write_patient_store
from pipeline.config import config_for_run
from pipeline.io import filter_respiratory_events, parse_annotations
from pipeline.io.annotations import parse_hypnogram
from pipeline.representations.features_mu import extract_mu_proxy_features
from pipeline.representations.stft import signal_to_spectrogram
from pipeline.utils import get_logger, subject_key
from pipeline.windows import extract_negative_indices, extract_positive_indices
from pipeline.windows_v3 import stable_seed

LOG = get_logger("analysis.patient_pass")

PRE, POST = 90, 60            # onset-locked 1-s RMS profile: -90..+60 s
END_PRE, END_POST = 30, 60    # offset-locked profile: -30..+60 s
ERSP_HALF = 30                # event-locked spectrogram: -30..+30 s
GUARD = 120.0                 # same event-free guard as the pipeline negatives
EVAL_PER_STAGE = 8            # stage-stratified eval negatives per stage
MAX_RASTER = 400              # events kept in the per-patient raster
V3_SCALOGRAM_WINDOWS = (10.0,)   # DCNN retraining at 10 s; add 20 s later via preprocess_v3
CHECK = False                 # set by --check: assert posmap == pipeline output


# --------------------------------------------------------------------------- utils
def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else float("nan")


def _binned_rms(sig: np.ndarray, i0: int, nbins: int, binlen: int) -> np.ndarray:
    """RMS of consecutive bins starting at sample i0; NaN where out of range."""
    out = np.full(nbins, np.nan)
    lo = max(i0, 0)
    hi = min(i0 + nbins * binlen, len(sig))
    if hi <= lo:
        return out
    b0 = int(math.ceil((lo - i0) / binlen))
    b1 = (hi - i0) // binlen
    if b1 <= b0:
        return out
    seg = sig[i0 + b0 * binlen: i0 + b1 * binlen].astype(np.float64)
    out[b0:b1] = np.sqrt((seg.reshape(b1 - b0, binlen) ** 2).mean(1))
    return out


def _stage_tiles(n, fs, events, hyp, W, rng, per_stage, guard=GUARD):
    """Non-overlapping single-stage windows >= guard s from any respiratory event."""
    rec = n / fs
    phase = float(rng.uniform(0, W))
    starts = np.arange(phase, rec - W, W)
    ev_s = np.array([e.start for e in events])
    ev_e = np.array([e.start + e.duration for e in events])
    by_stage: Dict[int, List[float]] = {s: [] for s in STAGE_ORDER}
    for t0 in starts:
        t1 = t0 + W
        if ev_s.size and np.any((ev_s < t1 + guard) & (ev_e > t0 - guard)):
            continue
        st, purity = window_stage(hyp, t0, t1)
        if purity < 1.0 or st not in by_stage:
            continue
        by_stage[st].append(t0)
    out = []
    for st in STAGE_ORDER:
        cand = by_stage[st]
        if not cand:
            continue
        k = min(per_stage, len(cand))
        for t0 in sorted(rng.choice(cand, size=k, replace=False)):
            out.append((int(round(t0 * fs)), st))
    return out


def _psd_mean(segs: List[np.ndarray], fs: float):
    """Mean Welch PSD (Hamming, 2-s segments, 50% overlap) over segments."""
    acc, k = None, 0
    for x in segs:
        if x.size < 256:
            continue
        f, p = welch(x.astype(np.float64), fs=fs, window="hamming", nperseg=256, noverlap=128)
        acc = p if acc is None else acc + p
        k += 1
    if k == 0:
        return None, 0
    return acc / k, k


# --------------------------------------------------------------------------- main
def process_record(record: str, build_v3: bool = True, resume: bool = True) -> str:
    t_start = time.time()
    out_path = pass_path(record)
    if resume and out_path.exists():
        return f"{record}: cached"
    cohort = record.split("-")[0]
    edf, xml = edf_and_xml(record)
    if not edf.exists() or not xml.exists():
        return f"{record}: missing edf/xml"
    split_own, split_comb = record_splits(record)
    is_test = split_own == "test" or split_comb == "test"

    ann = parse_annotations_full(xml)
    cfg10 = config_for_run(10.0, cohort)
    pipe_events = parse_annotations(xml)
    resp_pipe = filter_respiratory_events(pipe_events, cfg10)
    raw, fs_native, prange, sig, fs = load_emg(edf, cohort)
    fs_i = int(round(fs))
    n = len(sig)
    hyp = ann.hypnogram
    n_ep = hyp.size
    resp = ann.resp
    assert len(resp) == len(resp_pipe) and all(
        abs(a.start - b.start) < 1e-9 for a, b in zip(resp, resp_pipe)
    ), "event parse mismatch with pipeline"

    rec: Dict = {
        "record": record, "subject": subject_key(record), "cohort": cohort,
        "split_own": split_own, "split_comb": split_comb, "is_test": is_test,
        "fs_native": fs_native, "phys_range": prange, "n_samples": n, "fs": fs,
        "record_sec": ann.record_sec,
    }

    # ---------------------------------------------------------------- sleep / AHI
    sleep_ep = np.isin(hyp, SLEEP_CODES)
    tst_h = sleep_ep.sum() * EPOCH_SEC / 3600.0
    scored_h = (hyp >= 0).sum() * EPOCH_SEC / 3600.0
    if sleep_ep.any():
        idx = np.flatnonzero(sleep_ep)
        spt_h = (idx[-1] - idx[0] + 1) * EPOCH_SEC / 3600.0
        waso_min = (hyp[idx[0]: idx[-1] + 1] == WAKE).sum() * EPOCH_SEC / 60.0
        sol_min = idx[0] * EPOCH_SEC / 60.0
    else:
        spt_h = waso_min = sol_min = float("nan")
    n_ev = len(resp)
    onset = np.array([e.start for e in resp])
    dur = np.array([e.duration for e in resp])
    endt = onset + dur
    kind = np.array([e.kind for e in resp], dtype=object)
    stage_on = np.array([epoch_stage_at(hyp, t) for t in onset], dtype=np.int8)
    in_sleep = np.isin(stage_on, SLEEP_CODES)
    desat = np.zeros(n_ev)
    if ann.desats.size and n_ev:
        d_s, d_drop = ann.desats[:, 0], ann.desats[:, 3] - ann.desats[:, 2]
        for k in range(n_ev):
            m = (d_s >= onset[k]) & (d_s <= endt[k] + 30.0)
            desat[k] = d_drop[m].max() if m.any() else 0.0
    arousal = np.zeros(n_ev, dtype=bool)
    if ann.arousals.size and n_ev:
        a_s = ann.arousals[:, 0]
        for k in range(n_ev):
            arousal[k] = np.any((a_s >= endt[k] - 5.0) & (a_s <= endt[k] + 15.0))
    prev_end = np.full(n_ev, -np.inf)
    run = -np.inf
    for k in range(n_ev):
        prev_end[k] = run
        run = max(run, endt[k])
    gap_prev = onset - prev_end
    next_on = np.append(onset[1:], np.inf)
    gap_next = next_on - endt
    is_apnea = np.isin(kind, ["OA", "CA", "MA"])
    hyp_ = kind == "H"
    th = max(tst_h, 1e-9)
    n_ar_sleep = sum(epoch_stage_at(hyp, t) in SLEEP_CODES for t in ann.arousals[:, 0]) if ann.arousals.size else 0
    n_des3 = int(((ann.desats[:, 3] - ann.desats[:, 2]) >= 3).sum()) if ann.desats.size else 0
    ahi3 = (np.sum(is_apnea & in_sleep) + np.sum(hyp_ & in_sleep & (desat >= 3))) / th
    sev = "normal" if ahi3 < 5 else "mild" if ahi3 < 15 else "moderate" if ahi3 < 30 else "severe"
    rec["sleep"] = {
        "tst_h": tst_h, "scored_h": scored_h, "spt_h": spt_h,
        "se": tst_h / scored_h if scored_h else float("nan"),
        "waso_min": waso_min, "sol_min": sol_min,
        **{f"pct_{s}": (hyp == c).sum() * EPOCH_SEC / 3600.0 / th * 100 for s, c in
           (("N1", 1), ("N2", 2), ("N3", 3), ("REM", REM))},
        "n_events": n_ev, "n_sleep_events": int(in_sleep.sum()),
        **{f"n_{k}": int(np.sum(kind == k)) for k in ("OA", "CA", "MA", "H")},
        "n_unsure": len(ann.unsure),
        "ahi_all": float(in_sleep.sum() / th),
        "ahi3": float(ahi3),
        "ahi4": float((np.sum(is_apnea & in_sleep) + np.sum(hyp_ & in_sleep & (desat >= 4))) / th),
        "oahi3": float((np.sum(np.isin(kind, ["OA", "MA"]) & in_sleep) + np.sum(hyp_ & in_sleep & (desat >= 3))) / th),
        "cai": float(np.sum((kind == "CA") & in_sleep) / th),
        "ahi_nrem": float(np.sum(in_sleep & (stage_on != REM)) / max((np.isin(hyp, (1, 2, 3)).sum() * EPOCH_SEC / 3600), 1e-9)),
        "ahi_rem": float(np.sum(stage_on == REM) / max(((hyp == REM).sum() * EPOCH_SEC / 3600), 1e-9)),
        "arousal_index": float(n_ar_sleep / th), "odi3": float(n_des3 / th),
        "severity": sev,
        "mean_event_dur": float(dur[in_sleep].mean()) if in_sleep.any() else float("nan"),
    }

    # ---------------------------------------------------------------- QC + baseline
    pmax = max(abs(prange[0]), abs(prange[1]))
    clip_frac = float(np.mean(np.abs(raw) >= 0.999 * pmax))
    n_sec = n // fs_i
    rms1 = np.sqrt((sig[: n_sec * fs_i].astype(np.float64).reshape(n_sec, fs_i) ** 2).mean(1))
    sec_ep = np.minimum(((np.arange(n_sec) + 0.5) // EPOCH_SEC).astype(int), max(n_ep - 1, 0))
    sec_stage = hyp[sec_ep] if n_ep else np.full(n_sec, UNSCORED, dtype=np.int8)

    def near_mask(guard: float) -> np.ndarray:
        m = np.zeros(n_sec, dtype=bool)
        for e in resp_pipe:
            m[max(0, int(math.floor(e.start - guard))): min(n_sec, int(math.ceil(e.start + e.duration + guard)))] = True
        return m

    near = near_mask(GUARD)
    in_ev = near_mask(0.0)
    sleep_s = np.isin(sec_stage, SLEEP_CODES)
    base_level = "guard120"
    base_mask = sleep_s & ~near
    if base_mask.sum() < 120:
        base_mask, base_level = sleep_s & ~near_mask(30.0), "guard30"
    if base_mask.sum() < 120:
        base_mask, base_level = sleep_s & ~in_ev, "sleep_no_event"
    if base_mask.sum() < 60:
        base_mask, base_level = ~in_ev, "any"
    rms_ref = float(np.median(rms1[base_mask])) if base_mask.any() else float(np.median(rms1))
    rms_ref = max(rms_ref, 1e-6)
    line_ratio = float("nan")
    if fs_native >= 125:
        rng_q = np.random.default_rng(1)
        seglen = int(30 * fs_native)
        if raw.size > seglen:
            starts = rng_q.integers(0, raw.size - seglen, size=20)
            f, p = welch(np.stack([raw[s:s + seglen] for s in starts]), fs=fs_native, nperseg=int(2 * fs_native), axis=-1)
            p = p.mean(0)
            line = p[(f >= 59) & (f <= 61)].sum()
            band = p[(f >= 10) & (f <= 57.6)].sum()
            line_ratio = float(line / band) if band > 0 else float("nan")
    rec["qc"] = {
        "clip_frac": clip_frac, "line_ratio": line_ratio, "rms_ref": rms_ref,
        "baseline_level": base_level, "baseline_sec": int(base_mask.sum()),
        "rms_sleep_median": float(np.median(rms1[sleep_s])) if sleep_s.any() else float("nan"),
        "frac_low_rms": float(np.mean(rms1[sleep_s] < 0.2)) if sleep_s.any() else float("nan"),
        **{f"rms_{lab}": float(np.median(rms1[(sec_stage == c) & ~near])) if np.sum((sec_stage == c) & ~near) >= 30 else float("nan")
           for lab, c in (("W", 0), ("N1", 1), ("N2", 2), ("N3", 3), ("REM", REM))},
        **{f"rmsall_{lab}": float(np.median(rms1[sec_stage == c])) if np.sum(sec_stage == c) >= 30 else float("nan")
           for lab, c in (("W", 0), ("N1", 1), ("N2", 2), ("N3", 3), ("REM", REM))},
    }
    rec["hyp"] = hyp
    rec["rms1"] = rms1.astype(np.float16)
    rec["desats"] = ann.desats.astype(np.float32)
    rec["arousals"] = ann.arousals.astype(np.float32)

    def db(r):
        return 20.0 * np.log10(np.maximum(r, 1e-9) / rms_ref)

    # ---------------------------------------------------------------- events
    others_overlap10 = np.zeros(n_ev, dtype=bool)
    for k in range(n_ev):
        t0, t1 = onset[k] - 10.0, onset[k]
        m = (onset < t1) & (endt > t0)
        m[k] = False
        others_overlap10[k] = m.any()
    pre = {w: np.full(n_ev, np.nan) for w in WINDOWS}
    during = np.full(n_ev, np.nan)
    post10 = np.full(n_ev, np.nan)
    prof = np.full((n_ev, PRE + POST), np.nan, dtype=np.float32)
    prof_end = np.full((n_ev, END_PRE + END_POST), np.nan, dtype=np.float32)
    feat_pre10 = np.full((n_ev, 33), np.nan, dtype=np.float32)
    pre10_segments = []
    pre10_idx = []
    for k in range(n_ev):
        i_on = int(round(onset[k] * fs))
        i_en = int(round(endt[k] * fs))
        for w in WINDOWS:
            a = i_on - int(round(w * fs))
            if a >= 0 and i_on <= n:
                pre[w][k] = db(_rms(sig[a:i_on]))
        if i_en > i_on and i_en <= n:
            during[k] = db(_rms(sig[i_on:i_en]))
        if i_en + 10 * fs_i <= n:
            post10[k] = db(_rms(sig[i_en:i_en + 10 * fs_i]))
        prof[k] = db(_binned_rms(sig, i_on - PRE * fs_i, PRE + POST, fs_i))
        prof_end[k] = db(_binned_rms(sig, i_en - END_PRE * fs_i, END_PRE + END_POST, fs_i))
        a = i_on - 10 * fs_i
        if a >= 0 and i_on <= n:
            pre10_segments.append(sig[a:i_on])
            pre10_idx.append(k)
    if pre10_segments:
        feat_pre10[pre10_idx] = semg_features(np.stack(pre10_segments), fs, rms_ref)

    # cached v2 positives -> event index. Vectorised replica of
    # pipeline.windows.extract_positive_indices (same float arithmetic, same
    # round-half-even); --check compares it with the pipeline function.
    ev_s = np.array([e.start for e in resp_pipe], dtype=np.float64)
    ev_e = np.array([e.start + e.duration for e in resp_pipe], dtype=np.float64)
    end_idx_all = np.array([int(round(t * fs)) for t in ev_s], dtype=np.int64)
    posmap = {}
    self_drop = np.zeros(n_ev, dtype=bool)
    for w in WINDOWS:
        win_len = int(round(w * fs))
        start_idx_all = end_idx_all - win_len
        valid = (start_idx_all >= 0) & (end_idx_all <= n)
        ov = ((end_idx_all / fs)[:, None] > ev_s[None, :]) & ((start_idx_all / fs)[:, None] < ev_e[None, :])
        posmap[w] = np.flatnonzero(valid & ~ov.any(1)).astype(np.int32)
        if w == 10.0 and n_ev:
            diag = ov[np.arange(n_ev), np.arange(n_ev)].copy()
            np.fill_diagonal(ov, False)
            self_drop = valid & diag & ~ov.any(1)
        if CHECK:
            pipe_pos = extract_positive_indices(n, fs, resp_pipe, config_for_run(w, cohort))
            assert [p[1] for p in pipe_pos] == [int(end_idx_all[k]) for k in posmap[w]], f"posmap mismatch {w}"
    rec["posmap"] = posmap

    rec["events"] = {
        "onset": onset, "dur": dur, "kind": kind.astype(str), "stage": stage_on,
        "in_sleep": in_sleep, "gap_prev": gap_prev, "gap_next": gap_next,
        "desat": desat, "arousal": arousal, "others_overlap10": others_overlap10,
        "self_drop10": self_drop, "excluded_other10": ~np.isin(np.arange(n_ev), posmap[10.0]) & ~self_drop,
        **{f"pre{int(w)}": pre[w] for w in WINDOWS},
        "during": during, "post10": post10,
    }
    rec["feat_pre10"] = feat_pre10

    # ---------------------------------------------------------------- profiles
    sl = in_sleep
    subsets = {
        "all": sl,
        "clean10": sl & ~others_overlap10,
        "isolated": sl & (gap_prev >= 120),
        "v3like": sl & np.isin(kind, ["OA", "MA", "H"]) & (gap_prev >= 25),
        "OA": sl & (kind == "OA"), "H": sl & (kind == "H"), "CA": sl & (kind == "CA"),
        "NREM": sl & (stage_on != REM), "REM": sl & (stage_on == REM),
        "short_gap": sl & (gap_prev < 25),
    }
    rec["profiles"] = {}
    for name, m in subsets.items():
        if m.sum() == 0:
            continue
        with np.errstate(all="ignore"):
            rec["profiles"][name] = {
                "mean": np.nanmean(prof[m], 0).astype(np.float32),
                "sd": np.nanstd(prof[m], 0).astype(np.float32),
                "n": np.sum(np.isfinite(prof[m]), 0).astype(np.int32),
                "end_mean": np.nanmean(prof_end[m], 0).astype(np.float32),
                "end_n": np.sum(np.isfinite(prof_end[m]), 0).astype(np.int32),
            }
    rng = np.random.default_rng(stable_seed(record, 0.0, "raster"))
    keep = np.flatnonzero(sl)
    if keep.size > MAX_RASTER:
        keep = np.sort(rng.choice(keep, MAX_RASTER, replace=False))
    rec["raster_idx"] = keep.astype(np.int32)
    rec["raster"] = prof[keep].astype(np.float16)

    # ---------------------------------------------------------------- PSD + ERSP
    base_tiles = _stage_tiles(n, fs, resp_pipe, hyp, 10.0, np.random.default_rng(stable_seed(record, 10.0, "base")), 12)
    base_by = {}
    for s0, st in base_tiles:
        base_by.setdefault(st, []).append(sig[s0:s0 + 10 * fs_i])
    base_sleep = [x for st, xs in base_by.items() if st in SLEEP_CODES for x in xs]
    clean_k = np.flatnonzero(subsets["clean10"])
    segs = {
        "before": [sig[int(round(onset[k] * fs)) - 10 * fs_i: int(round(onset[k] * fs))] for k in clean_k
                   if int(round(onset[k] * fs)) - 10 * fs_i >= 0],
        "during": [sig[int(round(onset[k] * fs)): int(round(min(endt[k], onset[k] + 60) * fs))] for k in clean_k
                   if dur[k] >= 10 and int(round(endt[k] * fs)) <= n],
        "after": [sig[int(round(endt[k] * fs)): int(round(endt[k] * fs)) + 10 * fs_i] for k in clean_k
                  if int(round(endt[k] * fs)) + 10 * fs_i <= n],
        "baseline": base_sleep,
        "wake": base_by.get(WAKE, []),
        "base_N2": base_by.get(2, []), "base_N3": base_by.get(3, []), "base_REM": base_by.get(REM, []),
    }
    psd = {}
    freqs = None
    for name, xs in segs.items():
        p, k = _psd_mean(xs, fs)
        if p is not None:
            psd[name] = (10 * np.log10(np.maximum(p, 1e-30))).astype(np.float32)
            psd[name + "_n"] = k
    freqs = np.fft.rfftfreq(256, 1 / fs)
    psd["freqs"] = freqs.astype(np.float32)
    rec["psd"] = psd

    ersp = {}
    if base_sleep:
        _, _, bs = spectrogram(np.stack(base_sleep).astype(np.float64), fs=fs, window="hann",
                               nperseg=128, noverlap=64, axis=-1)
        base_db = 10 * np.log10(np.maximum(bs, 1e-30)).mean(axis=(0, 2))
        half = int((ERSP_HALF + 0.5) * fs)
        for name in ("all", "isolated", "v3like"):
            ks = [k for k in np.flatnonzero(subsets[name])
                  if int(round(onset[k] * fs)) - half >= 0 and int(round(onset[k] * fs)) + half <= n]
            if not ks:
                continue
            acc = None
            for c in range(0, len(ks), 200):
                chunk = np.stack([sig[int(round(onset[k] * fs)) - half: int(round(onset[k] * fs)) + half]
                                  for k in ks[c:c + 200]]).astype(np.float64)
                f_s, t_s, S = spectrogram(chunk, fs=fs, window="hann", nperseg=128, noverlap=64, axis=-1)
                v = (10 * np.log10(np.maximum(S, 1e-30))).sum(0)
                acc = v if acc is None else acc + v
            ersp[name] = (acc / len(ks) - base_db[:, None]).astype(np.float32)
            ersp[name + "_n"] = len(ks)
        if any(k in ersp for k in ("all", "isolated", "v3like")):
            ersp["freqs"] = f_s.astype(np.float32)
            ersp["times"] = (t_s - (ERSP_HALF + 0.5)).astype(np.float32)
        ersp["base_db"] = base_db.astype(np.float32)
    rec["ersp"] = ersp

    # ---------------------------------------------------------------- negatives (10 s)
    rng_p = np.random.default_rng(stable_seed(record, 10.0, "v2proto"))
    proto = extract_negative_indices(n, fs, resp_pipe, cfg10, rng=rng_p)
    neg_rows, neg_x = [], []
    for s0, s1 in proto:
        st, pur = window_stage(hyp, s0 / fs, s1 / fs)
        neg_rows.append(("protocol", s0 / fs, st, pur))
        neg_x.append(sig[s0:s1])
    for s0, st in base_tiles:
        neg_rows.append(("stage", s0 / fs, st, 1.0))
        neg_x.append(sig[s0:s0 + 10 * fs_i])
    rec["neg10"] = {
        "set": np.array([r[0] for r in neg_rows]), "t": np.array([r[1] for r in neg_rows]),
        "stage": np.array([r[2] for r in neg_rows], dtype=np.int8), "purity": np.array([r[3] for r in neg_rows]),
        "feat": semg_features(np.stack(neg_x), fs, rms_ref) if neg_x else np.zeros((0, 33), np.float32),
    }

    # ---------------------------------------------------------------- eval stores (test)
    if is_test:
        for w in WINDOWS:
            cfg_w = config_for_run(w, cohort)
            win_len = int(round(w * fs))
            dirs = {f: eval_store_dir(cohort, w, f) for f in ("stft", "features_mu")}
            if resume and all(is_cached(d, record) for d in dirs.values()):
                continue
            rng_w = np.random.default_rng(stable_seed(record, w, "v2proto"))
            pr = extract_negative_indices(n, fs, resp_pipe, cfg_w, rng=rng_w)
            tiles = _stage_tiles(n, fs, resp_pipe, hyp, w, np.random.default_rng(stable_seed(record, w, "evalstage")),
                                 EVAL_PER_STAGE)
            items = [("protocol", s0, *window_stage(hyp, s0 / fs, s1 / fs)) for s0, s1 in pr]
            items += [("stage", s0, st, 1.0) for s0, st in tiles]
            if not items:
                continue
            extra = {"neg_set": [i[0] for i in items], "t_start": [round(i[1] / fs, 4) for i in items],
                     "stage": [int(i[2]) for i in items], "purity": [round(float(i[3]), 3) for i in items]}
            labels = [0] * len(items)
            types = ["normal"] * len(items)
            xs = [sig[i[1]: i[1] + win_len] for i in items]
            write_patient_store(dirs["stft"], record, [signal_to_spectrogram(x, fs, cfg_w) for x in xs],
                                labels, types, window_sec=w, extra=extra)
            write_patient_store(dirs["features_mu"], record, [extract_mu_proxy_features(x, fs) for x in xs],
                                labels, types, window_sec=w, extra=extra)

    # ---------------------------------------------------------------- v3 caches
    v3_msg = ""
    if build_v3:
        try:
            from pipeline.preprocess_v3 import build_patient_stores

            hyp_pipe = parse_hypnogram(xml)
            s1 = build_patient_stores(record, sig, fs, pipe_events, hyp_pipe, cohort, WINDOWS,
                                      ("stft", "features_mu"), resume=resume)
            s2 = build_patient_stores(record, sig, fs, pipe_events, hyp_pipe, cohort, V3_SCALOGRAM_WINDOWS,
                                      ("scalogram",), resume=resume)
            rec["v3_counts"] = {**{w: v for w, v in s1.items()}, **{f"scal_{w}": v for w, v in s2.items()}}
        except Exception as exc:  # keep the physiology even if v3 fails
            v3_msg = f" | v3 ERROR {exc}"
            rec["v3_error"] = traceback.format_exc()

    rec["elapsed_s"] = time.time() - t_start
    save_pickle(rec, out_path)
    return f"{record}: {n_ev} events, AHI3 {rec['sleep']['ahi3']:.1f}, base {base_level}, {rec['elapsed_s']:.1f}s{v3_msg}"


def record_order() -> List[str]:
    """Test-set recordings first (needed by the re-evaluation), then val, then train."""
    recs = []
    for cohort in ("shhs1", "shhs2"):
        cfg = config_for_run(10.0, cohort)
        for p in sorted(cfg.paths.edf_dir.glob(f"{cohort}-*.edf")):
            if not p.name.startswith("._"):
                recs.append(p.stem)
    rank = {"test": 0, "val": 1, "train": 2, None: 3}

    def key(r):
        own, comb = record_splits(r)
        return (min(rank[own], rank[comb]), r)

    return sorted(recs, key=key)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--records", nargs="*", default=None)
    ap.add_argument("--no-v3", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--check", action="store_true", help="verify posmap against the pipeline (slow)")
    args = ap.parse_args()
    global CHECK
    CHECK = args.check
    recs = args.records or record_order()
    if args.limit:
        recs = recs[: args.limit]
    LOG.info("%d recordings, workers=%d", len(recs), args.workers)
    t0 = time.time()
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(process_record, r, not args.no_v3, not args.no_resume): r for r in recs}
            for i, fut in enumerate(as_completed(futs), 1):
                try:
                    msg = fut.result()
                except Exception as exc:  # worker crash
                    msg = f"{futs[fut]}: CRASH {exc}"
                LOG.info("[%d/%d %.0fs] %s", i, len(recs), time.time() - t0, msg.splitlines()[0])
    else:
        for i, r in enumerate(recs, 1):
            try:
                msg = process_record(r, not args.no_v3, not args.no_resume)
            except Exception as exc:
                msg = f"{r}: ERROR {exc}\n{traceback.format_exc()}"
            LOG.info("[%d/%d %.0fs] %s", i, len(recs), time.time() - t0, msg.splitlines()[0])
            if "ERROR" in msg:
                LOG.error(msg)


if __name__ == "__main__":
    main()
