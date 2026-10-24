"""Shared helpers for the paper analyses.

Everything signal-related re-uses the pipeline's own loader, filters and window
extraction, so the windows analysed here are bit-identical to the ones the
models were trained and tested on (verified for positives in both caches).
"""
from __future__ import annotations

import gzip
import json
import math
import pickle
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from pipeline.config import PROJECT_ROOT, config_for_run, window_tag
from pipeline.utils import subject_key

ANALYSIS_OUT = PROJECT_ROOT / "pipeline_outputs" / "paper_analysis"
PASS_DIR = ANALYSIS_OUT / "patient_pass"
PRED_DIR = ANALYSIS_OUT / "predictions"
EVAL_CACHE = PROJECT_ROOT / "cache" / "v2" / "eval_stage"

WINDOWS: Tuple[float, ...] = (5.0, 10.0, 15.0, 20.0, 60.0)
COHORTS: Tuple[str, ...] = ("shhs1", "shhs2")
DATASETS: Tuple[str, ...] = ("shhs1", "shhs2", "combined")
EPOCH_SEC = 30.0

# AASM-style codes. SHHS used R&K scoring, so Stage 4 is merged into N3.
W, N1, N2, N3, REM, UNSCORED = 0, 1, 2, 3, 5, -1
SLEEP_CODES = (N1, N2, N3, REM)
STAGE_LABEL = {W: "W", N1: "N1", N2: "N2", N3: "N3", REM: "REM", UNSCORED: "U"}
STAGE_ORDER = (W, N1, N2, N3, REM)

# Event kinds. The pipeline's positives/guard use every concept containing
# "apnea" or "hypopnea" (obstructive, central, mixed apnea and hypopnea).
EVENT_KINDS = {"obstructive apnea": "OA", "central apnea": "CA", "mixed apnea": "MA", "hypopnea": "H"}


@dataclass
class Event:
    start: float
    duration: float
    kind: str
    concept: str

    @property
    def end(self) -> float:
        return self.start + self.duration


@dataclass
class Annotations:
    record_sec: float
    hypnogram: np.ndarray            # int8, one code per 30-s epoch
    resp: List[Event]                # pipeline respiratory events, sorted
    unsure: List[Tuple[float, float]]
    desats: np.ndarray               # (n, 4): start, duration, nadir, baseline
    arousals: np.ndarray             # (n, 2): start, duration


def stage_code(concept: str) -> Optional[int]:
    """Map an NSRR stage concept ("Stage 2 sleep|2") to an AASM code."""
    try:
        raw = int(concept.rsplit("|", 1)[1])
    except (IndexError, ValueError):
        return None
    return {0: W, 1: N1, 2: N2, 3: N3, 4: N3, 5: REM}.get(raw, UNSCORED)


def parse_annotations_full(xml_path: Path) -> Annotations:
    root = ET.parse(xml_path).getroot()
    record_sec = 0.0
    stages: List[Tuple[float, float, int]] = []
    resp: List[Event] = []
    unsure: List[Tuple[float, float]] = []
    desats: List[Tuple[float, float, float, float]] = []
    arousals: List[Tuple[float, float]] = []
    for se in root.iter("ScoredEvent"):
        concept = (se.findtext("EventConcept") or "").strip()
        etype = (se.findtext("EventType") or "").strip()
        try:
            start = float(se.findtext("Start"))
            dur = float(se.findtext("Duration"))
        except (TypeError, ValueError):
            continue
        low = concept.lower()
        if concept == "Recording Start Time":
            record_sec = dur
        elif etype.startswith("Stages"):
            code = stage_code(concept)
            if code is not None:
                stages.append((start, dur, code))
        elif "apnea" in low or "hypopnea" in low:
            name = low.split("|", 1)[0]
            resp.append(Event(start, dur, EVENT_KINDS.get(name, "OTHER"), concept))
        elif low.startswith("unsure"):
            unsure.append((start, dur))
        elif low.startswith("spo2 desaturation"):
            try:
                nadir = float(se.findtext("SpO2Nadir"))
                base = float(se.findtext("SpO2Baseline"))
            except (TypeError, ValueError):
                continue
            desats.append((start, dur, nadir, base))
        elif etype.startswith("Arousals"):
            arousals.append((start, dur))
    if record_sec <= 0 and stages:
        record_sec = max(s + d for s, d, _ in stages)
    n_ep = int(math.ceil(record_sec / EPOCH_SEC)) if record_sec > 0 else 0
    hyp = np.full(n_ep, UNSCORED, dtype=np.int8)
    for s, d, code in stages:
        e0 = int(round(s / EPOCH_SEC))
        e1 = max(e0 + 1, int(round((s + d) / EPOCH_SEC)))
        hyp[e0:min(e1, n_ep)] = code
    resp.sort(key=lambda e: e.start)
    return Annotations(
        record_sec=record_sec,
        hypnogram=hyp,
        resp=resp,
        unsure=unsure,
        desats=np.asarray(desats, dtype=np.float64).reshape(-1, 4),
        arousals=np.asarray(arousals, dtype=np.float64).reshape(-1, 2),
    )


def window_stage(hyp: np.ndarray, t0: float, t1: float) -> Tuple[int, float]:
    """Majority stage of [t0, t1) weighted by overlap, and its purity (0-1)."""
    if t1 <= t0 or hyp.size == 0:
        return UNSCORED, 0.0
    e0 = int(t0 // EPOCH_SEC)
    e1 = int((t1 - 1e-9) // EPOCH_SEC)
    weights: Dict[int, float] = {}
    for e in range(e0, e1 + 1):
        code = int(hyp[e]) if 0 <= e < hyp.size else UNSCORED
        lo = max(t0, e * EPOCH_SEC)
        hi = min(t1, (e + 1) * EPOCH_SEC)
        weights[code] = weights.get(code, 0.0) + max(0.0, hi - lo)
    code = max(weights, key=weights.get)
    return code, weights[code] / (t1 - t0)


def epoch_stage_at(hyp: np.ndarray, t: float) -> int:
    e = int(t // EPOCH_SEC)
    return int(hyp[e]) if 0 <= e < hyp.size else UNSCORED


AROUSAL_LOOKBACK = 20.0   # s: an arousal overlapping this span before onset -> "arousal"
WAKE_LOOKBACK = 30.0      # s: a non-sleep epoch in this span (and no such arousal) -> "wake"
CLEAN_LOOKBACK = 90.0     # s: no arousal and only sleep epochs in this span -> "consolidated"
CONTEXT_LABEL = {"arousal": "Arousal in previous 20 s", "wake": "Wake epoch in previous 30 s (no arousal)",
                 "consolidated": "Consolidated sleep (no arousal or wake in previous 90 s)",
                 "other": "Arousal or wake only 20-90 s before"}


def pre_event_context(onset: float, arousals: np.ndarray, hyp: np.ndarray) -> str:
    """What precedes a time point: 'arousal', 'wake', 'consolidated' or 'other'.

    ``arousals`` is an (n, 2) array of (start, duration) in seconds; an arousal
    counts if it overlaps the look-back span, not only if it starts inside it.
    """
    a_s = arousals[:, 0] if arousals.size else np.zeros(0)
    a_e = a_s + (arousals[:, 1] if arousals.size else 0.0)

    def arousal_within(sec):
        return bool(np.any((a_e > onset - sec) & (a_s < onset)))

    def awake_within(sec):
        ts = list(np.arange(onset - sec, onset, EPOCH_SEC)) + [onset - 1e-3]
        return any(epoch_stage_at(hyp, t) not in SLEEP_CODES for t in ts)

    if arousal_within(AROUSAL_LOOKBACK):
        return "arousal"
    if awake_within(WAKE_LOOKBACK):
        return "wake"
    if not arousal_within(CLEAN_LOOKBACK) and not awake_within(CLEAN_LOOKBACK):
        return "consolidated"
    return "other"


def edf_and_xml(record: str) -> Tuple[Path, Path]:
    cohort = record.split("-")[0]
    cfg = config_for_run(10.0, cohort)
    edf = cfg.paths.edf_dir / f"{record}.edf"
    xml = cfg.paths.annot_dir / f"{record}-nsrr.xml"
    return edf, xml


def load_emg(edf_path: Path, cohort: str):
    """Raw + pipeline-filtered chin EMG.

    Identical to ``pipeline.io.edf.load_channels(edf, ("emg",))``: physical
    signal (bulk EDF read, bit-identical to pyedflib) -> resample_poly to 128 Hz -> 60 Hz notch -> 4th-order
    Butterworth band-pass 10-57.6 Hz (the configured 100 Hz edge is capped at
    0.45*fs by apply_filters). The raw channel is kept for quality checks.
    """
    from pipeline.io.edf import apply_filters, find_channel, read_channel_fast, read_edf_header, resample_to

    cfg = config_for_run(10.0, cohort)
    h = read_edf_header(edf_path)
    ch = find_channel(h["labels"], cfg.signal.emg_channel_candidates)
    if ch is None:
        raise ValueError(f"no EMG channel in {edf_path.name}: {h['labels']}")
    raw, fs_native = read_channel_fast(edf_path, ch, h)
    i = h["labels"].index(ch)
    prange = (h["pmin"][i], h["pmax"][i])
    fs = cfg.signal.emg_target_fs
    sig = resample_to(raw.astype(np.float64), fs_native, fs)
    sig = apply_filters(sig, fs, cfg.signal.emg_bp_low, cfg.signal.emg_bp_high, cfg)
    return raw, fs_native, prange, sig, fs


@lru_cache(maxsize=1)
def split_lookup() -> Dict[str, Dict[str, str]]:
    """record/subject -> split name for the shhs1, shhs2 and combined splits."""
    out: Dict[str, Dict[str, str]] = {}
    for ds in DATASETS:
        path = config_for_run(10.0, ds).paths.split_path
        with open(path) as f:
            split = json.load(f)
        out[ds] = {pid: name for name, ids in split.items() for pid in ids}
    return out


def record_splits(record: str) -> Tuple[Optional[str], Optional[str]]:
    """(split within its own visit's split.json, split in the combined split)."""
    lut = split_lookup()
    cohort = record.split("-")[0]
    return lut[cohort].get(record), lut["combined"].get(subject_key(record))


def save_pickle(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wb", compresslevel=3) as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def load_pickle(path: Path):
    with gzip.open(path, "rb") as f:
        return pickle.load(f)


def pass_path(record: str) -> Path:
    return PASS_DIR / record.split("-")[0] / f"{record}.pkl.gz"


def eval_store_dir(cohort: str, window_sec: float, family: str) -> Path:
    return EVAL_CACHE / cohort / window_tag(window_sec) / family


__all__ = [name for name in dir() if not name.startswith("_")]


def read_edf_channel_fast(edf_path: Path, label: str):
    """Read one EDF channel with a single sequential read (pyedflib reads it
    record by record: ~40,000 small reads over USB). Physical values are
    computed with pyedflib's scaling; verified equal to within 1e-12 uV."""
    with open(edf_path, "rb") as fh:
        hdr = fh.read(256)
        ns = int(hdr[252:256].decode().strip())
        n_rec = int(hdr[236:244].decode().strip())
        sh = fh.read(ns * 256)

        def field(off, width):
            return [sh[off * ns + i * width: off * ns + (i + 1) * width].decode("latin-1").strip() for i in range(ns)]

        labels = field(0, 16)
        pmin = [float(x) for x in [sh[104 * ns + i * 8: 104 * ns + (i + 1) * 8].decode().strip() for i in range(ns)]]
        pmax = [float(x) for x in [sh[112 * ns + i * 8: 112 * ns + (i + 1) * 8].decode().strip() for i in range(ns)]]
        dmin = [float(x) for x in [sh[120 * ns + i * 8: 120 * ns + (i + 1) * 8].decode().strip() for i in range(ns)]]
        dmax = [float(x) for x in [sh[128 * ns + i * 8: 128 * ns + (i + 1) * 8].decode().strip() for i in range(ns)]]
        nsamp = [int(sh[216 * ns + i * 8: 216 * ns + (i + 1) * 8].decode().strip()) for i in range(ns)]
        rec_dur = float(hdr[244:252].decode().strip())
        if label not in labels:
            raise KeyError(label)
        ch = labels.index(label)
        data = np.fromfile(fh, dtype="<i2", count=n_rec * sum(nsamp))
    total = sum(nsamp)
    n_rec = data.size // total
    off = sum(nsamp[:ch])
    dig = data[: n_rec * total].reshape(n_rec, total)[:, off:off + nsamp[ch]].reshape(-1).astype(np.float64)
    gain = (pmax[ch] - pmin[ch]) / (dmax[ch] - dmin[ch])
    offset = pmax[ch] / gain - dmax[ch]
    return gain * (dig + offset), nsamp[ch] / rec_dur, (pmin[ch], pmax[ch])


def best_by_validation(df):
    """Rows sorted best-first by validation ROC-AUC, so picking "the best model" never looks at test labels.

    Falls back to test ROC-AUC only for tables written before ``val_roc_auc`` existed.
    """
    key = "val_roc_auc" if "val_roc_auc" in df and df["val_roc_auc"].notna().all() else "roc_auc"
    return df.sort_values(key, ascending=False)


COVARIATES = ANALYSIS_OUT / "aggregates" / "covariates.parquet"


def sleep_wake_only_records() -> set:
    """Recordings scored sleep/wake only (all sleep "N2", no arousals): excluded from stage and arousal analyses.

    Empty until analysis.covariates has written the NSRR covariates.
    """
    if not COVARIATES.exists():
        return set()
    import pandas as pd   # local: common.py stays importable without pandas at module load
    c = pd.read_parquet(COVARIATES, columns=["record", "sleep_wake_only"])
    return set(c.record[c.sleep_wake_only.astype(bool)])
