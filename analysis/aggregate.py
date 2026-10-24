"""Aggregate the per-recording pass into patient-level tables and cohort arrays.

Reads every ``patient_pass`` pickle once and writes:

* ``aggregates/patients.parquet``  one row per recording (sleep, AHI, QC and
  per-patient chin-EMG summaries used for the cross-patient analyses)
* ``aggregates/profiles.npz``      per-recording event-locked RMS profiles
* ``aggregates/psd.npz``           per-recording phase PSDs (dB)
* ``aggregates/ersp_sums.npz``     running sums of event-locked spectrograms by
  cohort x subset x severity (mean and SD across patients, no 8k x 8k array)
* ``aggregates/window_features.parquet``  window-level sEMG features for a
  bounded random sample of pre-event and event-free windows (for MRMR, the
  feature scatter and the simple baseline classifiers)

Inference elsewhere uses one value per patient, never pooled windows, to
avoid the pseudo-replication of window-level ANOVAs.

Usage::

    python -m analysis.aggregate
"""
from __future__ import annotations

import argparse
import glob
import time
from collections import defaultdict
from typing import Dict, List

import numpy as np
import pandas as pd

from analysis.common import (ANALYSIS_OUT, PASS_DIR, REM, SLEEP_CODES, STAGE_LABEL, load_pickle,
                             pre_event_context, window_stage)
from analysis.semg_features import NAMES as FEAT
from pipeline.utils import get_logger

LOG = get_logger("analysis.aggregate")
AGG = ANALYSIS_OUT / "aggregates"
PROFILE_SUBSETS = ("all", "v3like", "isolated", "short_gap", "OA", "H", "CA", "NREM", "REM", "clean10")
PSD_KEYS = ("before", "during", "after", "baseline", "wake", "base_N2", "base_N3", "base_REM")
MAX_WIN_PER_PATIENT = 30   # per class, for the window-level feature sample


def _stage_matched_diff(pre_db, pre_stage, base_db, base_stage, min_n=3):
    """Median(pre) - median(baseline) within each sleep stage, averaged with pre-window weights."""
    num, den = 0.0, 0
    for s in SLEEP_CODES:
        a = pre_db[pre_stage == s]
        b = base_db[base_stage == s]
        if a.size >= min_n and b.size >= min_n:
            num += a.size * (np.median(a) - np.median(b))
            den += a.size
    return num / den if den else np.nan, den


def summarize(rec: Dict, rng) -> Dict:
    s, q, ev = rec["sleep"], rec["qc"], rec["events"]
    row = {"record": rec["record"], "subject": rec["subject"], "cohort": rec["cohort"],
           "split_own": rec["split_own"], "split_comb": rec["split_comb"], "is_test": rec["is_test"],
           "fs_native": rec["fs_native"], "elapsed_s": rec.get("elapsed_s", np.nan)}
    row.update(s)
    row.update({f"qc_{k}": v for k, v in q.items()})
    hyp = rec["hyp"]
    onset, kind, gap = ev["onset"], ev["kind"], ev["gap_prev"]
    in_sleep = ev["in_sleep"]
    v3 = in_sleep & np.isin(kind, ["OA", "MA", "H"]) & (gap >= 25)
    iso = in_sleep & (gap >= 120)
    pre_stage = np.array([window_stage(hyp, t - 10.0, t)[0] for t in onset], dtype=int)
    rms_ref = q["rms_ref"]
    neg = rec["neg10"]
    base_m = (neg["set"] == "stage") & np.isin(neg["stage"], SLEEP_CODES)
    base_db = 20 * np.log10(np.maximum(neg["feat"][base_m, 1], 1e-9) / rms_ref)
    base_stage = neg["stage"][base_m].astype(int)
    for name, m in (("v3", v3), ("iso", iso), ("all", in_sleep)):
        pre = ev["pre10"][m]
        row[f"n_{name}"] = int(m.sum())
        row[f"pre10_{name}"] = float(np.nanmedian(pre)) if np.isfinite(pre).any() else np.nan
        row[f"during_{name}"] = float(np.nanmedian(ev["during"][m])) if np.isfinite(ev["during"][m]).any() else np.nan
        row[f"post10_{name}"] = float(np.nanmedian(ev["post10"][m])) if np.isfinite(ev["post10"][m]).any() else np.nan
        ok = m & np.isfinite(ev["pre10"])
        d, k = _stage_matched_diff(ev["pre10"][ok], pre_stage[ok], base_db, base_stage)
        row[f"pre10_sm_{name}"], row[f"pre10_sm_n_{name}"] = d, k
        for w in (5, 15, 20, 60):
            row[f"pre{w}_{name}"] = float(np.nanmedian(ev[f"pre{w}"][m])) if np.isfinite(ev[f"pre{w}"][m]).any() else np.nan
    # stage-specific effect sizes for the random-effects meta-analysis across
    # patients: mean pre-event (v3-like) minus mean event-free-sleep level, dB
    pre_ok = v3 & np.isfinite(ev["pre10"])
    for lab, c in (("N2", 2), ("N3", 3), ("REM", REM)):
        a = ev["pre10"][pre_ok & (pre_stage == c)]
        b = base_db[base_stage == c]
        row[f"eff_n_pre_{lab}"], row[f"eff_n_base_{lab}"] = int(a.size), int(b.size)
        if a.size >= 3 and b.size >= 3:
            row[f"eff_d_{lab}"] = float(a.mean() - b.mean())
            row[f"eff_se_{lab}"] = float(np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size))
    row["base10_db_median"] = float(np.median(base_db)) if base_db.size else np.nan
    row["n_base10"] = int(base_m.sum())
    for lab, c in (("N2", 2), ("N3", 3), ("REM", REM)):
        mm = base_stage == c
        row[f"base10_db_{lab}"] = float(np.median(base_db[mm])) if mm.sum() >= 3 else np.nan
    # within-patient Mann-Whitney: v3-like pre-event windows vs event-free sleep windows
    from scipy.stats import mannwhitneyu
    pre = ev["pre10"][v3 & np.isfinite(ev["pre10"])]
    if pre.size >= 5 and base_db.size >= 5:
        u, p = mannwhitneyu(pre, base_db, alternative="two-sided")
        row["mw_auc_pre_vs_base"] = float(u / (pre.size * base_db.size))
        row["mw_p_pre_vs_base"] = float(p)
    # event-type / stage mix
    n_sl = max(int(in_sleep.sum()), 1)
    row["frac_OA"] = float(np.sum(in_sleep & (kind == "OA")) / n_sl)
    row["frac_CA"] = float(np.sum(in_sleep & (kind == "CA")) / n_sl)
    row["frac_REM_events"] = float(np.sum(in_sleep & (ev["stage"] == REM)) / n_sl)
    for lab, c in (("N1", 1), ("N2", 2), ("N3", 3), ("REM", REM), ("W", 0)):
        row[f"events_in_{lab}"] = int(np.sum(ev["stage"] == c))
    row["median_gap_prev"] = float(np.nanmedian(np.where(np.isfinite(gap), gap, np.nan)))
    row["frac_gap_lt25"] = float(np.mean(gap[in_sleep] < 25)) if in_sleep.any() else np.nan
    row["self_drop10"] = int(ev["self_drop10"].sum())
    row["v2_pos10"] = int(len(rec["posmap"][10.0]))
    for w, k in rec["posmap"].items():
        row[f"v2_pos_{int(w)}"] = int(len(k))
    for k, v in (rec.get("v3_counts") or {}).items():
        if isinstance(k, float):
            row[f"v3_pairs_{int(k)}"] = int(v[0])
    # feature means (pre-event v3-like vs stage-matched event-free sleep)
    fp = rec["feat_pre10"][v3]
    fb = neg["feat"][base_m]
    if fp.size and np.isfinite(fp).any():
        mfp = np.nanmean(fp, 0)
        for j, f in enumerate(FEAT):
            row[f"fpre_{f}"] = float(mfp[j])
    if fb.size:
        mfb = np.mean(fb, 0)
        for j, f in enumerate(FEAT):
            row[f"fbase_{f}"] = float(mfb[j])
    return row


def window_sample(rec: Dict, rng) -> pd.DataFrame:
    ev = rec["events"]
    v3 = ev["in_sleep"] & np.isin(ev["kind"], ["OA", "MA", "H"]) & (ev["gap_prev"] >= 25) & np.isfinite(ev["pre10"])
    idx = np.flatnonzero(v3)
    if idx.size > MAX_WIN_PER_PATIENT:
        idx = np.sort(rng.choice(idx, MAX_WIN_PER_PATIENT, replace=False))
    hyp = rec["hyp"]
    pos = pd.DataFrame(rec["feat_pre10"][idx], columns=FEAT)
    pos["label"] = 1
    pos["stage"] = [window_stage(hyp, t - 10, t)[0] for t in ev["onset"][idx]]
    pos["kind"] = ev["kind"][idx]
    neg = rec["neg10"]
    nidx = np.flatnonzero(neg["set"] == "stage")
    if nidx.size > MAX_WIN_PER_PATIENT * 2:
        nidx = np.sort(rng.choice(nidx, MAX_WIN_PER_PATIENT * 2, replace=False))
    ng = pd.DataFrame(neg["feat"][nidx], columns=FEAT)
    ng["label"] = 0
    ng["stage"] = neg["stage"][nidx].astype(int)
    ng["kind"] = "normal"
    out = pd.concat([pos, ng], ignore_index=True)
    out["rms_db"] = 20 * np.log10(np.maximum(out["RMS"].values, 1e-9) / rec["qc"]["rms_ref"])
    out["record"] = rec["record"]
    out["cohort"] = rec["cohort"]
    out["split_own"] = rec["split_own"]
    out["split_comb"] = rec["split_comb"]
    out["severity"] = rec["sleep"]["severity"]
    return out


def positive_meta(rec: Dict) -> pd.DataFrame:
    """One row per cached v2 positive window (store index order) for every window length."""
    ev, hyp = rec["events"], rec["hyp"]
    ctx_all = {}   # event index -> pre-event context (arousal / wake / consolidated / other)
    parts = []
    for w, ks in rec["posmap"].items():
        if not len(ks):
            continue
        for k in ks:
            if k not in ctx_all:
                ctx_all[k] = pre_event_context(float(ev["onset"][k]), rec["arousals"], hyp)
        on = ev["onset"][ks]
        parts.append(pd.DataFrame({
            "record": rec["record"], "window": float(w), "store_index": np.arange(len(ks), dtype=np.int32),
            "event_idx": ks, "kind": ev["kind"][ks], "gap_prev": ev["gap_prev"][ks],
            "clean_before": ev["gap_prev"][ks] - float(w),
            "stage_win": np.array([window_stage(hyp, t - w, t)[0] for t in on], dtype=np.int8),
            "stage_on": ev["stage"][ks], "dur": ev["dur"][ks], "desat": ev["desat"][ks],
            "onset_h": on / 3600.0, "context": [ctx_all[k] for k in ks],
        }))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    AGG.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(str(PASS_DIR / "*" / "*.pkl.gz")))
    if args.limit:
        files = files[: args.limit]
    LOG.info("%d pass files", len(files))
    rng = np.random.default_rng(42)
    rows, wins, posm = [], [], []
    prof = defaultdict(list)
    psd = defaultdict(list)
    ersp_sum, ersp_sq, ersp_n = {}, {}, defaultdict(int)
    raster_keep = {}
    ersp_axes = None
    t0 = time.time()
    for i, f in enumerate(files, 1):
        try:
            rec = load_pickle(f)
        except Exception as exc:
            LOG.warning("skip %s: %s", f, exc)
            continue
        rows.append(summarize(rec, rng))
        wins.append(window_sample(rec, rng))
        if rec["is_test"]:
            posm.append(positive_meta(rec))
        r = rec["record"]
        for sub in PROFILE_SUBSETS:
            pr = rec["profiles"].get(sub)
            if pr is not None:
                prof[f"{sub}|mean"].append(pr["mean"])
                prof[f"{sub}|end"].append(pr["end_mean"])
                prof[f"{sub}|rec"].append(r)
        for k in PSD_KEYS:
            if k in rec["psd"]:
                psd[f"{k}|db"].append(rec["psd"][k])
                psd[f"{k}|rec"].append(r)
        psd["freqs"] = rec["psd"]["freqs"]
        sev = rec["sleep"]["severity"]
        for sub in ("all", "isolated", "v3like"):
            e = rec["ersp"].get(sub)
            if e is None:
                continue
            ersp_axes = (rec["ersp"]["freqs"], rec["ersp"]["times"])
            for key in (f"{rec['cohort']}|{sub}|all", f"{rec['cohort']}|{sub}|{sev}", f"both|{sub}|all"):
                if key not in ersp_sum:
                    ersp_sum[key] = np.zeros_like(e, dtype=np.float64)
                    ersp_sq[key] = np.zeros_like(e, dtype=np.float64)
                ersp_sum[key] += e
                ersp_sq[key] += e.astype(np.float64) ** 2
                ersp_n[key] += 1
        if i % 500 == 0:
            LOG.info("  %d/%d (%.0fs)", i, len(files), time.time() - t0)
    pt = pd.DataFrame(rows)
    cov_file = AGG / "covariates.parquet"
    if cov_file.exists():   # NSRR covariates (analysis.covariates): demographics, official AHI severity, scoring flags
        from analysis.covariates import apply_covariates
        pt = apply_covariates(pt, pd.read_parquet(cov_file))
    pt.to_parquet(AGG / "patients.parquet", index=False)
    pd.concat(wins, ignore_index=True).to_parquet(AGG / "window_features.parquet", index=False)
    if posm:
        pd.concat(posm, ignore_index=True).to_parquet(AGG / "posmeta.parquet", index=False)
    np.savez_compressed(AGG / "profiles.npz", **{k: np.asarray(v) for k, v in prof.items()})
    np.savez_compressed(AGG / "psd.npz", **{k: np.asarray(v) for k, v in psd.items()})
    if ersp_axes is not None:
        np.savez_compressed(
            AGG / "ersp_sums.npz", freqs=ersp_axes[0], times=ersp_axes[1],
            keys=np.array(list(ersp_sum)), sums=np.stack(list(ersp_sum.values())),
            sqs=np.stack(list(ersp_sq.values())), ns=np.array([ersp_n[k] for k in ersp_sum]),
        )
    LOG.info("wrote %d patients to %s (%.0fs)", len(pt), AGG, time.time() - t0)


if __name__ == "__main__":
    main()
