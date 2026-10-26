"""Where the EEG and oxygen pre-event signal comes from, and whether unscored arousals explain what is left (E26).

E21/E22 found that small models on EEG and SpO2 separate isolated quiet-sleep events from quiet sleep
5 s before onset, while chin EMG barely does. E24 matched windows on *scored* arousals only. This module
describes every strictest-test window (SHHS1 and SHHS2 test recordings, windows ending at onset and
positives moved 5 s earlier) with interpretable measurements from the raw EDF and the scoring:

  EEG (the channel the models used, EEG(sec)): relative power delta 0.5-4, theta 4-8, alpha 8-12,
      sigma 12-15, beta 15-30 Hz in the window (Welch, 2-s segments);
      eeg_hf_shift = log10 of mean 8-30 Hz power in the window over the median 3-s mean power in the
      50 s before; eeg_arousal_index = log10 of the largest 3-s mean 8-30 Hz power in the window over the
      same baseline: a sub-threshold arousal proxy (scored arousals need an abrupt >= 3 s shift)
  SpO2: window mean minus the recording's median sleep SpO2 (spo2_rel), slope over the window and over
      the 30 s ending at the window end (% per 10 s)
  chin EMG: window power relative to the recording's median sleep window (dB, 10-45 Hz)
      and the SD and range of SpO2 over the 60 s ending at the window end (spo2_sd60, spo2_range60)
  scoring: seconds since the last scored desaturation, the last scored respiratory or unsure event (both
      before the window start, so defined for negatives too) and the last scored arousal (each capped at
      3600), hours since sleep onset, seconds in the current stage bout

and asks three things, all on the strictest test (consolidated positives with no event in the previous
120 s or none that night against consolidated negatives, within-stage AUC, subject bootstrap B = 1000):

  feature_auc.csv      how well each measurement alone separates positives from negatives
  conditioned_auc.csv  how much of each model's AUC is left when the comparison is also held within
                       quintiles of one measurement (strata = stage x quintile), or within quintiles of an
                       out-of-fold logistic score of all measurements together ("all measurements");
                       paired difference with a shared bootstrap, Holm over the file
  interpretable_auc.csv  out-of-fold (5-fold by person) logistic regression on all measurements + stage

Models: the seed-averaged small models of analysis.modality_cohort (EEG, SpO2, chin, full set; trained
at onset) and the original chin EfficientNet (matched to these windows by recording, label and start
time within 0.05 s).

    python -m analysis.signal_source --workers 6
"""
from __future__ import annotations

import argparse
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, welch

from analysis import stats as st
from analysis.common import (EPOCH_SEC, SLEEP_CODES, parse_annotations_full, sleep_wake_only_records)
from analysis.modality_ablation import _read_selected
from analysis.modality_cohort import cache_dir, files_by_split, test_meta
from analysis.modality_reeval import isolated
from analysis.v3_horizon import _change, h0_predictions, pred_dir
from analysis.v3_scores import B, clusters
from pipeline.config import PROJECT_ROOT, config_for_run, window_tag

OUT = PROJECT_ROOT / "pipeline_outputs" / "signal_source"
W = 10.0
H = 5.0
COHORTS = ("shhs1", "shhs2")
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 12), "sigma": (12, 15), "beta": (15, 30)}
FEATURES = ["eeg_delta", "eeg_theta", "eeg_alpha", "eeg_sigma", "eeg_beta", "eeg_hf_shift", "eeg_arousal_index",
            "spo2_rel", "spo2_slope", "spo2_slope30", "spo2_sd60", "spo2_range60", "emg_db", "t_since_desat",
            "t_since_event", "t_since_arousal", "hours_since_onset", "stage_bout_sec"]
CONDITION_ON = ["eeg_arousal_index", "eeg_hf_shift", "eeg_delta", "eeg_beta", "spo2_rel", "spo2_slope30", "spo2_sd60",
                "t_since_desat", "t_since_event", "t_since_arousal", "hours_since_onset", "all measurements"]
MODELS = {"eeg": "EEG (small model)", "spo2": "SpO2 (small model)", "all": "Full set (small model)",
          "emg": "Chin EMG (small model)", "efficientnet": "Chin EMG EfficientNet"}
CAP = 3600.0


# --- windows ---------------------------------------------------------------

def strict_windows(cohort: str) -> pd.DataFrame:
    """Strictest-test windows of the cohort's test recordings, at onset (h 0) and with positives 5 s earlier (h 5)."""
    meta, meta_h = test_meta(files_by_split(cohort)["test"])
    sw = sleep_wake_only_records()
    sleep = lambda d: d[d.stage.isin(SLEEP_CODES) & ~d.record.isin(sw)]
    neg = sleep(meta[(meta.label == 0) & (meta.context == "consolidated")])
    pos0 = meta[meta.label == 1]
    pos0 = sleep(pos0[(pos0.context == "consolidated") & isolated(pos0)])
    pos5 = sleep(meta_h[(meta_h.context == "consolidated") & isolated(meta_h)]).rename(columns={"row0": "row"})
    parts = [neg.assign(horizon_sec=0.0), pos0.assign(horizon_sec=0.0), neg.assign(horizon_sec=H),
             pos5.assign(horizon_sec=H)]
    cols = ["record", "row", "label", "stage", "t_start", "prev_gap", "context", "horizon_sec"]
    return pd.concat([p[cols] for p in parts], ignore_index=True).assign(cohort=cohort)


# --- features --------------------------------------------------------------

def _band_rel(x: np.ndarray, fs: float) -> dict:
    f, p = welch(x, fs=fs, nperseg=int(2 * fs))
    tot = p[(f >= 0.5) & (f < 30)].sum()
    return {f"eeg_{k}": float(p[(f >= lo) & (f < hi)].sum() / tot) if tot > 0 else np.nan for k, (lo, hi) in BANDS.items()}


def record_features(record: str, cohort: str, starts: np.ndarray) -> pd.DataFrame | str:
    """Measurements for windows [t, t + 10) of one recording (one EDF read)."""
    try:
        cfg = config_for_run(W, cohort, design="v3")
        edf, xml = cfg.paths.edf_dir / f"{record}.edf", cfg.paths.annot_dir / f"{record}-nsrr.xml"
        raw = _read_selected(edf, ["eeg", "spo2", "chin_emg"])
        ann = parse_annotations_full(xml)
        hyp = ann.hypnogram
        sleep_ep = np.flatnonzero(np.isin(hyp, list(SLEEP_CODES)))
        onset = sleep_ep[0] * EPOCH_SEC if sleep_ep.size else 0.0
        des_end = ann.desats[:, 0] + ann.desats[:, 1] if len(ann.desats) else np.zeros(0)
        ev = [(e.start, e.start + e.duration) for e in ann.resp] + [(a_, a_ + d_) for a_, d_ in ann.unsure]
        ev_s, ev_e = (np.array([x[0] for x in ev]), np.array([x[1] for x in ev])) if ev else (np.zeros(0),) * 2
        ar_e = ann.arousals[:, 0] + ann.arousals[:, 1] if len(ann.arousals) else np.zeros(0)
        eeg, fe = raw["eeg"]
        sos_hf = butter(4, [8 / (fe / 2), 30 / (fe / 2)], btype="band", output="sos")
        spo2, fsp = raw.get("spo2", (None, None))
        emg, fm = raw["chin_emg"]
        sos_m = butter(4, [10 / (fm / 2), min(45, 0.45 * fm) / (fm / 2)], btype="band", output="sos")
        emg_f = sosfiltfilt(sos_m, emg)
        n_ep = int(len(emg_f) / fm // W)
        ep_pow = (emg_f[: int(n_ep * W * fm)].reshape(n_ep, -1) ** 2).mean(1)
        ep_stage = np.array([hyp[min(int(i * W // EPOCH_SEC), len(hyp) - 1)] for i in range(n_ep)])
        emg_base = np.median(ep_pow[np.isin(ep_stage, list(SLEEP_CODES))]) if n_ep else np.nan
        if spo2 is not None:
            sp_valid = np.where((spo2 >= 50) & (spo2 <= 100), spo2, np.nan)
            idx = (np.arange(len(sp_valid)) / fsp // EPOCH_SEC).astype(int).clip(0, len(hyp) - 1)
            sp_base = np.nanmedian(sp_valid[np.isin(hyp[idx], list(SLEEP_CODES))])
        rows = []
        for t in starts:
            r = {"t_start": float(t)}
            a, b = int(round(t * fe)), int(round((t + W) * fe))
            r.update(_band_rel(eeg[a:b], fe))
            s0 = max(0, int(round((t - 50) * fe)))
            seg = sosfiltfilt(sos_hf, eeg[s0:b]) ** 2
            base, win = seg[: a - s0], seg[a - s0:]
            k = int(3 * fe)
            run = np.convolve(win, np.ones(k) / k, mode="valid")
            base_run = np.convolve(base, np.ones(k) / k, mode="valid") if base.size > k else np.zeros(0)
            med = np.median(base_run) if base_run.size else np.nan  # baseline on the same 3-s scale
            r["eeg_hf_shift"] = float(np.log10(win.mean() / med)) if med and med > 0 else np.nan
            r["eeg_arousal_index"] = float(np.log10(run.max() / med)) if med and med > 0 and run.size else np.nan
            if spo2 is not None:
                w_ = sp_valid[int(round(t * fsp)):int(round((t + W) * fsp))]
                w30 = sp_valid[int(round((t - 20) * fsp)):int(round((t + W) * fsp))]
                r["spo2_rel"] = float(np.nanmean(w_) - sp_base) if np.isfinite(w_).sum() else np.nan
                for name, v in (("spo2_slope", w_), ("spo2_slope30", w30)):
                    ok = np.isfinite(v)
                    r[name] = float(np.polyfit(np.arange(len(v))[ok] / fsp, v[ok], 1)[0] * 10) if ok.sum() >= 3 else np.nan
                w60 = sp_valid[max(0, int(round((t + W - 60) * fsp))):int(round((t + W) * fsp))]
                ok = np.isfinite(w60)
                r["spo2_sd60"] = float(np.std(w60[ok])) if ok.sum() >= 3 else np.nan
                r["spo2_range60"] = float(np.ptp(w60[ok])) if ok.sum() >= 3 else np.nan
            m = emg_f[int(round(t * fm)):int(round((t + W) * fm))]
            r["emg_db"] = float(10 * np.log10((m ** 2).mean() / emg_base)) if emg_base > 0 else np.nan
            t_end = t + W
            prior = des_end[des_end <= t_end]
            r["t_since_desat"] = float(min(CAP, t_end - prior.max())) if prior.size else CAP
            before = ev_e[ev_s < t]
            r["t_since_event"] = float(min(CAP, max(0.0, t - before.max()))) if before.size else CAP
            ar_prior = ar_e[ar_e <= t_end]
            r["t_since_arousal"] = float(min(CAP, t_end - ar_prior.max())) if ar_prior.size else CAP
            r["hours_since_onset"] = float((t - onset) / 3600)
            e = int(t_end // EPOCH_SEC) if int(t_end // EPOCH_SEC) < len(hyp) else len(hyp) - 1
            j = e
            while j > 0 and hyp[j - 1] == hyp[e]:
                j -= 1
            r["stage_bout_sec"] = float(t_end - j * EPOCH_SEC)
            rows.append(r)
        return pd.DataFrame(rows).assign(record=record)
    except Exception as exc:  # reported per record
        return f"{record}: {exc}\n{traceback.format_exc()}"


def features(workers: int) -> pd.DataFrame:
    dst = OUT / "features.parquet"
    if dst.exists():
        return pd.read_parquet(dst)
    win = pd.concat([strict_windows(c) for c in COHORTS], ignore_index=True)
    jobs = win.groupby(["cohort", "record"]).t_start.apply(lambda s: np.unique(s.values))
    parts, bad = [], []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(record_features, rec, c, starts): rec for (c, rec), starts in jobs.items()}
        for k, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            (bad if isinstance(res, str) else parts).append(res)
            if k % 100 == 0 or k == len(futs):
                print(f"features {k}/{len(futs)} ({len(bad)} failed, {time.time() - t0:.0f}s)", flush=True)
    if bad:
        print("\n".join(b.splitlines()[0] for b in bad[:10]), flush=True)
    feat = pd.concat(parts, ignore_index=True)
    out = win.merge(feat, on=["record", "t_start"], how="inner", validate="many_to_one")
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(dst, index=False)
    print(f"{len(out)} windows from {out.record.nunique()} recordings ({len(bad)} recordings failed)", flush=True)
    return out


# --- scores ----------------------------------------------------------------

def attach_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Seed-averaged small-model scores (by onset row) and the original EfficientNet (by start time)."""
    out = []
    for cohort, d in df.groupby("cohort"):
        sc = pd.read_parquet(cache_dir(cohort).parent / "scores.parquet")
        sc = sc[(sc.train_h == 0) & sc.config.isin([m for m in MODELS if m != "efficientnet"])]
        sc = sc.groupby(["config", "horizon_sec", "record", "row", "label"], as_index=False).prob.mean()
        # 5-s scores exist for the moved positives only; the negatives are the onset ones
        sc = pd.concat([sc, sc[(sc.horizon_sec == 0) & (sc.label == 0)].assign(horizon_sec=H)], ignore_index=True)
        wide = sc.pivot_table(index=["horizon_sec", "record", "row", "label"], columns="config", values="prob").reset_index()
        d = d.merge(wide, on=["horizon_sec", "record", "row", "label"], how="left", validate="one_to_one")
        nets = []
        for h, src in ((0.0, h0_predictions(cohort, "efficientnet")),
                       (H, pd.read_parquet(pred_dir(H) / f"{cohort}_{window_tag(W)}_efficientnet.parquet"))):
            src = src[["record", "label", "t_start", "prob"]].rename(columns={"prob": "efficientnet"})
            part = d[d.horizon_sec == h].sort_values("t_start")
            m = pd.merge_asof(part, src.sort_values("t_start"), on="t_start", by=["record", "label"], tolerance=0.05,
                              direction="nearest")
            nets.append(m)
        out.append(pd.concat(nets, ignore_index=True))
    return pd.concat(out, ignore_index=True)


# --- analyses --------------------------------------------------------------

def _frame(d: pd.DataFrame, score: str, strata) -> pd.DataFrame:
    return pd.DataFrame({"record": d.record.values, "label": d.label.values, "prob": d[score].values, "stage": strata})


def _quintile_within_stage(d: pd.DataFrame, col: str) -> np.ndarray:
    q = d.groupby("stage")[col].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
    return (d.stage.astype(str) + "|" + q.astype(int).astype(str)).values


def oof_logistic(d: pd.DataFrame) -> np.ndarray:
    """Out-of-fold P(positive) from all measurements + stage, 5 folds by person."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = pd.get_dummies(d[FEATURES].fillna(d[FEATURES].median()).assign(stage=d.stage.astype(str)), columns=["stage"])
    X = X.astype(float).values
    y, g = d.label.values, clusters(d.record.values)
    p = np.zeros(len(d))
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        p[te] = clf.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


def analyse(df: pd.DataFrame) -> None:
    fa, cond, interp = [], [], []
    for (cohort, h), d in df.groupby(["cohort", "horizon_sec"]):
        d = d.reset_index(drop=True)
        d["all measurements"] = oof_logistic(d)
        uniq = np.unique(clusters(d.record.values))
        Wb = st.replicate_weights(len(uniq), B, st.SEED)
        y, g = d.label.values, clusters(d.record.values)
        base = {"cohort": cohort, "horizon_sec": h, "n_pos": int(y.sum()), "n_neg": int((1 - y).sum())}
        for f in FEATURES:
            v = d[f].fillna(d[f].median()).values
            a = st.stratified_auc(y, v, d.stage.values, g, B=B)
            fa.append({**base, "feature": f, "auc": a["est"], "lo": a["lo"], "hi": a["hi"],
                       "median_pos": float(d.loc[y == 1, f].median()), "median_neg": float(d.loc[y == 0, f].median())})
        a = st.stratified_auc(y, d["all measurements"].values, d.stage.values, g, B=B)
        interp.append({**base, "model": "all measurements (logistic, out-of-fold)", "auc": a["est"], "lo": a["lo"],
                       "hi": a["hi"]})
        for m, lab in MODELS.items():
            ok = d[m].notna()
            dm = d[ok].reset_index(drop=True)
            a = st.stratified_auc(dm.label.values, dm[m].values, dm.stage.values, clusters(dm.record.values), B=B)
            interp.append({**base, "model": lab, "auc": a["est"], "lo": a["lo"], "hi": a["hi"], "matched": float(ok.mean())})
            ref = _frame(dm, m, dm.stage.values)
            for f in CONDITION_ON:
                dm_f = dm.assign(**{f: dm[f].fillna(dm[f].median())})
                c = _change(ref, _frame(dm_f, m, _quintile_within_stage(dm_f, f)), True, Wb, uniq)
                cond.append({**base, "model": lab, "condition_on": f, "auc_stage": c["auc_h0"],
                             "auc_stage_and_feature": c["auc_h"], "change": c["change"], "lo": c["lo"], "hi": c["hi"],
                             "p": c["p"], "share_left": (c["auc_h"] - 0.5) / (c["auc_h0"] - 0.5)})
        print(f"{cohort} h={h:g}: done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fa).to_csv(OUT / "feature_auc.csv", index=False)
    c = pd.DataFrame(cond)
    c.assign(p_holm=st.holm(c.p.values)).to_csv(OUT / "conditioned_auc.csv", index=False)
    pd.DataFrame(interp).to_csv(OUT / "interpretable_auc.csv", index=False)
    print(f"wrote {OUT}/feature_auc.csv, conditioned_auc.csv, interpretable_auc.csv", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Source of the EEG/SpO2 signal and unscored arousals (E26).")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="records per cohort (dry run, no files written)")
    args = ap.parse_args()
    if args.limit:
        for cohort in COHORTS:
            win = strict_windows(cohort)
            recs = sorted(win.record.unique())[: args.limit]
            for rec in recs:
                res = record_features(rec, cohort, np.unique(win[win.record == rec].t_start.values))
                print(res if isinstance(res, str) else res.describe().T[["mean", "min", "max"]].round(3).to_string())
                break
        return
    df = attach_scores(features(args.workers))
    print(df[list(MODELS)].notna().mean().round(4).to_dict(), flush=True)
    analyse(df)


if __name__ == "__main__":
    main()
