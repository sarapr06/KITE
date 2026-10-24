"""50-patient pilot: putative motor-unit features for pre-apnea.

Rehman et al. decompose high-density EMG. SHHS has one bipolar chin channel, so
the sources here are putative. The steps follow their pipeline as far as a
single channel allows:

* 60 Hz notch, 4th-order Butterworth 20-50 Hz, resample to 200 Hz, z-score
  each window.
* Convolutive extension R = 16, whitening, FastICA. A single channel cannot
  support their M = 300; the extended observation has only R rows, so at most
  R sources are estimated.
* A source is kept when the silhouette of its spike snippets versus noise
  snippets is at least 0.6.
* The 33 sEMG features in ``analysis.semg_features`` are computed on each
  accepted source and aggregated (mean, median, max) per window, plus the
  source count.

Windows are the v3 sampler (sleep only, stage-matched, >=15 s event-free,
obstructive apnea / mixed apnea / hypopnea). 10 s and 30 s. The 50 patients
keep their existing SHHS2 train/val/test labels.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, filtfilt, iirnotch
from sklearn.decomposition import FastICA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, silhouette_score

from analysis.common import (
    ANALYSIS_OUT,
    parse_annotations_full,
    pre_event_context,
)
from analysis.semg_features import NAMES, semg_features
from pipeline.config import config_for_run
from pipeline.io.annotations import parse_annotations, parse_hypnogram
from pipeline.io.edf import resample_to
from pipeline.windows_v3 import extract_windows_v3, stable_seed

OUT = ANALYSIS_OUT / "tables" / "results"
FS_OUT = 200.0
EXT_R = 16
N_SOURCES = 8
SIL_MIN = 0.6
SPIKE_MS = 40
N_PATIENTS = 50
WINDOWS = (10.0, 30.0)


def select_patients(n: int, seed: int = 42) -> pd.DataFrame:
    cfg = config_for_run(10.0, "shhs2", design="v3")
    split = json.loads(cfg.paths.split_path.read_text())
    rng = np.random.default_rng(seed)
    # Keep the 70/15/15 mix so the held-out slice is the real v3 test split.
    quota = {"train": int(round(n * 0.70)), "val": int(round(n * 0.15))}
    quota["test"] = n - quota["train"] - quota["val"]
    rows = []
    for name, k in quota.items():
        ids = np.array(sorted(split[name]))
        have = [i for i in ids if (cfg.paths.edf_dir / f"{i}.edf").exists() and (cfg.paths.annot_dir / f"{i}-nsrr.xml").exists()]
        take = rng.choice(have, size=min(k, len(have)), replace=False)
        for pid in sorted(take):
            rows.append({"record": pid, "split": name})
    return pd.DataFrame(rows)


def paper_filter(raw: np.ndarray, fs_in: float) -> np.ndarray:
    """60 Hz notch, 20-50 Hz band-pass, resample to 200 Hz."""
    x = raw.astype(np.float64)
    if fs_in > 70:
        b, a = iirnotch(60.0, 30.0, fs=fs_in)
        x = filtfilt(b, a, x)
    high = min(50.0, 0.45 * fs_in)
    low = min(20.0, high * 0.5)
    b, a = butter(4, [low, high], btype="band", fs=fs_in)
    x = filtfilt(b, a, x)
    return resample_to(x, fs_in, FS_OUT)


def _extend(x: np.ndarray, R: int) -> np.ndarray:
    T = x.size
    Y = np.zeros((R, T), dtype=np.float64)
    for r in range(R):
        Y[r, r:] = x[: T - r]
    return Y[:, R:]


def _silhouette(source: np.ndarray, peaks: np.ndarray, fs: float) -> float:
    half = max(2, int(round(0.01 * fs)))
    snippets = []
    for p in peaks:
        if p - half < 0 or p + half >= source.size:
            continue
        snippets.append(source[p - half : p + half])
    if len(snippets) < 8:
        return 0.0
    spikes = np.stack(snippets)
    # Noise snippets away from peaks.
    ban = np.zeros(source.size, dtype=bool)
    for p in peaks:
        ban[max(0, p - half) : p + half] = True
    free = np.flatnonzero(~ban)
    if free.size < spikes.shape[0] + 2 * half:
        return 0.0
    rng = np.random.default_rng(0)
    starts = rng.choice(free[: free.size - 2 * half], size=spikes.shape[0], replace=False)
    noise = np.stack([source[s : s + spikes.shape[1]] for s in starts])
    X = np.vstack([spikes, noise])
    labels = np.array([1] * len(spikes) + [0] * len(noise))
    try:
        return float(silhouette_score(X, labels, metric="euclidean"))
    except Exception:
        return 0.0


def decompose_window(x: np.ndarray) -> dict:
    """Return accepted sources (n_mu, T) and per-source silhouette."""
    x = np.asarray(x, dtype=np.float64)
    sd = x.std()
    if not np.isfinite(sd) or sd < 1e-8:
        return {"sources": np.zeros((0, x.size)), "silhouettes": np.zeros(0), "best_sil": 0.0}
    x = (x - x.mean()) / sd
    Y = _extend(x, EXT_R)
    n_comp = min(N_SOURCES, Y.shape[0])
    ica = FastICA(n_components=n_comp, whiten="unit-variance", max_iter=200, random_state=0, tol=1e-2)
    try:
        S = ica.fit_transform(Y.T).T
    except Exception:
        return {"sources": np.zeros((0, x.size)), "silhouettes": np.zeros(0), "best_sil": 0.0}
    # Align source length with the original window by padding the extension delay.
    pad = EXT_R
    kept, sils = [], []
    best = 0.0
    distance = int(round(0.02 * FS_OUT))
    for s in S:
        full = np.pad(s, (pad, 0))[: x.size]
        energy = full ** 2
        height = np.percentile(energy, 99)
        peaks, _ = find_peaks(energy, height=height, distance=max(distance, 1))
        sil = _silhouette(full, peaks, FS_OUT)
        best = max(best, sil)
        if sil >= SIL_MIN and peaks.size >= 8:
            kept.append(full)
            sils.append(sil)
    if not kept:
        return {"sources": np.zeros((0, x.size)), "silhouettes": np.zeros(0), "best_sil": best}
    return {"sources": np.stack(kept), "silhouettes": np.asarray(sils), "best_sil": best}


def aggregate(sources: np.ndarray) -> dict:
    n_mu = int(sources.shape[0])
    out = {"n_mu": n_mu}
    empty = {f"{stat}_{name}": np.nan for stat in ("mean", "median", "max") for name in NAMES}
    out.update(empty)
    if n_mu == 0:
        return out
    ref = np.maximum(sources.std(axis=1), 1e-6)
    feats = semg_features(sources, FS_OUT, rms_ref=float(np.median(ref)))
    for j, name in enumerate(NAMES):
        col = feats[:, j]
        out[f"mean_{name}"] = float(np.mean(col))
        out[f"median_{name}"] = float(np.median(col))
        out[f"max_{name}"] = float(np.max(col))
    return out


def window_rows(record: str, split: str, sig200: np.ndarray, sig128: np.ndarray, fs128: float, events, hyp, arousals) -> list[dict]:
    rows = []
    for wsec in WINDOWS:
        cfg = config_for_run(wsec, "shhs2", design="v3")
        wins = extract_windows_v3(len(sig128), fs128, events, hyp, cfg, np.random.default_rng(stable_seed(record, wsec, "v3")))
        for win in wins:
            t0, t1 = win.t_start, win.t_start + wsec
            i0, i1 = int(round(t0 * FS_OUT)), int(round(t1 * FS_OUT))
            if i0 < 0 or i1 > sig200.size or i1 - i0 < int(0.5 * FS_OUT):
                continue
            dec = decompose_window(sig200[i0:i1])
            feats = aggregate(dec["sources"])
            onset = t1 if win.label == 1 else t0
            ctx = pre_event_context(onset, arousals, hyp) if win.label == 1 else "negative"
            gap = win.prev_gap if np.isfinite(win.prev_gap) else np.nan
            strict = int(win.label == 1 and ctx == "consolidated" and np.isfinite(gap) and gap >= 120)
            rows.append(
                {
                    "record": record,
                    "split": split,
                    "window_sec": wsec,
                    "label": win.label,
                    "stage": int(win.stage),
                    "context": ctx,
                    "prev_gap": gap,
                    "strict_positive": strict,
                    "best_sil": dec["best_sil"],
                    **feats,
                }
            )
    return rows


def _auc(y, score) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, score))


def _boot_auc(df: pd.DataFrame, score: np.ndarray, n_boot: int = 1000, seed: int = 42):
    y = df["label"].to_numpy()
    point = _auc(y, score)
    rng = np.random.default_rng(seed)
    patients = df["record"].unique()
    groups = {p: np.flatnonzero(df["record"].to_numpy() == p) for p in patients}
    stats = []
    for _ in range(n_boot):
        draw = rng.choice(patients, size=patients.size, replace=True)
        idx = np.concatenate([groups[p] for p in draw])
        if len(np.unique(y[idx])) < 2:
            continue
        stats.append(_auc(y[idx], score[idx]))
    if not stats:
        return point, float("nan"), float("nan")
    lo, hi = np.quantile(stats, [0.025, 0.975])
    return point, float(lo), float(hi)


def evaluate(df: pd.DataFrame) -> pd.DataFrame:
    feat_cols = [c for c in df.columns if c.startswith(("mean_", "median_", "max_")) or c == "n_mu"]
    rows = []
    for wsec, part in df.groupby("window_sec"):
        train = part[part["split"] == "train"]
        test = part[part["split"] == "test"]
        if train["label"].nunique() < 2 or test.empty:
            continue
        Xtr = train[feat_cols].fillna(0.0).to_numpy()
        Xte = test[feat_cols].fillna(0.0).to_numpy()
        rf = RandomForestClassifier(
            n_estimators=300, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1
        )
        rf.fit(Xtr, train["label"].to_numpy())
        score = rf.predict_proba(Xte)[:, 1]
        test = test.copy()
        test["score"] = score
        slices = {
            "all test windows": test,
            "consolidated positives vs all negatives": test[(test.label == 0) | (test.context == "consolidated")],
            "strictest: consolidated, gap >= 120 s": test[(test.label == 0) | (test.strict_positive == 1)],
            "arousal-preceded positives vs negatives": test[(test.label == 0) | (test.context == "arousal")],
        }
        for name, sl in slices.items():
            if sl["label"].nunique() < 2 or len(sl) < 10:
                auc, lo, hi = float("nan"), float("nan"), float("nan")
            else:
                auc, lo, hi = _boot_auc(sl, sl["score"].to_numpy())
            rows.append(
                {
                    "window_sec": wsec,
                    "slice": name,
                    "roc_auc": auc,
                    "lo": lo,
                    "hi": hi,
                    "n_windows": int(len(sl)),
                    "n_pos": int((sl.label == 1).sum()),
                    "n_patients": int(sl.record.nunique()),
                    "yield_any_mu": float((sl.n_mu > 0).mean()) if "n_mu" in sl else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def yield_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    by_win = (
        df.groupby("window_sec")
        .apply(
            lambda g: pd.Series(
                {
                    "windows": len(g),
                    "pct_with_mu": 100.0 * (g.n_mu > 0).mean(),
                    "mean_n_mu": g.n_mu.mean(),
                    "median_best_sil": g.best_sil.median(),
                    "p90_best_sil": g.best_sil.quantile(0.9),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )
    stage_name = {0: "W", 1: "N1", 2: "N2", 3: "N3", 5: "REM"}
    g = df.copy()
    g["stage_name"] = g["stage"].map(stage_name)
    by_stage = (
        g.groupby(["window_sec", "stage_name"])
        .apply(
            lambda x: pd.Series(
                {
                    "windows": len(x),
                    "pct_with_mu": 100.0 * (x.n_mu > 0).mean(),
                    "mean_n_mu": x.n_mu.mean(),
                    "mean_best_sil": x.best_sil.mean(),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )
    return by_win, by_stage


def main() -> None:
    import warnings

    from sklearn.exceptions import ConvergenceWarning

    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-patients", type=int, default=N_PATIENTS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    patients = select_patients(args.n_patients)
    patients.to_csv(OUT / "mu_pilot_patients.csv", index=False)
    print(f"patients {len(patients)} " + str(patients.split.value_counts().to_dict()), flush=True)

    cache = OUT / "mu_pilot_windows.parquet"
    done = set()
    frames = []
    if args.resume and cache.exists():
        prev = pd.read_parquet(cache)
        frames.append(prev)
        done = set(prev.record.unique())
        print(f"resume, {len(done)} patients already done", flush=True)

    cfg = config_for_run(10.0, "shhs2", design="v3")
    for i, row in patients.iterrows():
        record, split = row.record, row.split
        if record in done:
            continue
        edf = cfg.paths.edf_dir / f"{record}.edf"
        xml = cfg.paths.annot_dir / f"{record}-nsrr.xml"
        try:
            from analysis.common import load_emg

            raw, fs_native, _, sig128, fs128 = load_emg(edf, "shhs2")
            sig200 = paper_filter(raw, float(fs_native))
            ann = parse_annotations_full(xml)
            events = parse_annotations(xml)
            hyp = parse_hypnogram(xml, record_sec=ann.record_sec)
            rows = window_rows(record, split, sig200, sig128, fs128, events, hyp, ann.arousals)
        except Exception as exc:
            print(f"FAIL {record}: {exc}", flush=True)
            continue
        frames.append(pd.DataFrame(rows))
        pd.concat(frames, ignore_index=True).to_parquet(cache, index=False)
        print(f"[{patients.index.get_loc(i)+1}/{len(patients)}] {record} windows={len(rows)} any_mu={(pd.DataFrame(rows).n_mu>0).mean():.2f}", flush=True)

    df = pd.concat(frames, ignore_index=True)
    by_win, by_stage = yield_tables(df)
    metrics = evaluate(df)
    by_win.to_csv(OUT / "mu_pilot_yield.csv", index=False)
    by_stage.to_csv(OUT / "mu_pilot_by_stage.csv", index=False)
    metrics.to_csv(OUT / "mu_pilot_metrics.csv", index=False)
    print(by_win.to_string(index=False), flush=True)
    print(metrics.to_string(index=False), flush=True)
    print(f"wrote {OUT / 'mu_pilot_metrics.csv'}", flush=True)


if __name__ == "__main__":
    main()
