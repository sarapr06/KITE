"""Chin-EMG sleep-stage classification from the 1-second RMS envelope.

Uses the envelopes already stored by ``analysis.patient_pass`` (no EDF re-read).
Each 30 s epoch becomes a small set of tone and burst features, relative to that
patient's event-free sleep RMS. A class-weighted logistic regression is fit on
the existing patient-level train split and scored only on the test patients.

This answers whether chin EMG carries stage. It is not a pre-apnea model, and
it cannot help the stage-matched v3 design.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

from analysis.common import (
    ANALYSIS_OUT,
    N1,
    N2,
    N3,
    PASS_DIR,
    REM,
    W,
    load_pickle,
    sleep_wake_only_records,
)
from analysis.plotstyle import INK, save, setup

OUT_TAB = ANALYSIS_OUT / "tables" / "results"
OUT_FIG = ANALYSIS_OUT / "figures" / "results"
FEAT_NAMES = [
    "log_med",
    "log_p10",
    "log_p90",
    "log_iqr",
    "log_std",
    "frac_high",
    "frac_low",
]
FIVE = (W, N1, N2, N3, REM)
FIVE_NAME = {W: "W", N1: "N1", N2: "N2", N3: "N3", REM: "REM"}
THREE_NAME = {0: "W", 1: "NREM", 2: "REM"}


def epoch_features(rms1: np.ndarray, hyp: np.ndarray, rms_ref: float) -> tuple[np.ndarray, np.ndarray]:
    """One row per scored 30 s epoch that has at least 20 one-second samples."""
    rms1 = np.asarray(rms1, dtype=np.float64)
    n_sec = rms1.size
    n_ep = hyp.size
    if n_sec < 20 or n_ep == 0 or not np.isfinite(rms_ref) or rms_ref <= 0:
        return np.zeros((0, len(FEAT_NAMES))), np.zeros(0, dtype=np.int8)
    sec_ep = np.minimum(((np.arange(n_sec) + 0.5) // 30).astype(int), n_ep - 1)
    rows = []
    labels = []
    log_ref = np.log10(rms_ref)
    for e in range(n_ep):
        code = int(hyp[e])
        if code not in FIVE:
            continue
        x = rms1[sec_ep == e]
        x = x[np.isfinite(x) & (x > 0)]
        if x.size < 20:
            continue
        lx = np.log10(x) - log_ref
        rows.append(
            [
                float(np.median(lx)),
                float(np.percentile(lx, 10)),
                float(np.percentile(lx, 90)),
                float(np.percentile(lx, 75) - np.percentile(lx, 25)),
                float(np.std(lx)),
                float(np.mean(x > 2.0 * rms_ref)),
                float(np.mean(x < 0.5 * rms_ref)),
            ]
        )
        labels.append(code)
    if not rows:
        return np.zeros((0, len(FEAT_NAMES))), np.zeros(0, dtype=np.int8)
    return np.asarray(rows, dtype=np.float32), np.asarray(labels, dtype=np.int8)


def to_three(y: np.ndarray) -> np.ndarray:
    out = np.full(y.shape, -1, dtype=np.int8)
    out[y == W] = 0
    out[np.isin(y, (N1, N2, N3))] = 1
    out[y == REM] = 2
    return out


def _fit_predict(x_tr, y_tr, x_te):
    scaler = StandardScaler()
    z_tr = scaler.fit_transform(x_tr)
    z_te = scaler.transform(x_te)
    clf = LogisticRegression(max_iter=400, class_weight="balanced", solver="lbfgs")
    clf.fit(z_tr, y_tr)
    return clf.predict(z_te)


def _metrics(y_true, y_pred, labels, names) -> dict:
    f1s = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    row = {
        "kappa": float(cohen_kappa_score(y_true, y_pred, labels=labels)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "n_test_epochs": int(y_true.size),
    }
    for lab, f1 in zip(names, f1s):
        row[f"f1_{lab}"] = float(f1)
    return row


def _patient_bootstrap(patient_ids, y_true, y_pred, labels, n_boot=1000, seed=42):
    """Patient-level bootstrap of Cohen's kappa. Epochs stay inside their patient."""
    rng = np.random.default_rng(seed)
    patients = np.unique(patient_ids)
    # index lists per patient
    groups = {p: np.flatnonzero(patient_ids == p) for p in patients}
    stats = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.choice(patients, size=patients.size, replace=True)
        idx = np.concatenate([groups[p] for p in draw])
        stats[b] = cohen_kappa_score(y_true[idx], y_pred[idx], labels=labels)
    lo, hi = np.quantile(stats, [0.025, 0.975])
    return float(lo), float(hi)


def _confusion_figure(cm, names, title, path: Path) -> None:
    setup()
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    im = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Scored stage")
    ax.set_title(title, color=INK)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{share[i, j]:.2f}", ha="center", va="center", fontsize=8, color=INK)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    save(fig, path.with_suffix(""))


def collect(cohorts: tuple[str, ...]) -> pd.DataFrame:
    skip = sleep_wake_only_records()
    frames = []
    for cohort in cohorts:
        files = sorted(p for p in (PASS_DIR / cohort).glob("*.pkl.gz") if not p.name.startswith("._"))
        print(f"{cohort}: {len(files)} caches, skipping {sum(1 for p in files if p.stem.replace('.pkl','') in skip)} sleep/wake-only", flush=True)
        for i, path in enumerate(files, 1):
            record = path.name.split(".")[0]
            if record in skip:
                continue
            rec = load_pickle(path)
            x, y = epoch_features(rec["rms1"], rec["hyp"], float(rec["qc"]["rms_ref"]))
            if y.size == 0:
                continue
            frames.append(
                pd.DataFrame(
                    {
                        "record": record,
                        "cohort": rec["cohort"],
                        "subject": str(rec["subject"]),
                        "split_own": rec["split_own"],
                        "split_comb": rec["split_comb"],
                        "stage": y,
                        **{name: x[:, k] for k, name in enumerate(FEAT_NAMES)},
                    }
                )
            )
            if i % 400 == 0:
                print(f"  {cohort} {i}/{len(files)}", flush=True)
    return pd.concat(frames, ignore_index=True)


def run_one(df: pd.DataFrame, split_col: str, task: str, dataset: str) -> tuple[dict, np.ndarray]:
    y_all = df["stage"].to_numpy()
    if task == "5class":
        y = y_all
        labels = list(FIVE)
        names = [FIVE_NAME[c] for c in FIVE]
    else:
        y = to_three(y_all)
        labels = [0, 1, 2]
        names = [THREE_NAME[c] for c in labels]
    split = df[split_col].to_numpy()
    x = df[FEAT_NAMES].to_numpy(dtype=np.float64)
    tr = split == "train"
    te = split == "test"
    # drop rows whose mapped label is invalid
    ok = np.isin(y, labels)
    tr, te = tr & ok, te & ok
    pred = _fit_predict(x[tr], y[tr], x[te])
    metrics = _metrics(y[te], pred, labels, names)
    lo, hi = _patient_bootstrap(df.loc[te, "record"].to_numpy(), y[te], pred, labels)
    cm = confusion_matrix(y[te], pred, labels=labels)
    metrics.update(
        {
            "dataset": dataset,
            "task": task,
            "kappa_lo": lo,
            "kappa_hi": hi,
            "n_train_epochs": int(tr.sum()),
            "n_train_patients": int(df.loc[tr, "record"].nunique()),
            "n_test_patients": int(df.loc[te, "record"].nunique()),
        }
    )
    cm_df = pd.DataFrame(cm, index=[f"true_{n}" for n in names], columns=[f"pred_{n}" for n in names])
    cm_df.insert(0, "task", task)
    cm_df.insert(0, "dataset", dataset)
    return metrics, cm_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Chin-EMG sleep-stage logistic regression.")
    parser.add_argument("--cohorts", nargs="+", default=["shhs1", "shhs2"])
    args = parser.parse_args()

    df = collect(tuple(args.cohorts))
    print(f"epochs {len(df):,} patients {df.record.nunique():,}", flush=True)
    OUT_TAB.mkdir(parents=True, exist_ok=True)
    # keep a compact cache so the fit can be repeated without re-reading pickles
    cache = OUT_TAB / "emg_stage_epochs.parquet"
    df.to_parquet(cache, index=False)

    metric_rows = []
    cms = []
    jobs = [("shhs1", "split_own"), ("shhs2", "split_own"), ("combined", "split_comb")]
    for dataset, split_col in jobs:
        part = df if dataset == "combined" else df[df.cohort == dataset]
        part = part[part[split_col].isin(["train", "val", "test"])]
        for task in ("5class", "3class"):
            print(f"fit {dataset} {task}", flush=True)
            metrics, cm = run_one(part, split_col, task, dataset)
            metric_rows.append(metrics)
            cms.append(cm.reset_index(names="true_stage"))
            names = ["W", "N1", "N2", "N3", "REM"] if task == "5class" else ["W", "NREM", "REM"]
            mat = cm.drop(columns=["dataset", "task"]).to_numpy()
            _confusion_figure(
                mat,
                names,
                f"{dataset} {task}  kappa {metrics['kappa']:.2f} [{metrics['kappa_lo']:.2f}-{metrics['kappa_hi']:.2f}]",
                OUT_FIG / f"fig_emg_stage_{dataset}_{task}.png",
            )
            print(
                f"  kappa {metrics['kappa']:.3f} [{metrics['kappa_lo']:.3f}-{metrics['kappa_hi']:.3f}] "
                f"macroF1 {metrics['macro_f1']:.3f}",
                flush=True,
            )

    metrics_df = pd.DataFrame(metric_rows)
    front = ["dataset", "task", "kappa", "kappa_lo", "kappa_hi", "macro_f1", "n_test_epochs", "n_test_patients", "n_train_epochs", "n_train_patients"]
    f1_cols = [c for c in metrics_df.columns if c.startswith("f1_")]
    metrics_df = metrics_df[front + f1_cols]
    metrics_df.to_csv(OUT_TAB / "emg_stage_metrics.csv", index=False)
    pd.concat(cms, ignore_index=True).to_csv(OUT_TAB / "emg_stage_confusion.csv", index=False)
    print(metrics_df.to_string(index=False), flush=True)
    print(f"wrote {OUT_TAB / 'emg_stage_metrics.csv'}", flush=True)


if __name__ == "__main__":
    main()
