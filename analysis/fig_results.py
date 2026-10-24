"""Model results in the formats of the reference papers (corrected evaluation).

  fig_auc_heatmap        ROC-AUC [95% CI] by model x window, per dataset
  fig_auc_vs_window      window-length effect (Wang et al. Table IV analogue)
  fig_roc_pr             ROC with validation operating points (Rehman Figs 11/13,
                         ESWA Figs 3b/4b) and PR curves with the chance line
  fig_confusion          confusion matrices at the validation threshold
                         (Moradhasel Fig 5, Rehman Figs 10/12)
  fig_metric_bars        Moradhasel Fig 7 style bars, with CIs
  fig_training_curves    validation ROC-AUC per epoch (Moradhasel Fig 5)
  fig_correction         reported (test-tuned) vs corrected (validation) operating point
  fig_stratified         AUC by clean time before window / event type / stage / severity
  fig_stage_controlled   AUC under progressively stricter negative definitions
  fig_per_patient        distribution of within-patient AUC by OSA severity

Usage::

    python -m analysis.fig_results
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from analysis import plotstyle as ps
from analysis import stats as st
from analysis.common import best_by_validation, ANALYSIS_OUT, PRED_DIR, WINDOWS
from analysis.eval_models import RES, list_predictions
from pipeline.config import config_for_run, window_tag
from pipeline.utils import get_logger

LOG = get_logger("analysis.fig_results")
FIG = ANALYSIS_OUT / "figures" / "results"
DS = ("shhs1", "shhs2", "combined")
MAIN_WINDOW = 10.0


def _load_metrics() -> pd.DataFrame:
    m = pd.read_csv(RES / "main_metrics.csv")
    return m[m.tag.isna() | (m.tag == "")]


def fig_auc_heatmap(m: pd.DataFrame) -> None:
    # one model list for all panels (sharey): a model that exists for one dataset only (SVM, SHHS2) gets "–" cells
    models = [x for x in ps.MODEL_ORDER if x in set(m.model)]
    wins = sorted(m.window.unique())
    wide = len(wins) > 3
    fig, axes = ps.plt.subplots(1, 3, figsize=(11.0 if wide else 7.2, 3.4 if wide else 2.9), sharey=True)
    for ax, ds, letter in zip(axes, DS, "abc"):
        d = m[m.dataset == ds]
        if not len(d):
            ax.set_visible(False)
            continue
        A = np.full((len(models), len(wins)), np.nan)
        for i, mo in enumerate(models):
            for j, w in enumerate(wins):
                r = d[(d.model == mo) & (d.window == w)]
                if len(r):
                    A[i, j] = r.roc_auc.iloc[0]
                    lo, hi = r.roc_auc_lo.iloc[0], r.roc_auc_hi.iloc[0]
                    ax.text(j, i, f"{A[i, j]:.3f}\n[{lo:.3f}-{hi:.3f}]", ha="center", va="center", fontsize=5.2,
                            color="white" if A[i, j] > 0.70 else ps.INK)
                else:
                    ax.text(j, i, "–", ha="center", va="center", fontsize=6.5, color=ps.MUTED)
        ax.set_facecolor(ps.NEUTRAL)
        ax.imshow(np.ma.masked_invalid(A), cmap=ps.SEQ, vmin=0.55, vmax=0.80, aspect="auto")
        ax.set_xticks(range(len(wins)), [f"{int(w)} s" for w in wins])
        ax.set_yticks(range(len(models)), [ps.MODEL_LABEL[x] for x in models])
        ax.set_ylim(len(models) - 0.5, -0.5)
        ax.grid(False)
        ax.set_title(ps.COHORT_LABEL[ds], loc="left")
        ax.set_xlabel("Pre-event window")
        ps.panel_label(ax, letter)
    fig.suptitle("Test ROC-AUC [patient-bootstrap 95% CI]", x=0.01, ha="left", fontsize=9, fontweight="bold")
    fig.tight_layout()
    ps.save(fig, FIG / "fig_auc_heatmap")


def fig_auc_vs_window(m: pd.DataFrame) -> None:
    fig, axes = ps.plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for ax, ds, letter in zip(axes, DS, "abc"):
        d = m[m.dataset == ds]
        for i, mo in enumerate(ps.MODEL_ORDER):
            dd = d[d.model == mo].sort_values("window")
            if not len(dd):
                continue
            x = np.log(dd.window.values) + (i - 3) * 0.02
            ax.errorbar(x, dd.roc_auc, yerr=[dd.roc_auc - dd.roc_auc_lo, dd.roc_auc_hi - dd.roc_auc],
                        color=ps.MODEL_COLORS[mo], marker="o", ms=3.5, lw=1.2, capsize=0, label=ps.MODEL_LABEL[mo])
        ax.set_xticks(np.log(WINDOWS), [f"{int(w)}" for w in WINDOWS])
        ax.set_xlabel("Pre-event window (s, log scale)")
        ax.set_title(ps.COHORT_LABEL[ds], loc="left")
        ps.panel_label(ax, letter)
    axes[0].set_ylabel("Test ROC-AUC (95% CI)")
    axes[-1].legend(loc="lower right", fontsize=5.5)
    fig.tight_layout()
    ps.save(fig, FIG / "fig_auc_vs_window")


def _test_val(path: str):
    d = pd.read_parquet(path)
    return d[d.split == "test"], d[d.split == "val"]


def fig_roc_pr(preds: pd.DataFrame, window: float = MAIN_WINDOW) -> None:
    fig, axes = ps.plt.subplots(2, 3, figsize=(7.2, 4.9))
    for j, ds in enumerate(DS):
        sub = preds[(preds.dataset == ds) & (preds.window == window) & (preds.tag == "")]
        prev = None
        for mo in ps.MODEL_ORDER:
            r = sub[sub.model == mo]
            if not len(r):
                continue
            te, va = _test_val(r.path.iloc[0])
            y, p = te.label.values, te.prob.values
            fpr, tpr, _ = roc_curve(y, p)
            auc = st.auc_mw(y, p)
            col = ps.MODEL_COLORS[mo]
            axes[0, j].plot(fpr, tpr, color=col, lw=1.2, label=f"{ps.MODEL_LABEL[mo]} ({auc:.3f})")
            thr = st.youden_threshold(va.label.values, va.prob.values)
            mt = st.metrics_from_counts(st.threshold_counts(y, p, thr))
            axes[0, j].plot(1 - mt["specificity"], mt["sensitivity"], "o", color=col, ms=5, mec="white", mew=1.0)
            pr, rc, _ = precision_recall_curve(y, p)
            axes[1, j].plot(rc, pr, color=col, lw=1.2, label=ps.MODEL_LABEL[mo])
            prev = y.mean()
        axes[0, j].plot([0, 1], [0, 1], color=ps.AXIS, lw=0.8)
        axes[0, j].set_xlabel("False positive rate (1 - specificity)")
        axes[0, j].set_title(f"{ps.COHORT_LABEL[ds]}, {int(window)} s window", loc="left")
        axes[0, j].legend(loc="lower right", fontsize=5.3, title="ROC-AUC", title_fontsize=5.5)
        if prev is not None:
            axes[1, j].axhline(prev, color=ps.INK2, lw=0.9)
            axes[1, j].text(0.02, prev - 0.02, f"chance = prevalence {prev:.2f}", va="top", fontsize=6, color=ps.INK2)
        axes[1, j].set_xlabel("Recall (sensitivity)")
        axes[1, j].set_ylim(max(0.0, (prev or 0.5) - 0.3), 1.0)
    axes[0, 0].set_ylabel("True positive rate (sensitivity)")
    axes[1, 0].set_ylabel("Precision")
    for a, l in zip(axes.flat, "abcdef"):
        ps.panel_label(a, l)
    fig.text(0.01, -0.01, "Dots: operating point at the Youden threshold chosen on validation patients.", fontsize=6, color=ps.INK2)
    fig.tight_layout()
    ps.save(fig, FIG / f"fig_roc_pr_{window_tag(window)}")


def fig_confusion(m: pd.DataFrame, preds: pd.DataFrame, window: float = MAIN_WINDOW) -> None:
    fig, axes = ps.plt.subplots(1, 3, figsize=(7.2, 2.5))
    for ax, ds, letter in zip(axes, DS, "abc"):
        d = m[(m.dataset == ds) & (m.window == window)]
        if not len(d):
            ax.set_visible(False)
            continue
        best = best_by_validation(d).iloc[0]
        r = preds[(preds.dataset == ds) & (preds.window == window) & (preds.model == best.model) & (preds.tag == "")]
        te, va = _test_val(r.path.iloc[0])
        thr = st.youden_threshold(va.label.values, va.prob.values)
        tp, fp, fn, tn = st.threshold_counts(te.label.values, te.prob.values, thr)
        M = np.array([[tp, fn], [fp, tn]])
        rowpct = M / M.sum(1, keepdims=True)
        ax.imshow(rowpct, cmap=ps.SEQ, vmin=0, vmax=1)
        for i in range(2):
            for k in range(2):
                ax.text(k, i, f"{int(M[i, k]):,}\n({100*rowpct[i, k]:.1f}%)", ha="center", va="center", fontsize=7,
                        color="white" if rowpct[i, k] > 0.6 else ps.INK)
        ax.set_xticks([0, 1], ["Pre-event", "Normal"])
        ax.set_yticks([0, 1], ["Pre-event", "Normal"])
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.grid(False)
        ax.set_title(f"{ps.COHORT_LABEL[ds]}: {ps.MODEL_LABEL[best.model]}", loc="left", fontsize=7.5)
        ps.panel_label(ax, letter)
    fig.text(0.01, -0.04, f"{int(window)} s window, best ROC-AUC model per dataset; threshold = Youden's J on validation "
             "patients; row percentages = sensitivity / specificity.", fontsize=6, color=ps.INK2)
    fig.tight_layout()
    ps.save(fig, FIG / f"fig_confusion_{window_tag(window)}")


def fig_metric_bars(m: pd.DataFrame, window: float = MAIN_WINDOW, thr: str = "youden") -> None:
    metrics = [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced acc."), ("sensitivity", "Sensitivity"),
               ("specificity", "Specificity"), ("precision", "Precision"), ("f1", "F1"), ("mcc", "MCC")]
    fig, axes = ps.plt.subplots(3, 1, figsize=(7.2, 6.2), sharex=True)
    for ax, ds, letter in zip(axes, DS, "abc"):
        d = m[(m.dataset == ds) & (m.window == window)]
        models = [x for x in ps.MODEL_ORDER if x in set(d.model)]
        n = len(models)
        width = 0.8 / max(n, 1)
        for i, mo in enumerate(models):
            r = d[d.model == mo].iloc[0]
            vals = [r[f"{thr}_{k}"] for k, _ in metrics]
            lo = [r[f"{thr}_{k}"] - r[f"{thr}_{k}_lo"] for k, _ in metrics]
            hi = [r[f"{thr}_{k}_hi"] - r[f"{thr}_{k}"] for k, _ in metrics]
            x = np.arange(len(metrics)) + (i - (n - 1) / 2) * width
            ax.bar(x, vals, width=width * 0.9, color=ps.MODEL_COLORS[mo], label=ps.MODEL_LABEL[mo])
            ax.errorbar(x, vals, yerr=[lo, hi], fmt="none", ecolor=ps.INK2, elinewidth=0.6)
        prev = d.prevalence.iloc[0] if len(d) else np.nan
        ax.axhline(prev, color=ps.INK2, lw=0.8)
        ax.text(len(metrics) - 0.5, prev + 0.01, f"always-positive accuracy = {prev:.2f}", ha="right", va="bottom",
                fontsize=6, color=ps.INK2)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Value (95% CI)")
        ax.set_title(f"{ps.COHORT_LABEL[ds]}, {int(window)} s window", loc="left")
        ps.panel_label(ax, letter)
    axes[-1].set_xticks(range(len(metrics)), [l for _, l in metrics])
    axes[0].legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.45), fontsize=6)
    fig.text(0.01, -0.01, "Threshold = Youden's J chosen on validation patients and applied unchanged to test patients.",
             fontsize=6, color=ps.INK2)
    fig.tight_layout()
    ps.save(fig, FIG / f"fig_metric_bars_{window_tag(window)}")


def fig_training_curves(window: float = MAIN_WINDOW) -> None:
    fig, axes = ps.plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    for ax, ds, letter in zip(axes, DS, "abc"):
        out = config_for_run(window, ds).paths.output_dir
        for mo in ps.MODEL_ORDER:
            p = out / mo / "train_log.csv"
            if not p.exists():
                continue
            t = pd.read_csv(p)
            if "epoch" not in t:
                continue
            ax.plot(t.epoch, t.roc_auc, marker="o", ms=3, color=ps.MODEL_COLORS[mo], label=ps.MODEL_LABEL[mo])
        ax.set_xlabel("Epoch")
        ax.set_title(f"{ps.COHORT_LABEL[ds]}, {int(window)} s", loc="left")
        ps.panel_label(ax, letter)
    axes[0].set_ylabel("Validation ROC-AUC")
    axes[-1].legend(fontsize=5.5, loc="lower right")
    fig.tight_layout()
    ps.save(fig, FIG / f"fig_training_curves_{window_tag(window)}")


def fig_correction(m: pd.DataFrame) -> None:
    fig, axes = ps.plt.subplots(1, 2, figsize=(7.2, 2.9))
    d = m.dropna(subset=["orig_specificity"])
    for ax, key, lab, letter in ((axes[0], "sensitivity", "Sensitivity", "a"), (axes[1], "specificity", "Specificity", "b")):
        for ds, mk in zip(DS, ("o", "s", "^")):
            dd = d[d.dataset == ds]
            ax.scatter(dd[f"orig_{key}"], dd[f"sens90_{key}"], s=14, marker=mk, color=ps.COHORT_COLORS[ds],
                       edgecolor="white", lw=0.5, label=ps.COHORT_LABEL[ds])
        lo = min(d[f"orig_{key}"].min(), d[f"sens90_{key}"].min()) - 0.02
        hi = max(d[f"orig_{key}"].max(), d[f"sens90_{key}"].max()) + 0.02
        ax.plot([lo, hi], [lo, hi], color=ps.AXIS, lw=0.8)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(f"{lab} as reported (threshold tuned on test)")
        ax.set_ylabel(f"{lab}, threshold from validation")
        ax.set_title(f"{lab}: reported vs corrected", loc="left")
        ps.panel_label(ax, letter)
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    ps.save(fig, FIG / "fig_threshold_correction")


def fig_stratified(window: float = MAIN_WINDOW) -> None:
    s = pd.read_csv(RES / "stratified_auc.csv")
    s = s[(s.window == window) & (s.tag.isna() | (s.tag == ""))]
    if not len(s):
        return
    best = _load_metrics()
    best = best_by_validation(best[best.window == window]).groupby("dataset").head(1)
    variables = ["clean time before window (s)", "context before event", "event type", "sleep stage of window",
                 "OSA severity (AHI3%)"]
    variables = [v for v in variables if (s.variable == v).any()]
    short = {"Arousal in previous 20 s": "arousal <=20 s", "Wake epoch in previous 30 s (no arousal)": "wake <=30 s",
             "Consolidated sleep (no arousal or wake in previous 90 s)": "consolidated",
             "Arousal or wake only 20-90 s before": "other"}
    fig, axes = ps.plt.subplots(1, len(variables), figsize=(1.8 * len(variables), 2.8), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, var, letter in zip(axes, variables, "abcde"):
        for k, ds in enumerate(DS):
            b = best[best.dataset == ds]
            if not len(b):
                continue
            d = s[(s.dataset == ds) & (s.model == b.model.iloc[0]) & (s.variable == var)].dropna(subset=["auc_est"])
            if not len(d):
                continue
            x = np.arange(len(d)) + (k - 1) * 0.22
            ax.errorbar(x, d.auc_est, yerr=[d.auc_est - d.auc_lo, d.auc_hi - d.auc_est], fmt="o", ms=3.5,
                        color=ps.COHORT_COLORS[ds], label=f"{ps.COHORT_LABEL[ds]} ({ps.MODEL_LABEL[b.model.iloc[0]]})")
            ax.set_xticks(np.arange(len(d)), d.level.astype(str).map(lambda v: short.get(v, v)), rotation=45,
                          ha="right", fontsize=6)
        ax.axhline(0.5, color=ps.AXIS, lw=0.8)
        ax.set_title(var.replace(" (s)", "\n(s)").replace(" of window", "\nof window"), loc="left", fontsize=7.5)
        ps.panel_label(ax, letter)
    axes[0].set_ylabel(f"Test ROC-AUC (95% CI), {int(window)} s")
    axes[0].legend(fontsize=5, loc="lower left")
    fig.tight_layout()
    ps.save(fig, FIG / f"fig_stratified_{window_tag(window)}")


def fig_stage_controlled() -> None:
    p = RES / "stage_controlled_auc.csv"
    if not p.exists():
        return
    s = pd.read_csv(p)
    best = _load_metrics()
    scen = [x for x in sorted(s.scenario.unique()) if not x.startswith("8")]
    for w in sorted(s.window.unique()):
        fig, ax = ps.plt.subplots(figsize=(7.2, 3.0))
        b = best_by_validation(best[best.window == w]).groupby("dataset").head(1)
        for k, ds in enumerate(DS):
            bb = b[b.dataset == ds]
            if not len(bb):
                continue
            d = s[(s.dataset == ds) & (s.window == w) & (s.model == bb.model.iloc[0])].set_index("scenario").reindex(scen)
            x = np.arange(len(scen)) + (k - 1) * 0.22
            ax.errorbar(x, d.auc, yerr=[d.auc - d.lo, d.hi - d.auc], fmt="o", ms=4, color=ps.COHORT_COLORS[ds],
                        label=f"{ps.COHORT_LABEL[ds]} ({ps.MODEL_LABEL[bb.model.iloc[0]]})")
        ax.axhline(0.5, color=ps.AXIS, lw=0.8)
        ax.set_xticks(range(len(scen)), [x[2:] for x in scen], rotation=20, ha="right", fontsize=6.5)
        ax.set_ylabel("Test ROC-AUC (95% CI)")
        ax.set_title(f"Same saved models, stricter definitions of 'normal' ({int(w)} s window)", loc="left")
        ax.legend(fontsize=6)
        fig.tight_layout()
        ps.save(fig, FIG / f"fig_stage_controlled_{window_tag(w)}")


def fig_per_patient(window: float = MAIN_WINDOW) -> None:
    p = RES / "per_patient_auc.csv"
    if not p.exists():
        return
    pp = pd.read_csv(p)
    pt = pd.read_parquet(ANALYSIS_OUT / "aggregates" / "patients.parquet").set_index("record")
    best = _load_metrics()
    best = best_by_validation(best[best.window == window]).groupby("dataset").head(1)
    fig, axes = ps.plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for ax, ds, letter in zip(axes, DS, "abc"):
        b = best[best.dataset == ds]
        if not len(b):
            continue
        d = pp[(pp.dataset == ds) & (pp.window == window) & (pp.model == b.model.iloc[0])].copy()
        d["severity"] = d.patient.map(pt["severity"])
        groups = [g for g in ("normal", "mild", "moderate", "severe") if (d.severity == g).sum() >= 5]
        data = [d[d.severity == g].auc.values for g in groups]
        if data:
            parts = ax.violinplot(data, showmedians=True, widths=0.7)
            for pc, g in zip(parts["bodies"], groups):
                pc.set_facecolor(ps.SEVERITY_COLORS[g])
                pc.set_alpha(0.6)
            ax.set_xticks(range(1, len(groups) + 1), [f"{g}\n(n={len(x)})" for g, x in zip(groups, data)], fontsize=6)
        ax.axhline(0.5, color=ps.AXIS, lw=0.8)
        ax.set_title(f"{ps.COHORT_LABEL[ds]}: {ps.MODEL_LABEL[b.model.iloc[0]]}", loc="left", fontsize=7.5)
        ps.panel_label(ax, letter)
    axes[0].set_ylabel(f"Within-patient ROC-AUC ({int(window)} s)")
    fig.tight_layout()
    ps.save(fig, FIG / f"fig_per_patient_auc_{window_tag(window)}")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    m = _load_metrics()
    preds = list_predictions()
    fig_auc_heatmap(m)
    fig_auc_vs_window(m)
    fig_correction(m)
    for w in (10.0, 20.0):
        if ((m.window == w)).any():
            fig_roc_pr(preds, w)
            fig_confusion(m, preds, w)
            fig_metric_bars(m, w)
            fig_training_curves(w)
            fig_stratified(w)
            fig_per_patient(w)
    fig_stage_controlled()
    fig_stage_mix()
    LOG.info("figures -> %s", FIG)


def fig_stage_mix() -> None:
    """Sleep-stage composition of cached v2 positives vs the pipeline's negatives (10 s), test patients."""
    import glob

    from analysis.common import PASS_DIR, STAGE_LABEL, load_pickle, record_splits, window_stage

    rows = []
    for c in ("shhs1", "shhs2"):
        files = sorted(glob.glob(str(PASS_DIR / c / "*.pkl.gz")))
        for f in files:
            if record_splits(Path(f).name.split(".")[0])[0] != "test":   # own-visit test split
                continue
            rec = load_pickle(f)
            neg = rec["neg10"]
            for s in neg["stage"][neg["set"] == "protocol"]:
                rows.append((c, "Negatives (event-free)", STAGE_LABEL.get(int(s), "U")))
            ev = rec["events"]
            for t in ev["onset"][rec["posmap"][10.0]]:
                rows.append((c, "Positives (pre-event)", STAGE_LABEL.get(window_stage(rec["hyp"], t - 10, t)[0], "U")))
    if not rows:
        return
    df = pd.DataFrame(rows, columns=["cohort", "cls", "stage"])
    tab = df.groupby(["cohort", "cls"]).stage.value_counts(normalize=True).unstack(fill_value=0) * 100
    tab.to_csv(RES / "stage_mix_v2_windows.csv")
    stages = [s for s in ("W", "N1", "N2", "N3", "REM") if s in tab.columns]
    fig, ax = ps.plt.subplots(figsize=(7.2, 2.4))
    labels = [f"{ps.COHORT_LABEL[c]}  {k.split(' ')[0].lower()}" for c, k in tab.index]
    left = np.zeros(len(tab))
    for s in stages:
        v = tab[s].values
        ax.barh(labels, v, left=left, color=ps.STAGE_COLORS[s], height=0.6, label=s, edgecolor="white", linewidth=1.5)
        for i, (l, x) in enumerate(zip(left, v)):
            if x >= 7:
                ax.text(l + x / 2, i, f"{x:.0f}%", ha="center", va="center", fontsize=6.5,
                        color="white" if s in ("N2", "N3", "REM") else ps.INK)
        left += v
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.set_xlabel("Share of 10-s windows (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.28), fontsize=6.5)
    ax.set_title("Sleep stage of the windows the earlier models were tested on", loc="left", pad=22)
    fig.tight_layout()
    ps.save(fig, FIG / "fig_stage_mix_v2")


if __name__ == "__main__":
    main()
