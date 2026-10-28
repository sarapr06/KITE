"""Figures for E22-E30, from the result tables (analysis.plotstyle; one PDF and PNG each).

  fig_signals_onset_vs_5s     E22  strictest AUC per signal, window ending at onset and 5 s before, both visits
  fig_retrain_networks        E25  chin networks 5 s before onset: original against trained 5 s early
  fig_vetter_lag              E27  strictest AUC of the respiratory model against how long before onset
  fig_stride                  E28  events caught and compute against the stride of the sliding window
  fig_event_chance            E29  events caught by the model minus shifted-track chance, all and isolated
  fig_event_type              E30  strictest AUC 5 s before onset, obstructive apneas against hypopneas

Output: pipeline_outputs/paper_analysis/figures/paper/

    python -m analysis.fig_paper
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from analysis import plotstyle as ps
from analysis.common import ANALYSIS_OUT
from pipeline.config import PROJECT_ROOT

plt = ps.plt
PO = PROJECT_ROOT / "pipeline_outputs"
FIG = ANALYSIS_OUT / "figures" / "paper"
STRICT = "strictest: consolidated, no event in previous 120 s"
COHORTS = ("shhs1", "shhs2")
VISIT = {"shhs1": "Visit 1 (SHHS1)", "shhs2": "Visit 2 (SHHS2)"}
SIGNALS = [("emg", "Chin EMG"), ("ecg", "ECG"), ("resp", "Breathing"), ("spo2", "Oxygen (SpO2)"), ("eeg", "EEG"),
           ("all", "All signals")]
NETWORKS = [("efficientnet", "EfficientNet-B0"), ("mobilenet", "MobileNetV2"), ("resnet50", "ResNet-50"),
            ("vgg16", "VGG-16"), ("dcnn_scalogram", "DCNN (scalogram)"), ("rf_mu", "Random forest")]


def _chance_line(ax, vertical: bool = True) -> None:
    (ax.axvline if vertical else ax.axhline)(0.5, color=ps.MUTED, lw=0.8, ls="--", zorder=0)


def _dumbbell(ax, y, a, b, color, err_a=None, err_b=None) -> None:
    """Hollow marker at a, filled at b, joined; optional CI whiskers (lo, hi)."""
    ax.plot([a, b], [y, y], color=color, lw=1.2, alpha=0.5, zorder=1)
    for v, err, face in ((a, err_a, "white"), (b, err_b, color)):
        if err is not None:
            ax.plot(err, [y, y], color=color, lw=0.8, zorder=1)
        ax.plot(v, y, "o", ms=5.5, mfc=face, mec=color, mew=1.3, zorder=3)


def signals() -> None:
    cm = pd.read_csv(PO / "modality_ablation" / "cohorts2" / "cohort_metrics.csv")
    q = cm[(cm.slice == STRICT) & (cm.train_h == 0)].set_index(["cohort", "config", "horizon_sec"])
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    off = {"shhs1": 0.14, "shhs2": -0.14}
    for i, (k, _) in enumerate(SIGNALS):
        for c in COHORTS:
            a, b = q.loc[(c, k, 0.0)], q.loc[(c, k, 5.0)]
            _dumbbell(ax, i + off[c], a.auc, b.auc, ps.COHORT_COLORS[c], (a.lo, a.hi), (b.lo, b.hi))
    ax.set_yticks(range(len(SIGNALS)), [lab for _, lab in SIGNALS])
    ax.set_xlabel("Strictest-test AUC (quiet sleep, no recent event)")
    _chance_line(ax)
    ax.set_xlim(0.46, 0.76)
    ax.grid(axis="y", visible=False)
    ax.set_title("Each signal, window ending at the event and 5 s before", loc="left")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=ps.INK2, label="Window ends at onset"),
                       Line2D([], [], marker="o", ls="", mfc=ps.INK2, mec=ps.INK2, label="Window ends 5 s before"),
                       *[Line2D([], [], color=ps.COHORT_COLORS[c], lw=2, label=VISIT[c]) for c in COHORTS]],
              loc="lower right", fontsize=6.5)
    ps.save(fig, FIG / "fig_signals_onset_vs_5s")


def retrain() -> None:
    rp = pd.read_csv(PO / "v3_retrain" / "retrain_paired.csv")
    rp = rp[(rp.model == "h5") & (rp.test_set == "v3h5") & (rp.comparison == STRICT) & (rp.reference == "orig")]
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.4), sharey=True)
    for ax, c, letter in zip(axes, COHORTS, "ab"):
        for i, (k, _) in enumerate(NETWORKS):
            r = rp[(rp.cohort == c) & (rp.network == k)]
            if r.empty:
                continue
            r = r.iloc[0]
            _dumbbell(ax, i, r.auc_original, r.auc_retrained, ps.COHORT_COLORS[c])
            ax.annotate(f"{r.change:+.3f}", (max(r.auc_original, r.auc_retrained) + 0.004, i), va="center",
                        fontsize=6.5, color=ps.INK2)
        ax.set_yticks(range(len(NETWORKS)), [lab for _, lab in NETWORKS])
        ax.set_xlim(0.5, 0.6)
        _chance_line(ax)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Strictest-test AUC, 5 s before onset")
        ax.set_title(VISIT[c], loc="left")
        ps.panel_label(ax, letter)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=ps.INK2, label="Original model"),
                        Line2D([], [], marker="o", ls="", mfc=ps.INK2, mec=ps.INK2, label="Trained on windows ending 5 s early")],
               loc="lower center", ncol=2, fontsize=6.5, bbox_to_anchor=(0.55, -0.18))
    ps.save(fig, FIG / "fig_retrain_networks")


def vetter_lag() -> None:
    vm = pd.read_csv(PO / "vetter2" / "vetter_metrics.csv")
    lags = (0, 15, 30, 60, 90, 120, 150)
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    for c in COHORTS:
        r = pd.concat([vm[(vm.cohort == c) & (vm.run == f"paper_lag{lag}") & (vm.comparison == STRICT)] for lag in lags])
        ps.band(ax, r.test_lag, r.auc, r.lo, r.hi, ps.COHORT_COLORS[c], label=VISIT[c])
        ax.plot(r.test_lag, r.auc, "o", ms=3.5, color=ps.COHORT_COLORS[c])
    _chance_line(ax, vertical=False)
    ax.set_xlabel("Window ends this many seconds before onset")
    ax.set_ylabel("Strictest-test AUC")
    ax.set_xticks(lags)
    ax.set_ylim(0.48, 0.8)
    ax.set_title("Respiratory model (Vetter et al. design)", loc="left")
    ax.legend(loc="upper right")
    ps.save(fig, FIG / "fig_vetter_lag")


def stride() -> None:
    ev = pd.read_csv(PO / "stride2" / "stride_events_v3w10.csv")
    ev = ev[ev.fa_target_per_h == 10.0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.2, 2.5))
    for c in COHORTS:
        r = ev[ev.cohort == c].sort_values("stride_sec")
        a.plot(r.stride_sec, r.sensitivity, "o-", ms=3.5, color=ps.COHORT_COLORS[c], label=VISIT[c])
    a.set_xscale("log")
    a.set_xticks([0.1, 0.25, 0.5, 1, 2, 5, 10], ["0.1", "0.25", "0.5", "1", "2", "5", "10"])
    a.set_ylim(0, 0.6)
    a.set_xlabel("Stride (s)")
    a.set_ylabel("Events caught at 10 false alarms/h")
    a.set_title("Detection", loc="left")
    a.legend(loc="lower left")
    ps.panel_label(a, "a")
    for path, label, style in ((PO / "stride2" / "stride_timing_v3w10_shhs2.csv", "Respiratory model (3 seeds)", "-"),
                               (PO / "stride2" / "stride_timing_chin_shhs2.csv", "Chin EfficientNet-B0", "--")):
        t = pd.read_csv(path)
        t = t[t.threads == 1].groupby("stride_sec").sec_per_hour.mean()
        b.plot(t.index, t.values, "o", ls=style, ms=3.5, color=ps.INK2)
        above = style == "--"
        b.annotate(label, (t.index[3], t.values[3]), xytext=(5, 5) if above else (-5, -6), textcoords="offset points",
                   fontsize=6.5, color=ps.INK2, ha="left" if above else "right", va="bottom" if above else "top")
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xticks([0.1, 0.25, 0.5, 1, 2, 5, 10], ["0.1", "0.25", "0.5", "1", "2", "5", "10"])
    b.set_xlabel("Stride (s)")
    b.set_ylabel("Compute per hour of sleep (s, 1 core)")
    b.set_title("Run time", loc="left")
    ps.panel_label(b, "b")
    fig.tight_layout()
    ps.save(fig, FIG / "fig_stride")


def event_chance() -> None:
    d = pd.read_csv(PO / "event_chance" / "event_chance.csv")
    d = d[d.fa_target_per_h == 10.0]
    models = [("nam_v3w10", "Respiratory model (E27)"), ("chin_effnet", "Chin EfficientNet-B0"),
              ("small_emg", "Chin, small model"), ("small_resp", "Breathing"), ("small_spo2", "Oxygen (SpO2)"),
              ("small_eeg", "EEG"), ("small_all", "All signals")]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 0.4 * len(models) + 1.1), sharey=True)
    off = {"shhs1": -0.15, "shhs2": 0.15}
    for ax, (col, title, letter) in zip(axes, (("minus_chance", "All events", "a"),
                                               ("minus_chance_isolated", "Isolated events (none in the previous 2 min)", "b"))):
        ax.axvline(0, color=ps.MUTED, lw=0.8, ls="--", zorder=0)
        for i, (k, _) in enumerate(models):
            for c in COHORTS:
                r = d[(d.model == k) & (d.cohort == c)].iloc[0]
                y = i + off[c]
                ax.plot([r[f"{col}_lo"], r[f"{col}_hi"]], [y, y], color=ps.COHORT_COLORS[c], lw=0.9)
                ax.plot(r[col], y, "o", ms=5, color=ps.COHORT_COLORS[c])
        ax.set_yticks(range(len(models)), [lab for _, lab in models])
        ax.grid(axis="y", visible=False)
        ax.set_xlim(-0.11, 0.2)
        ax.set_xlabel("Events caught: model minus blind alarms")
        ax.set_title(title, loc="left")
        ps.panel_label(ax, letter)
    axes[0].invert_yaxis()
    fig.legend(handles=[Line2D([], [], marker="o", color=ps.COHORT_COLORS[c], label=VISIT[c]) for c in COHORTS],
               loc="lower center", ncol=2, fontsize=6.5, bbox_to_anchor=(0.55, -0.06))
    fig.suptitle("Whole-night alarms against blind alarms at the same rate (10 false alarms/h, 1-s stride; "
                 "95% night bootstrap)", x=0.01, ha="left", fontsize=8.5, fontweight="bold")
    fig.tight_layout()
    ps.save(fig, FIG / "fig_event_chance")


def event_type() -> None:
    d = pd.read_csv(PO / "event_type" / "event_type_auc.csv")
    d = d[d.horizon_sec == 5.0]
    models = [("chin_effnet", "Chin EfficientNet-B0"), ("small_emg", "Chin, small model"), ("small_resp", "Breathing"),
              ("small_spo2", "Oxygen (SpO2)"), ("small_eeg", "EEG"), ("small_all", "All signals")]
    kinds = [("hypopnea", "o", "Hypopneas"), ("apnea (OA, MA)", "^", "Obstructive apneas")]
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.5), sharey=True)
    for ax, c, letter in zip(axes, COHORTS, "ab"):
        for i, (k, _) in enumerate(models):
            for j, (kind, m, _) in enumerate(kinds):
                r = d[(d.cohort == c) & (d.model == k) & (d.events == kind)].iloc[0]
                y = i + (0.15 if j == 0 else -0.15)
                ax.plot([r.lo, r.hi], [y, y], color=ps.COHORT_COLORS[c], lw=0.9, alpha=0.8)
                ax.plot(r.auc, y, m, ms=5, mfc=ps.COHORT_COLORS[c] if j == 0 else "white", mec=ps.COHORT_COLORS[c], mew=1.2)
        ax.set_yticks(range(len(models)), [lab for _, lab in models])
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        _chance_line(ax)
        ax.set_xlim(0.4, 0.75)
        ax.set_xlabel("Strictest-test AUC, 5 s before onset")
        ax.set_title(VISIT[c], loc="left")
        ps.panel_label(ax, letter)
    n = d[(d.model == "chin_effnet")].groupby(["cohort", "events"]).n_pos.first()
    fig.legend(handles=[Line2D([], [], marker=m, ls="", mfc=ps.INK2 if j == 0 else "white", mec=ps.INK2,
                               label=f"{lab} (n = {n[('shhs1', kind)]:,} on visit 1, {n[('shhs2', kind)]:,} on visit 2)")
                        for j, (kind, m, lab) in enumerate(kinds)], loc="lower center", ncol=2, fontsize=6.5,
               bbox_to_anchor=(0.55, -0.18))
    ps.save(fig, FIG / "fig_event_type")


def main() -> None:
    for f in (signals, retrain, vetter_lag, stride, event_chance, event_type):
        f()
        print(f"{f.__name__} done", flush=True)
    print(f"wrote {FIG}", flush=True)


if __name__ == "__main__":
    main()
