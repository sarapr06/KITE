"""Assemble a corrected PI packet next to the original (which is left untouched).

pipeline_outputs/pi_packet_corrected/
  README_ERRATA.md                what changed vs pi_packet/ and why
  corrected_metrics_readable.csv  one row per dataset x window x model, 95% CIs
  corrected_best_per_dataset_window.csv
  stage_controlled_auc.csv        (when available)
  figures/                        key figures (PNG + PDF)

Usage::

    python -m analysis.pi_packet_corrected
"""
from __future__ import annotations

import shutil

import pandas as pd

from analysis.common import best_by_validation, ANALYSIS_OUT
from analysis.plotstyle import MODEL_LABEL
from pipeline.config import PROJECT_ROOT

OUT = PROJECT_ROOT / "pipeline_outputs" / "pi_packet_corrected"
RES = ANALYSIS_OUT / "tables" / "results"


def _ci(r, k, pct=False, d=3):
    f = 100 if pct else 1
    return f"{f * r[k]:.{1 if pct else d}f} [{f * r[k + '_lo']:.{1 if pct else d}f}-{f * r[k + '_hi']:.{1 if pct else d}f}]"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    m = pd.read_csv(RES / "main_metrics.csv")
    m = m[m.tag.isna() | (m.tag == "")]
    rows = []
    for r in m.sort_values(["dataset", "window", "roc_auc"], ascending=[True, True, False]).itertuples():
        r = r._asdict()
        rows.append({
            "Dataset": r["dataset"].upper(), "Window (s)": int(r["window"]), "Model": MODEL_LABEL.get(r["model"], r["model"]),
            "Test patients": int(r["n_patients"]), "Test windows": int(r["n_windows"]),
            "Positive share (chance PR-AUC)": f"{r['prevalence']:.3f}",
            "ROC-AUC [95% CI]": _ci(r, "roc_auc"), "Within-patient AUC [95% CI]": _ci(r, "within_auc_pooled") if r.get("within_auc_pooled") == r.get("within_auc_pooled") else "-",
            "PR-AUC [95% CI]": _ci(r, "pr_auc"), "Adjusted PR-AUC [95% CI]": _ci(r, "pr_auc_adj"),
            "Sens @ val 90% rule [95% CI]": _ci(r, "sens90_sensitivity", True), "Spec @ val 90% rule [95% CI]": _ci(r, "sens90_specificity", True),
            "Sens @ val Youden [95% CI]": _ci(r, "youden_sensitivity", True), "Spec @ val Youden [95% CI]": _ci(r, "youden_specificity", True),
            "Balanced acc. @ Youden": f"{100 * r['youden_balanced_accuracy']:.1f}", "MCC @ Youden": f"{r['youden_mcc']:.3f}",
            "Reported (test-tuned) sens/spec": f"{100 * (r['orig_sensitivity'] or 0):.1f} / {100 * (r['orig_specificity'] or 0):.1f}",
        })
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "corrected_metrics_readable.csv", index=False)
    best = best_by_validation(m).groupby(["dataset", "window"]).head(1).sort_values(["dataset", "window"])
    t[t.apply(lambda x: (x["Dataset"].lower(), x["Window (s)"], x["Model"]) in
              {(b.dataset, int(b.window), MODEL_LABEL.get(b.model, b.model)) for b in best.itertuples()}, axis=1)] \
        .to_csv(OUT / "corrected_best_per_dataset_window.csv", index=False)
    for name in ("stage_controlled_auc.csv", "stratified_auc.csv", "pairwise_cnn_auc_differences.csv",
                 "baselines_negative_control.csv", "stage_mix_v2_windows.csv"):
        if (RES / name).exists():
            shutil.copy(RES / name, OUT / name)
    for name in ("table_isolated_events_by_context.csv", "table_pre_event_trend.csv"):
        src = ANALYSIS_OUT / "tables" / "physiology" / name
        if src.exists():
            shutil.copy(src, OUT / name)
    for sub, stem in (("results", "fig_auc_heatmap"), ("results", "fig_threshold_correction"),
                      ("results", "fig_auc_vs_window"), ("results", "fig_stage_controlled_w10s"),
                      ("results", "fig_roc_pr_w10s"), ("physiology", "fig_event_locked_rms"),
                      ("results", "fig_stage_mix_v2"), ("physiology", "fig_isolated_events_by_context")):
        for ext in ("png", "pdf"):
            src = ANALYSIS_OUT / "figures" / sub / f"{stem}.{ext}"
            if src.exists():
                shutil.copy(src, OUT / "figures" / src.name)
    (OUT / "README_ERRATA.md").write_text(errata(m))


def _read(path):
    try:
        return pd.read_csv(path) if path.exists() else pd.DataFrame()
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def errata(m: pd.DataFrame) -> str:
    """README text; every number is read from the result tables."""
    mix = _read(RES / "stage_mix_v2_windows.csv")
    base = _read(RES / "baselines_negative_control.csv")
    sc = _read(RES / "stage_controlled_auc.csv")
    ctx = _read(ANALYSIS_OUT / "tables" / "physiology" / "table_isolated_events_by_context.csv")
    posm = pd.read_parquet(ANALYSIS_OUT / "aggregates" / "posmeta.parquet")
    p10 = posm[posm.window == 10.0]
    prev = f"{100 * m.prevalence.min():.0f}-{100 * m.prevalence.max():.0f}%"
    neg = mix[mix.cls.str.startswith("Neg")] if len(mix) else mix
    pos = mix[mix.cls.str.startswith("Pos")] if len(mix) else mix
    stage_txt = (f"negatives {neg.W.min():.0f}-{neg.W.max():.0f}% wake vs positives {pos.W.min():.0f}-{pos.W.max():.0f}%; "
                 f"positives {pos.REM.min():.0f}-{pos.REM.max():.0f}% REM vs negatives {neg.REM.max():.0f}% at most") if len(mix) else "see stage_mix_v2_windows.csv"
    short = f"{100 * (p10.clean_before < 6).mean():.0f}%" if len(p10) else "a share"
    lines = [
        "# Corrected PI packet (October 2026)", "",
        "This replaces the numbers in `pipeline_outputs/pi_packet/` (left unchanged for reference).",
        "The trained models are the same; only the evaluation changed. Every number below is read",
        "from the tables in this folder.", "",
        "## What was wrong in pi_packet/", "",
        "1. **Threshold chosen on the test set.** README_for_PI.txt says the 90%-sensitivity threshold was tuned on",
        "   validation; `pipeline/evaluate.py` tuned it on the test labels (every report shows sensitivity = 0.9000).",
        "   Sensitivity, specificity, accuracy and F1/F2 were optimistic. ROC-AUC and PR-AUC were not affected.",
        f"2. **Accuracy below the trivial baseline.** Test sets are {prev} positive, so always predicting",
        "   'pre-event' already reaches that accuracy. Accuracy should not rank models or windows.",
        "3. **Different negatives per model family.** Negatives were seeded with Python's per-process `hash()`,",
        "   so model families were tested on different negatives that cannot be regenerated.",
        f"4. **Sleep-stage imbalance** ({stage_txt}) and **post-event contamination**",
        f"   ({short} of 10-s positive windows start less than 6 s after the previous event ended).", "",
    ]
    if len(base):
        so = base[base.model == "stage only"].set_index("cohort")
        best = best_by_validation(m[m.window == 10.0]).groupby("dataset").head(1).set_index("dataset")
        lines += ["## Negative control: sleep stage alone", "",
                  "A logistic regression that sees only the sleep stage of each 10-s window (fitted on validation",
                  "patients, tested on test patients) reaches:", ""]
        for c in ("shhs1", "shhs2"):
            if c in so.index and c in best.index:
                lines.append(f"* {c.upper()}: stage only AUC {so.loc[c, 'roc_auc']:.3f} [{so.loc[c, 'lo']:.3f}-{so.loc[c, 'hi']:.3f}] "
                             f"vs best chin-EMG model ({MODEL_LABEL.get(best.loc[c, 'model'], best.loc[c, 'model'])}) "
                             f"{best.loc[c, 'roc_auc']:.3f} [{best.loc[c, 'roc_auc_lo']:.3f}-{best.loc[c, 'roc_auc_hi']:.3f}]")
        lines += ["", "So under the v2 sampling, AUC mostly reflects which stage a window comes from.", ""]
    if len(sc):
        lines += ["## Stage-controlled re-evaluation (10 s, same models, new reproducible negatives)", ""]
        best = best_by_validation(m[m.window == 10.0]).groupby("dataset").head(1)
        for b in best.itertuples():
            d = sc[(sc.dataset == b.dataset) & (sc.window == 10.0) & (sc.model == b.model)].set_index("scenario")
            pick = [k for k in d.index if k[0] in "12456"]
            if pick:
                lines.append(f"* {b.dataset.upper()} {MODEL_LABEL.get(b.model, b.model)}: "
                             + "; ".join(f"{k[2:]} {d.loc[k, 'auc']:.3f}" for k in sorted(pick)))
        lines += [""]
    if len(ctx):
        col = "Context before isolated event"
        lines += ["## What precedes isolated events (physiology)", ""]
        for _, r in ctx.iterrows():
            lines.append(f"* {r[col]} ({r['Share of isolated events (%)']:.0f}% of isolated events): level 10 s before onset "
                         f"{r['Level -10..0 s (dB)']:+.2f} dB vs event-free sleep; change over 90 s "
                         f"{r['Change -10..0 vs -90..-60 (median dB)']:+.2f} dB [{r['95% CI']}]")
        lines += ["", "In consolidated sleep the 10 s before an event look like event-free sleep; the 'pre-apnea' EMG",
                  "signal comes from arousals and wake (association, not a causal mechanism).", ""]
    lines += ["## What the corrected tables do", "",
              "* Threshold chosen on validation patients only (90% sensitivity rule as before, and Youden's J).",
              "* 95% confidence intervals from a patient-level bootstrap (1,000 replicates).",
              "* Within-patient AUC (pairs from the same night only) alongside pooled ROC-AUC.",
              "* Positive share shown: the chance level of PR-AUC and the accuracy of an always-positive classifier.",
              "* 'Best model' chosen by validation ROC-AUC, never by test results.", "",
              "The pipeline is fixed for future runs (`--threshold-source val` default, crc32 seeds, `--design v3`",
              "stage-matched sampling); see analysis/README.md.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
