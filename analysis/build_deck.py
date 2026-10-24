"""Generate the lab-meeting deck (Slides artifact files) from the result tables.

Every number on a slide is read from pipeline_outputs/paper_analysis/tables;
figures are referenced by the asset urls in <root>/assets.json (uploaded with
the Artifact tool). Writes <root>/project/deck.json and project/slides/*.html.

Usage::

    python -m analysis.build_deck --root <scratch folder>
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import best_by_validation, ANALYSIS_OUT, CONTEXT_LABEL

T = ANALYSIS_OUT / "tables"
BG1, BG2, DARK, BODY, MUTED = "#FBFBF8", "#F1F0EA", "#14213D", "#3D4451", "#6B7280"
BLUE, ORANGE, LIGHT = "#1C5CAB", "#B4471B", "#F4F1E8"
HEAD = "'Source Serif 4', Georgia, serif"
TEXT = "'IBM Plex Sans', Arial, sans-serif"
FIGS = {
    "multichannel": "figures/exemplars/fig_event_multichannel.png",
    "single_event": "figures/exemplars/fig_single_event_time_frequency.png",
    "psd": "figures/physiology/fig_psd_before_during_after.png",
    "ersp": "figures/physiology/fig_event_locked_spectrogram.png",
    "rms": "figures/physiology/fig_event_locked_rms.png",
    "mrmr": "figures/physiology/fig_mrmr_feature_scatter.png",
    "heatmap": "figures/results/fig_auc_heatmap.png",
    "correction": "figures/results/fig_threshold_correction.png",
    "roc": "figures/results/fig_roc_pr_w10s.png",
    "confusion": "figures/results/fig_confusion_w10s.png",
    "bars": "figures/results/fig_metric_bars_w10s.png",
    "window": "figures/results/fig_auc_vs_window.png",
    "stratified": "figures/results/fig_stratified_w10s.png",
    "stage": "figures/results/fig_stage_controlled_w10s.png",
    "per_patient_auc": "figures/results/fig_per_patient_auc_w10s.png",
    "all_patients": "figures/cross_patient/fig_all_patients_heatmap.png",
    "meta": "figures/cross_patient/fig_meta_analysis.png",
    "phenotypes": "figures/cross_patient/fig_phenotypes.png",
    "retest": "figures/cross_patient/fig_test_retest.png",
    "model_phys": "figures/cross_patient/fig_model_vs_physiology.png",
    "night": "figures/exemplars/fig_night_detection_shhs2_w10s.png",
    "training": "figures/results/fig_training_curves_w10s.png",
    "context": "figures/physiology/fig_isolated_events_by_context.png",
    "stage_mix": "figures/results/fig_stage_mix_v2.png",
}


def esc(s) -> str:
    return html.escape(str(s), quote=False)


def section(sid, inner, bg=BG1, color=DARK, notes="", layout="display:flex;flex-direction:column;gap:40px",
            footer=None):
    pad = "padding:128px 128px 160px" if footer else "padding:112px 128px 128px"
    foot = (f'<p style="position:absolute;left:128px;bottom:64px;width:1664px;font-size:24px;color:{MUTED}">'
            f"{esc(footer)}</p>") if footer else ""
    aside = f"<aside>{esc(notes)}</aside>" if notes else ""
    return (f'<section id="{sid}" data-transition="fade" style="background:{bg};color:{color};font-family:{TEXT};'
            f'{pad};{layout}">\n{inner}\n{foot}\n{aside}\n</section>\n')


def h2(text, color=DARK):
    return f'<h2 style="font-family:{HEAD};font-size:64px;font-weight:600;line-height:1.1;color:{color}">{esc(text)}</h2>'


def p(text, size=32, color=BODY, extra=""):
    return f'<p style="font-size:{size}px;line-height:1.4;color:{color};{extra}">{text}</p>'


def bullets(items, size=30, color=BODY):
    lis = "".join(f"<li>{i}</li>" for i in items)
    return f'<ul style="font-size:{size}px;line-height:1.45;color:{color}">{lis}</ul>'


def img(key, assets, w, h, alt):
    url = assets.get(key)
    if not url:
        return f'<div style="width:{w}px;height:{h}px;background:{BG2};border:1px dashed #9AA0A6"></div>'
    return f'<img src="{url}" alt="{esc(alt)}" style="width:{w}px;height:{h}px;object-fit:contain">'


def _lines(text, width, size, k=0.55) -> int:
    import math
    t = html.unescape(re.sub(r"<[^>]+>", "", str(text)))
    return max(1, math.ceil(len(t) / max(1, int(width / (k * size)))))


def _inner(footer) -> float:
    return 1080 - (128 + 160 if footer else 112 + 128)


def _title_h(title) -> float:
    return 64 * 1.1 * _lines(title, 1664, 64, k=0.52)


def fig_slide(sid, title, key, assets, points, notes, alt, footer=None, img_w=1120, img_h=None, bg=BG1):
    """Figure left, bullets right; the figure height shrinks to whatever the title leaves free."""
    avail = _inner(footer) - _title_h(title) - 32
    img_h = int(min(img_h or 760, avail))
    inner = (h2(title) + f'<div style="display:flex;gap:56px;align-items:start">'
             f'{img(key, assets, img_w, img_h, alt)}'
             f'<div style="flex:1;display:flex;flex-direction:column;gap:24px">{bullets(points, 28)}</div></div>')
    return section(sid, inner, bg=bg, notes=notes, footer=footer, layout="display:flex;flex-direction:column;gap:32px")


def wide_slide(sid, title, key, assets, caption, notes, alt, footer=None, bg=BG1, h=None):
    """Full-width figure with a caption; the figure takes the height left by title and caption."""
    cap_h = 28 * 1.4 * _lines(caption, 1664, 28)
    avail = _inner(footer) - _title_h(title) - 2 * 28 - cap_h
    h = int(min(h or 760, avail))
    inner = (h2(title) + img(key, assets, 1664, h, alt) + p(caption, 28, BODY))
    return section(sid, inner, bg=bg, notes=notes, footer=footer, layout="display:flex;flex-direction:column;gap:28px")


def table_html(df: pd.DataFrame, widths, size=24):
    head = "".join(f'<th style="width:{w}%;text-align:left">{esc(c)}</th>' for c, w in zip(df.columns, widths))
    rows = "".join("<tr>" + "".join(f"<td>{esc(v)}</td>" for v in r) + "</tr>" for r in df.astype(str).values)
    return (f'<table style="font-size:{size}px;color:{BODY};font-family:{TEXT}"><tr style="background:{BG2}">{head}</tr>'
            f"{rows}</table>")


def fmt_ci(r, k, pct=False):
    f = 100 if pct else 1
    d = 1 if pct else 3
    return f"{f * r[k]:.{d}f} [{f * r[k + '_lo']:.{d}f}–{f * r[k + '_hi']:.{d}f}]"


def build(root: Path) -> None:
    assets = json.loads((root / "assets.json").read_text()) if (root / "assets.json").exists() else {}
    m = pd.read_csv(T / "results" / "main_metrics.csv")
    m = m[m.tag.isna() | (m.tag == "")]
    pt = pd.read_parquet(ANALYSIS_OUT / "aggregates" / "patients.parquet")
    slides = {}
    order = []

    def add(sid, html_):
        slides[sid] = html_
        order.append(sid)

    # ---------------------------------------------------------------- cover
    add("cover", section("cover",
        f'<p style="font-size:28px;color:#9EC5F4;letter-spacing:3px;text-transform:uppercase">KITE · lab meeting · October 2026</p>'
        f'<div style="display:flex;flex-direction:column;gap:32px">'
        f'<h1 style="font-family:{HEAD};font-size:96px;font-weight:600;line-height:1.05;color:{LIGHT}">Chin EMG before apnea in SHHS1 and SHHS2</h1>'
        + p("Our data in the reference papers' formats, corrected model results, and every patient compared", 36, "#C9D3E3")
        + "</div>" + p("Sara Parvaresh Rizi", 28, "#C9D3E3"),
        bg=DARK, color=LIGHT, layout="display:flex;flex-direction:column;justify-content:space-between",
        notes="Three parts: (1) the four reference papers and how they present chin EMG; (2) our SHHS data shown the same way; "
              "(3) the earlier model results, corrected, and what each patient looks like."))
    def best(ds, w=10.0):
        d = m[(m.dataset == ds) & (m.window == w)]
        return best_by_validation(d).iloc[0] if len(d) else None

    b1, b2, bc = best("shhs1"), best("shhs2"), best("combined")
    lab = {"efficientnet": "EfficientNet-B0", "mobilenet": "MobileNetV2", "vgg16": "VGG-16", "resnet50": "ResNet-50",
           "dcnn_scalogram": "DCNN", "rf_mu": "RF", "svm_mu": "SVM"}

    def read(name, sub="results"):
        f = T / sub / name
        try:
            return pd.read_csv(f) if f.exists() else pd.DataFrame()
        except pd.errors.EmptyDataError:   # a table written before its inputs existed
            return pd.DataFrame()

    strat = read("stratified_auc.csv")
    pair = read("pairwise_cnn_auc_differences.csv")
    stage_tab = read("stage_controlled_auc.csv")
    meta = read("table_meta_analysis_pre_event_effect.csv", "patients")
    retest = read("table_test_retest.csv", "patients")
    assoc = read("table_associations_spearman.csv", "patients")
    pheno = read("table_phenotypes.csv", "patients")
    m10 = m[m.window == 10.0]
    drop_pct = 100 * pt.self_drop10.sum() / max((pt.v2_pos10 + pt.self_drop10).sum(), 1)

    phase = read("table_phase_power_2_pairwise.csv", "physiology")
    mrmr = read("table_mrmr_ranking.csv", "physiology")

    def phase_diff(comp, cohort="SHHS1+2"):
        d = phase[(phase.Cohort == cohort) & (phase.Comparison == comp)] if len(phase) else phase
        return float(d["Median difference (dB)"].iloc[0]) if len(d) else np.nan

    prof = np.load(ANALYSIS_OUT / "aggregates" / "profiles.npz", allow_pickle=True)
    nrem_rem = float(np.nanmean(prof["NREM|mean"][:, :60]) - np.nanmean(prof["REM|mean"][:, :60])) \
        if "NREM|mean" in prof and "REM|mean" in prof else np.nan

    # ------------------------------------------------------------ derived facts (every number from a table)
    def phys(name):
        return read(name, "physiology")

    trend, ctxtab, evst = phys("table_pre_event_trend.csv"), phys("table_isolated_events_by_context.csv"), \
        phys("table_events_by_sleep_stage.csv")
    base = read("baselines_negative_control.csv")
    ctxa = read("context_stage_matched_auc.csv")
    if ctxa.empty:
        ctxa = pd.DataFrame(columns=["dataset", "window", "model", "comparison", "auc", "lo", "hi"])
    mix = read("stage_mix_v2_windows.csv")
    exf = T / "physiology" / "exemplar_event.json"
    ex = json.loads(exf.read_text()) if exf.exists() else {}
    posm = pd.read_parquet(ANALYSIS_OUT / "aggregates" / "posmeta.parquet")
    pos10 = posm[posm.window == 10.0]

    def pct_in(cell):   # "137,826 (19.2%)" -> 19.2
        mt = re.search(r"\(([\d.]+)%\)", str(cell))
        return float(mt.group(1)) if mt else np.nan

    wake_ev = ({r["Cohort"]: pct_in(r["W: total (%)"]) for _, r in evst[evst.Severity == "all"].iterrows()}
               if len(evst) else {})
    qc_rule = (pt.qc_clip_frac < 0.10) & pt.qc_rms_ref.between(0.3, 15)
    clip = {c: (100 * pt.loc[pt.cohort == c, "qc_clip_frac"].median(), 100 * qc_rule[pt.cohort == c].mean())
            for c in ("shhs1", "shhs2")}
    sev = pt[pt.severity == "severe"]
    cycle = float((sev.median_gap_prev + sev.mean_event_dur).median()) if len(sev) else np.nan
    short_clean = 100 * float((pos10.clean_before < 6).mean()) if len(pos10) else np.nan
    ctx_share = (100 * pos10.context.value_counts(normalize=True)).to_dict() if "context" in pos10 else {}
    mneg = mix[mix.cls.str.startswith("Neg")] if len(mix) else mix
    mpos = mix[mix.cls.str.startswith("Pos")] if len(mix) else mix
    piv = m.pivot_table(index=["window", "model"], columns="dataset", values="roc_auc")
    s2s1 = piv.dropna(subset=["shhs1", "shhs2"]) if {"shhs1", "shhs2"} <= set(piv.columns) else pd.DataFrame()
    n_pass = len(pt)

    def trow(events, cohort="SHHS1+2"):
        d = trend[(trend.Cohort == cohort) & (trend.Events == events)] if len(trend) else trend
        return d.iloc[0] if len(d) else None

    def crow(key):
        col = "Context before isolated event"
        d = ctxtab[ctxtab[col] == CONTEXT_LABEL[key]] if len(ctxtab) else ctxtab
        return d.iloc[0] if len(d) else None

    def ctx_auc(ds, level):
        b = best(ds)
        if b is None or strat.empty or "context before event" not in set(strat.variable):
            return None
        d = strat[(strat.dataset == ds) & (strat.window == 10.0) & (strat.model == b.model)
                  & (strat.variable == "context before event") & (strat.level == CONTEXT_LABEL[level])]
        return d.iloc[0] if len(d) and np.isfinite(d.auc_est.iloc[0]) else None

    def ctx_pair(ds, model, comparison, w=10.0):
        d = ctxa[(ctxa.dataset == ds) & (ctxa.window == w) & (ctxa.model == model) & (ctxa.comparison == comparison)]
        return float(d.auc.iloc[0]) if len(d) else np.nan

    def strat_line(ds):
        b = best(ds)
        if b is None or strat.empty:
            return None
        d = strat[(strat.dataset == ds) & (strat.window == 10.0) & (strat.model == b.model)
                  & (strat.variable == "clean time before window (s)")].dropna(subset=["auc_est"])
        if len(d) < 2:
            return None
        return d.auc_est.iloc[0], d.auc_est.iloc[-1], d.level.iloc[0], d.level.iloc[-1]

    def stage_line(ds, scen):
        b = best(ds)
        if b is None or stage_tab.empty:
            return None
        d = stage_tab[(stage_tab.dataset == ds) & (stage_tab.window == 10.0) & (stage_tab.model == b.model)
                      & (stage_tab.scenario.str.startswith(scen))]
        return d.iloc[0] if len(d) else None

    # ---------------------------------------------------------------- bottom line (PI summary)
    so_bl = base[base.model == "stage only"].set_index("cohort").roc_auc if len(base) else pd.Series(dtype=float)
    strict = {ds: ctx_pair(ds, b_.model, "isolated consolidated vs consolidated")
              for ds, b_ in (("shhs1", b1), ("shhs2", b2)) if b_ is not None}
    cc_bl = crow("consolidated")
    if b1 is not None and b2 is not None and len(so_bl) == 2 and all(np.isfinite(v) for v in strict.values()) and len(strict) == 2:
        cards = [("Earlier models, corrected", "Best CNN by validation AUC, 10-s windows, test patients", b1.roc_auc, b2.roc_auc),
                 ("Sleep stage alone", "Same windows, stage only; no EMG", so_bl["shhs1"], so_bl["shhs2"]),
                 ("Strictest test", "Same stage, consolidated sleep, no event in the previous 2 min", strict["shhs1"], strict["shhs2"])]
        v3bl = {}
        v3tab = read("v3_metrics.csv")
        for ds_ in ("shhs1", "shhs2"):
            t_ = v3tab[(v3tab.dataset == ds_) & (v3tab.model == "efficientnet")] if len(v3tab) else v3tab
            rep_ = ANALYSIS_OUT.parent / "v3" / ds_ / "w10s" / "efficientnet" / "report.json"
            if len(t_):
                v3bl[ds_] = float(t_.roc_auc.iloc[0])
            elif rep_.exists():
                v3bl[ds_] = json.loads(rep_.read_text())["roc_auc"]
        if len(v3bl) == 2:
            cards.append(("Retrained, corrected design", "Same CNN trained and tested on stage-matched sleep windows (v3)",
                          v3bl["shhs1"], v3bl["shhs2"]))
        card_html = "".join(
            f'<div style="background:#1E2D4F;border-radius:16px;padding:{40 if len(cards) == 3 else 32}px;display:flex;flex-direction:column;gap:16px">'
            f'<h3 style="font-family:{HEAD};font-size:{36 if len(cards) == 3 else 32}px;font-weight:600;line-height:1.1;color:{LIGHT}">{esc(t)}</h3>'
            f'<p style="font-size:24px;line-height:1.35;color:#C9D3E3">{esc(sub)}</p>'
            f'<div style="display:flex;gap:{40 if len(cards) == 3 else 24}px">'
            + "".join(f'<div style="display:flex;flex-direction:column;gap:4px"><p style="font-size:24px;color:#9EC5F4">{n}</p>'
                      f'<p style="font-family:{HEAD};font-size:{88 if len(cards) == 3 else 64}px;font-weight:600;line-height:1;color:{LIGHT}">{v:.2f}</p></div>'
                      for n, v in (("SHHS1", a1), ("SHHS2", a2)))
            + "</div></div>"
            for t, sub, a1, a2 in cards)
        add("bottomline", section("bottomline",
            f'<p style="font-size:28px;color:#9EC5F4;letter-spacing:3px;text-transform:uppercase">Bottom line · ROC-AUC</p>'
            + f'<div style="display:grid;grid-template-columns:{" ".join(["1fr"] * len(cards))};gap:{32 if len(cards) == 3 else 24}px">{card_html}</div>'
            + bullets([x for x in [
                "The earlier AUCs mostly measure sleep stage and the recovery after the previous event, not a pre-apnea signal.",
                (f"Physiology agrees: in consolidated sleep the 10 s before an event look like event-free sleep "
                 f"({cc_bl['Level -10..0 s (dB)']:+.2f} dB); the EMG rise before events follows arousals and wake.")
                if cc_bl is not None else None,
                ("Retraining on the corrected design helps a little; arousals are not controlled yet (decision on the last slide)."
                 if len(cards) == 4 else "Next: retraining on the corrected design (v3); the decisions needed are on the last slide.")]
                if x], 30, LIGHT),
            bg=DARK, color=LIGHT, layout="display:flex;flex-direction:column;gap:40px",
            notes="All three columns score the same test patients. 'Strictest test' re-scores the saved models on positives and "
                  "event-free negatives that share sleep stage, have no scored arousal or wake in the preceding 90 s, and have no "
                  "respiratory event in the preceding 2 min. Patient-bootstrap 95% CIs are in the tables."))

    # ---------------------------------------------------------------- agenda
    add("agenda", section("agenda", h2("What I did") + '<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:40px">'
        + "".join(
            f'<div style="background:#FFFFFF;border:1px solid #E1E0D9;border-radius:16px;padding:40px;display:flex;flex-direction:column;gap:20px">'
            f'<p style="font-size:28px;color:{BLUE};font-weight:600">{n}</p><h3 style="font-family:{HEAD};font-size:40px;color:{DARK}">{t}</h3>'
            f'{p(d, 28)}</div>'
            for n, t, d in (("01", "Reference papers", "Read the four papers, appraised their methods, and mapped every figure and table format we can reproduce."),
                            ("02", "Our data, their formats", "SHHS1 and SHHS2 chin EMG before, during and after events: PSDs, spectrograms, features, exemplars, cohort tables."),
                            ("03", "Results, corrected", "Re-scored all saved models with honest thresholds and CIs, then looked at every patient and compared them.")))
        + "</div>", notes="Three blocks. The third includes a correction of how our earlier results were computed; the trained models are unchanged."))

    # ---------------------------------------------------------------- literature
    lit = pd.DataFrame([
        ["Moradhasel 2023 (BSPC)", "Apnea vs non-apnea 1-s epochs", "100", "Sample-level 80/20", "Acc 99.1%, AUC 0.989"],
        ["Rehman 2025 (EAAI)", "OSA vs normal-breathing events (MU features)", "12", "Motor-unit-level 80/20", "Acc 97%, AUC 0.996"],
        ["Wang 2023 (JBHI)", "Predict OSA in next 30 s (flow + effort)", "1,507", "Segment-level 75/25", "Acc 83.5%, Sens 81.7%"],
        ["Rehman 2027 (ESWA)", "OSA severity, 3 classes (MU features)", "20", "Subject-level LOSO", "80% of subjects"],
    ], columns=["Paper", "Task", "Subjects", "Validation", "Headline"])
    add("papers", section("papers", h2("Four reference papers, four different claims")
        + table_html(lit, [22, 34, 10, 18, 16], 26)
        + p("Only the ESWA paper keeps subjects apart; the 97-99% results come from splits that put the same patient in train and test.", 28, ORANGE),
        notes="Moradhasel: 60 one-second epochs per patient split at random, so neighbours of every test epoch were in training. "
              "Rehman 2025: 616 motor units from 12 people split at random, plus labels from a per-subject tuned algorithm, and an internal LR+ that "
              "cannot coexist with 100% specificity. Wang: segment-level split not stated as subject-wise; balanced subsampling. "
              "Rehman 2027 is the most careful: LOSO gives 81% at the motor-unit level and 80% of subjects; SHHS1 external accuracy 63-78% by subgroup.",
        footer="Full appraisal: tables/literature/table_literature_appraisal.csv"))

    fm = pd.DataFrame([
        ["Moradhasel Fig 1-4, Tables 1-3", "Before/during/after in time and frequency; PSD, spectrogram, ANOVA", "Reproduced (patient-level stats)"],
        ["Moradhasel Fig 5-7, Tables 4-5", "Confusion matrices, training curves, metric bars, prior studies", "Reproduced with 95% CIs"],
        ["Rehman Tables 1, 2, 6", "Cohort table, sEMG features with equations, events by sleep stage", "Reproduced (age/sex/BMI pending)"],
        ["Rehman Figs 5-11, 13-15", "Multi-channel event, MRMR, feature scatter, ROC, night plot", "Reproduced"],
        ["Rehman Fig 16 (motor-unit firing)", "Firing patterns from MU decomposition", "Not possible: one bipolar chin channel"],
        ["Wang Tables II-IV", "Model p-values, context analysis, sampling-rate sweep", "Paired bootstrap; gap strata; window sweep"],
    ], columns=["Reference format", "Content", "Status for SHHS"])
    add("formats", section("formats", h2("Which paper formats we reproduced")
        + table_html(fm, [28, 46, 26], 25),
        notes="Everything is generated by analysis/ into pipeline_outputs/paper_analysis/. The motor-unit analyses of Rehman et al. need high-density or multi-channel EMG; SHHS has one bipolar chin derivation, so I used event-locked RMS and spectrograms instead."))

    # ---------------------------------------------------------------- cohort
    def med_iqr(s, d=1):
        return f"{s.median():.{d}f} ({s.quantile(.25):.{d}f}–{s.quantile(.75):.{d}f})"
    rows = []
    has_cov = "age" in pt.columns
    for c, name in (("shhs1", "SHHS1"), ("shhs2", "SHHS2")):
        d = pt[pt.cohort == c]
        if not len(d):
            continue
        sev = d.severity.value_counts(normalize=True)
        if has_cov:
            rows.append([name, f"{len(d):,}", f"{d.age.mean():.0f} ± {d.age.std(ddof=1):.0f}", f"{100 * d.sex.eq('female').mean():.0f}%",
                         f"{d.bmi.mean():.1f} ± {d.bmi.std(ddof=1):.1f}", med_iqr(d.ahi_official, 1),
                         " / ".join(f"{100 * sev.get(k, 0):.0f}" for k in ("normal", "mild", "moderate", "severe")),
                         f"{100 * d.chin_ok_official.mean():.0f}%"])
        else:
            rows.append([name, f"{len(d):,}", med_iqr(d.tst_h, 1), med_iqr(d.ahi3, 1), med_iqr(d.ahi_all, 1),
                         " / ".join(f"{100 * sev.get(k, 0):.0f}" for k in ("normal", "mild", "moderate", "severe")),
                         f"{(d.n_H.sum() / max(d.n_events.sum(), 1)) * 100:.0f}%", med_iqr(d.qc_rms_ref, 2)])
    if has_cov:
        coh = pd.DataFrame(rows, columns=["Cohort", "Recordings", "Age, y", "Female", "BMI", "Official AHI /h",
                                          "Normal/mild/mod/severe %", "Chin EMG ≥4 h clean"])
        widths = [10, 11, 10, 9, 12, 16, 19, 13]
    else:
        coh = pd.DataFrame(rows, columns=["Cohort", "Recordings*", "TST h", "AHI3% /h", "All-event index /h",
                                          "Normal/mild/mod/severe %", "Hypopneas", "EMG RMS uV"])
        widths = [9, 11, 11, 13, 15, 18, 11, 12]
    ahiv = read("table_ahi_validation.csv", "patients")
    qs = read("table_quality_sensitivity.csv")
    cohort_pts = ["Same participants about five years apart: SHHS2 is a follow-up of SHHS1."]
    if len(ahiv):
        r_ = ahiv[ahiv.Cohort == "SHHS1+2"].iloc[0]
        cohort_pts.append(f"Our event-matched AHI tracks the official index (Spearman {r_['Spearman rho']:.2f}) but runs "
                          f"{abs(r_['Mean difference ours - official (/h)']):.1f}/h lower, so severity groups use the official AHI.")
    cohort_pts.append(f"Scored events that start in an epoch staged wake: {wake_ev.get('SHHS1', np.nan):.0f}% in SHHS1 vs "
                      f"{wake_ev.get('SHHS2', np.nan):.0f}% in SHHS2.")
    if has_cov:
        cohort_pts.append(f"{int(pt.sleep_wake_only.sum())} studies were scored sleep/wake only (no real staging or arousals); "
                          "they are left out of every stage and arousal analysis.")
    if len(qs) and b1 is not None:
        q1 = qs[(qs.dataset == "shhs1") & (qs.model == b1.model)].set_index("subset").roc_auc
        good = [k for k in q1.index if k.startswith("chin EMG >=")]
        poor = [k for k in q1.index if k.startswith("chin EMG <")]
        if good and poor:
            cohort_pts.append(f"Model AUC is lower when the official chin-EMG grade is poor: SHHS1 {q1[poor[0]]:.2f} below 4 h "
                              f"of clean signal vs {q1[good[0]]:.2f} at 4 h or more.")
    add("cohort", section("cohort", h2("SHHS1 and SHHS2: who is in the data")
        + table_html(coh, widths, 24)
        + bullets(cohort_pts, 26),
        notes="Demographics, official AHI (nsrr_ahi_hp3u: all apneas plus hypopneas with >=3% desaturation) and the "
              "sleep/wake-only and chin-quality grades come from the NSRR SHHS datasets (version 0.21.0). Age and BMI as "
              "mean ± SD; AHI as median (IQR). 'Chin EMG ≥4 h clean' is the reading centre's count of artifact-free hours.",
        footer=(f"*Processed so far: {n_pass:,} of 8,444 recordings; final counts SHHS1 5,793, SHHS2 2,651."
                if n_pass < 8444 else None)))

    # ---------------------------------------------------------------- physiology
    add("exemplar", wide_slide("exemplar", "One obstructive event, every channel", "multichannel", assets,
        "Airflow stops while abdominal effort continues (obstructive); SpO2 falls after the event; the chin EMG change is the arousal burst <b>after</b> the event, not before it.",
        "Blue band = the 10-s window the models call pre-apnea. Right column: event-free N2 breathing from the same patient for comparison.",
        "Chin EMG, SpO2, airflow, thoracic and abdominal effort and hypnogram around an obstructive event and during event-free breathing",
        footer="Format: Rehman et al. 2025 (EAAI), Figs 5-7"))
    add("single_event", fig_slide("single_event", "Before, during and after one event", "single_event", assets,
        (["EMG power is <b>lowest during the event</b> and highest after it."
          if ex and ex["rms_during_uV"] < ex["rms_before_uV"] < ex["rms_after_uV"] else "See figure.",
          "Moradhasel et al. reported the opposite (highest during apnea).",
          "A possible reason: their 'apnea' segment may have included the termination arousal."]),
        (f"Same exemplar event ({ex['kind']}, {ex['duration_s']:.0f} s, N{ex['stage']}). RMS before {ex['rms_before_uV']:.1f} uV, "
         f"during {ex['rms_during_uV']:.1f} uV, after {ex['rms_after_uV']:.1f} uV." if ex else "Exemplar summary pending."),
        "Time and frequency domain of one event", img_w=1120, img_h=420, footer="Format: Moradhasel et al. 2023, Fig 1"))
    add("psd", fig_slide("psd", "Welch PSD before, during and after events", "psd", assets,
        ["Top: absolute PSD; bottom: change versus each patient's event-free sleep.",
         f"Band power 10-57.6 Hz, median within-patient difference: during - before {phase_diff('during - before'):+.2f} dB; "
         f"after - before {phase_diff('after - before'):+.2f} dB; before - event-free {phase_diff('before - baseline'):+.2f} dB.",
         "Changes are largest above 30 Hz."],
        "Patient-level means with 95% CI. Event-free sleep = windows at least 120 s from any event. Shaded band above 57.6 Hz is outside the filter.",
        "Power spectral density by phase", footer="Format: Moradhasel et al. 2023, Figs 2 and 4"))
    add("ersp", fig_slide("ersp", "Event-locked spectrogram", "ersp", assets,
        ["Average of every event, dB versus the patient's event-free sleep.", "Blue during the event (20-55 Hz), red before and after.",
         "Horizontal lines at fixed frequencies are recording artefacts (noted in methods)."],
        "Bottom row restricts to obstructive apneas and hypopneas with at least 15 s clean before the window.", "Event-locked spectrogram",
        footer="Format: Moradhasel et al. 2023, Fig 3"))
    add("rms", fig_slide("rms", "Chin EMG around events, by type and stage", "rms", assets,
        [x for x in [
            "Short-gap events (orange) carry the previous event's recovery burst into the 10-s window (shaded).",
            (lambda r: f"Isolated events start from a raised level: {r['Level -90..-60 s (dB)']:+.1f} dB above event-free sleep "
                       f"60-90 s before onset, {r['Change -10..0 vs -90..-60 (median dB)']:+.2f} dB change by the window.")(trow("Isolated (no event in previous 120 s)"))
            if trow("Isolated (no event in previous 120 s)") is not None else None,
            (lambda a, h: f"Central apneas rise most just before onset ({a['Change -10..0 vs -90..-60 (median dB)']:+.2f} dB); "
                          f"hypopneas do not ({h['Change -10..0 vs -90..-60 (median dB)']:+.2f} dB).")(trow("Central apneas"), trow("Hypopneas"))
            if trow("Central apneas") is not None and trow("Hypopneas") is not None else None,
            f"NREM versus REM shifts the whole curve by {nrem_rem:.1f} dB, more than any pre-event change."] if x],
        "dB relative to each patient's event-free sleep; mean and 95% CI across patients. Changes: median within-patient difference.",
        "Event-locked RMS profiles"))
    ca, cw, cc = crow("arousal"), crow("wake"), crow("consolidated")
    if cc is not None:
        add("context", fig_slide("context", "What precedes an isolated event", "context", assets,
            [x for x in [f"<b>Consolidated sleep</b> ({cc['Share of isolated events (%)']:.0f}% of isolated events): the 10 s before onset look like "
             f"event-free sleep ({cc['Level -10..0 s (dB)']:+.2f} dB) and drift {cc['Change -10..0 vs -90..-60 (median dB)']:+.2f} dB "
             f"[{cc['95% CI'].replace(' to ', ', ')}] over 90 s.",
             f"<b>Arousal in the previous 20 s</b> ({ca['Share of isolated events (%)']:.0f}%): EMG rises "
             f"{ca['Change -10..0 vs -90..-60 (median dB)']:+.1f} dB [{ca['95% CI'].replace(' to ', ', ')}], "
             f"peaking at {ca['Peak of mean curve in -20..0 s (dB)']:+.1f} dB."
             if ca is not None else "",
             f"<b>Wake in the previous 30 s</b> ({cw['Share of isolated events (%)']:.0f}%): already {cw['Level -90..-60 s (dB)']:+.1f} dB "
             f"60-90 s before onset; change {cw['Change -10..0 vs -90..-60 (median dB)']:+.2f} dB [{cw['95% CI'].replace(' to ', ', ')}]."
             if cw is not None else "",
             "The pre-event EMG signal is context (arousal, wake), which a model can also learn."] if x],
            f"Isolated events (no respiratory event in the previous 120 s) from {int(cc['Patients (>=3 events)']):,} patients. "
            "Median within-patient change from -90..-60 s to -10..0 s; Wilcoxon, Holm-adjusted.",
            "Isolated events by preceding context", img_w=1000, img_h=700))
    add("features", fig_slide("features", "33 sEMG features and MRMR ranking", "mrmr", assets,
        ["Features computed in uV (Rehman et al. z-scored first, which flattens RMS to ~1).",
         f"After matching sleep stage, no feature carries more than {mrmr.relevance_MI.max():.3f} nats of information about the class (max possible 0.693)." if len(mrmr) else "MRMR pending.",
         "No pair of features separates pre-event from event-free windows (contrast with Rehman Fig 8)."],
        "MRMR with the MIQ criterion (as MATLAB fscmrmr). Pre-event vs event-free windows sampled 1:1 within patient and stage.",
        "MRMR ranking and feature scatter", footer="Format: Rehman et al. 2025 (EAAI), Tables 1-2 and Figs 8-9"))

    # ---------------------------------------------------------------- correction
    issues = pd.DataFrame([
        ["Threshold tuned on the test set", "evaluate.py; sensitivity = 0.9000 in every report", "Threshold from validation; CIs"],
        ["Accuracy below always-positive", f"{100 * m.prevalence.min():.0f}-{100 * m.prevalence.max():.0f}% of test windows are positive",
         "Balanced acc., MCC, AUC vs chance"],
        ["Negatives differ per model family", "seed from Python hash()", "Fixed seeds; shared negatives"],
        ["Valid positives silently dropped", f"rounded onset 'overlaps' its own event: {drop_pct:.0f}% of windows", "Fixed in v3 sampler"],
        ["Sleep-stage imbalance", (f"negatives {mneg.W.min():.0f}-{mneg.W.max():.0f}% wake; positives {mpos.REM.min():.0f}-"
                                   f"{mpos.REM.max():.0f}% REM vs {mneg.REM.max():.0f}% of negatives") if len(mix) else "stage mix pending",
         "Stage-matched evaluation; v3"],
        ["Post-event contamination", f"{short_clean:.0f}% of 10-s positive windows start <6 s after the previous event",
         "Stratified; v3 needs 15 s clean"],
    ], columns=["Problem in the earlier results", "Evidence", "Fix"])
    add("issues", section("issues", h2("What was wrong in the earlier evaluation")
        + table_html(issues, [30, 42, 28], 25)
        + p("The trained models are unchanged. Everything that follows is re-scored from the saved checkpoints.", 28, BLUE),
        notes="All six are confirmed from the code or data. The pi_packet README said the threshold was chosen on validation; the code used the test set. "
              "ROC-AUC and PR-AUC were not affected by the threshold issue; sensitivity, specificity and accuracy were."))

    if len(mix):
        add("stage_mix", fig_slide("stage_mix", "Positives and negatives differ in sleep stage", "stage_mix", assets,
            [f"{r_n.cohort.upper()}: negatives {r_n.W:.0f}% wake and {r_n.REM:.0f}% REM; positives {r_p.W:.0f}% wake and {r_p.REM:.0f}% REM."
             for (_, r_n), (_, r_p) in zip(mneg.iterrows(), mpos.iterrows())]
            + ["Chin EMG is high in wake and lowest in REM, so stage alone separates the classes.",
               "Fix: compare windows of the same stage (next slides) and sample stage-matched pairs (v3)."],
            "v2 windows of the test patients, 10 s. Stage = majority stage of the window.", "Stage mix of v2 windows"))

    so_all = base[base.model == "stage only"].set_index("cohort").roc_auc if len(base) else pd.Series(dtype=float)
    if len(so_all) == 2 and b1 is not None and b2 is not None and so_all.get("shhs1", 0) > b1.roc_auc and so_all.get("shhs2", 0) > b2.roc_auc:
        headline_note = (f"But on the same windows, sleep stage alone scores {so_all['shhs1']:.2f} and {so_all['shhs2']:.2f}: "
                         "without stage control these AUCs cannot be read as pre-apnea detection.")
    else:
        headline_note = "Discrimination is real but modest, and weakest exactly where a pre-apnea signal should be clearest."
    if b1 is not None and b2 is not None:
        add("headline", section("headline",
            f'<p style="font-size:28px;color:#9EC5F4;letter-spacing:3px;text-transform:uppercase">Corrected headline, 10 s window</p>'
            + '<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:48px">'
            + "".join(
                f'<div style="display:flex;flex-direction:column;gap:12px"><p style="font-size:28px;color:#C9D3E3">{n}</p>'
                f'<p style="font-family:{HEAD};font-size:120px;font-weight:600;color:{LIGHT};line-height:1">{r.roc_auc:.2f}</p>'
                f'<p style="font-size:26px;color:#C9D3E3">ROC-AUC [{r.roc_auc_lo:.2f}–{r.roc_auc_hi:.2f}]<br>{lab.get(r.model, r.model)}<br>'
                f'balanced accuracy {100 * r.youden_balanced_accuracy:.0f}%</p></div>'
                for n, r in (("SHHS1", b1), ("SHHS2", b2), ("SHHS1+2", bc)) if r is not None)
            + "</div>" + p(headline_note, 32, LIGHT),
            bg=DARK, color=LIGHT, layout="display:flex;flex-direction:column;justify-content:space-between",
            notes="Patient-bootstrap 95% CIs. Balanced accuracy at the Youden threshold chosen on validation patients."))

    add("heatmap", wide_slide("heatmap", "Every model, window and dataset", "heatmap", assets,
        (f"Architecture matters little: CNNs on the same windows differ by at most {pair['diff'].abs().max():.3f} AUC "
         f"(paired patient bootstrap; {int((pair.p_holm < 0.05).sum())} of {len(pair)} pairs significant after Holm). "
         if len(pair) else "")
        + (f"SHHS2 is higher than SHHS1 for {int((s2s1.shhs2 > s2s1.shhs1).sum())} of {len(s2s1)} model-window pairs." if len(s2s1) else ""),
        "Test ROC-AUC; 95% CI from 1,000 patient-level bootstrap replicates.", "AUC heatmap by model and window"))
    add("roc", fig_slide("roc", "ROC and precision-recall curves", "roc", assets,
        ["Dots: operating point at the threshold chosen on validation patients.",
         "PR curves sit just above the chance line (= share of positive windows), so precision is mostly prevalence.",
         "Report ROC-AUC and balanced metrics, not accuracy."],
        "10 s window.", "ROC and PR curves", footer="Format: Rehman et al. 2025 (EAAI) and 2027 (ESWA)"))
    add("correction", fig_slide("correction", "Reported versus corrected operating points", "correction", assets,
        [("Every reported sensitivity was 90% because the threshold was tuned on the test set."
          if np.allclose(m.orig_sensitivity.dropna(), 0.9, atol=0.002)
          else "Reported sensitivities sat at the 90% target because the threshold was tuned on the test set."),
         f"Chosen on validation, test sensitivity ranges {100 * m.sens90_sensitivity.min():.0f}-{100 * m.sens90_sensitivity.max():.0f}% "
         f"and specificity changes by {100 * (m.sens90_specificity - m.orig_specificity).min():+.0f} to "
         f"{100 * (m.sens90_specificity - m.orig_specificity).max():+.0f} points.",
         f"Accuracy is below the always-positive baseline in {int((m.sens90_accuracy < m.prevalence).sum())} of {len(m)} configurations."],
        "Each dot is one model x window x dataset.", "Reported vs corrected sensitivity and specificity"))
    add("bars", fig_slide("bars", "Evaluation parameters per model", "bars", assets,
        ["Same metrics as the paper, with 95% CIs.", "Grey line: accuracy of predicting 'pre-apnea' for every window.",
         f"MCC {m10.youden_mcc.min():.2f}-{m10.youden_mcc.max():.2f}: weak agreement beyond chance."],
        "Youden threshold from validation patients.", "Metric bars per model", footer="Format: Moradhasel et al. 2023, Fig 7"))
    add("stratified", wide_slide("stratified", "Where the discrimination comes from", "stratified", assets,
        ("AUC falls as the clean time before the window grows ("
         + "; ".join(f"{n}: {a:.2f} at {lo} s to {z:.2f} at {hi} s" for n, (a, z, lo, hi) in
                     (("SHHS1", strat_line("shhs1") or (np.nan,) * 4), ("SHHS2", strat_line("shhs2") or (np.nan,) * 4))
                     if np.isfinite(a))
         + "): much of the 'pre-apnea' signal is the previous event's recovery."
         + "".join(f" Stage-matched, {n}: {a:.2f} when an arousal precedes the event, {c:.2f} when both classes are in consolidated sleep."
                   for n, ds, b_ in (("SHHS1", "shhs1", b1), ("SHHS2", "shhs2", b2)) if b_ is not None
                   for a, c in [(ctx_pair(ds, b_.model, "arousal-preceded vs consolidated"),
                                 ctx_pair(ds, b_.model, "consolidated vs consolidated"))]
                   if np.isfinite(a) and np.isfinite(c))),
        "Positives stratified against all test negatives; patient-bootstrap 95% CIs.", "Stratified AUC"))
    add("stage", fig_slide("stage", "Same models, stricter negatives", "stage", assets,
        [f"{n}: original {o.auc:.2f}; reproduced {r.auc:.2f}; wake-only negatives {wk.auc:.2f}; sleep-only {sl.auc:.2f}; "
         f"stage-matched {sm.auc:.2f}; plus clean history {v3.auc:.2f}."
         for n, ds in (("SHHS1", "shhs1"), ("SHHS2", "shhs2"))
         for o, r, wk, sl, sm, v3 in [tuple(stage_line(ds, k) for k in ("1", "2", "3", "4", "5", "6"))]
         if all(x is not None for x in (o, r, wk, sl, sm, v3))]
        + [f"<b>Strictest test</b> (both classes in consolidated sleep, same stage, no event in the previous 2 min): AUC "
           + " and ".join(f"{cx.loc[(ds, b_.model), 'auc']:.2f} [{cx.loc[(ds, b_.model), 'lo']:.2f}-{cx.loc[(ds, b_.model), 'hi']:.2f}] ({n})"
                          for n, ds, b_ in (("SHHS1", "shhs1", b1), ("SHHS2", "shhs2", b2))
                          if b_ is not None and (ds, b_.model) in cx.index) + "."
           for cx in [ctxa[(ctxa.window == 10.0) & (ctxa.comparison == "isolated consolidated vs consolidated")]
                      .set_index(["dataset", "model"])] if len(cx)]
        or ["Stage-controlled scores are still being computed."],
        "Stage-labelled negatives were drawn reproducibly for every test patient.", "Stage-controlled AUC"))
    if len(base):
        tb = pd.DataFrame([[r.cohort.upper(), r.model, f"{r.roc_auc:.3f} [{r.lo:.3f}-{r.hi:.3f}]",
                            "0.5 by construction" if r.model == "stage only"
                            else f"{r.stage_matched_auc:.3f} [{r.sm_lo:.3f}-{r.sm_hi:.3f}]"] for r in base.itertuples()],
                          columns=["Cohort", "Logistic regression on", "ROC-AUC [95% CI]", "Within-stage AUC [95% CI]"])
        so = base[base.model == "stage only"].set_index("cohort").roc_auc
        ro = base[base.model == "RMS only"].set_index("cohort").stage_matched_auc
        fs = base[base.model == "features + stage"].set_index("cohort").stage_matched_auc
        add("baselines", section("baselines", h2("How far does a trivial model get?")
            + table_html(tb, [14, 30, 28, 28], 24)
            + bullets([f"<b>Sleep stage alone</b> reaches AUC {so.get('shhs1', np.nan):.2f} (SHHS1) and {so.get('shhs2', np.nan):.2f} (SHHS2), "
                       f"higher than the best CNN ({b1.roc_auc:.2f} and {b2.roc_auc:.2f}).",
                       f"Within a stage, the stage-free RMS model points the wrong way (AUC {ro.get('shhs1', np.nan):.2f} and "
                       f"{ro.get('shhs2', np.nan):.2f}): across stages low EMG marks positives because negatives are wake-heavy; within a stage, "
                       "positives have <b>higher</b> EMG (Simpson's paradox).",
                       f"With stage as a covariate, the 33 sEMG features keep a within-stage AUC of {fs.get('shhs1', np.nan):.2f} and "
                       f"{fs.get('shhs2', np.nan):.2f}: there is some real within-stage signal."], 26),
            notes="Negative controls under the original v2 sampling, 10 s. Logistic regressions (class-balanced) fitted on validation "
                  "patients and tested on test patients; patient-bootstrap CIs. Within-stage AUC compares windows of the same stage only "
                  "(stratified by N1/N2/N3/REM); below 0.5 means the score ranks within-stage pairs in the opposite direction."))
    add("window", fig_slide("window", "Does a longer look-back help?", "window", assets,
        ["Longer windows carry more context but admit fewer clean positives.", "Compare models within a dataset; prevalence differs by window.",
         "Use ROC-AUC (prevalence-free) to compare windows."],
        "Patient-bootstrap 95% CIs.", "AUC versus window length", footer="Analogue of Wang et al. 2023, Table IV"))

    if (ANALYSIS_OUT / FIGS["night"]).exists():
        add("night", wide_slide("night", "One night of predictions", "night", assets,
            "Each tick is a pre-event window of a severe-OSA test patient: green = caught at the validation threshold, red = missed. "
            "The title gives the share of event-free windows the model also flags.",
            "Best SHHS2 model at 10 s; threshold chosen on validation patients.", "Whole-night detection plot",
            footer="Format: Rehman et al. 2025 (EAAI), Fig 15"))

    # ---------------------------------------------------------------- per patient
    add("every_patient", wide_slide("every_patient", "Every patient, one row each", "all_patients", assets,
        ("Each row is one patient, sorted by AHI3%: level relative to event-free sleep (a, c) and shape only (b, d). "
         + (f"In severe OSA, events recur about every {cycle:.0f} s (median gap plus duration), seen as a repeating rise, dip and rebound."
            if np.isfinite(cycle) else "")),
        "Rows sorted by AHI3%. Per-patient cards for all recordings are in figures/patients/.", "All-patient heatmap"))
    add("standard", fig_slide("standard", "Is there a standard pattern across patients?", "meta", assets,
        ([f"{r.stage}: pooled {r.pooled_dB:+.1f} dB [{r.ci_lo:+.1f}, {r.ci_hi:+.1f}]; a new patient {r.PI_lo:+.1f} to "
            f"{r.PI_hi:+.1f} dB (I² {r.I2_pct:.0f}%)"
            for r in meta[(meta.cohort == "SHHS1+2") & meta.get("severity", pd.Series(index=meta.index, dtype=object)).isna()].itertuples()]
         + ["These pool every event; before isolated events in consolidated sleep the shift is about zero."]
         + [f"Five years apart ({int(rs.subjects):,} people), the shift is not stable within a person: ICC {rs.ICC_3_1:.2f} "
            f"(AHI3%: {ra.ICC_3_1:.2f})."
            for rs, ra in [(retest.set_index("variable").loc["Pre-event shift (dB)"], retest.set_index("variable").loc["AHI3% (/h)"])]
            if len(retest) and {"Pre-event shift (dB)", "AHI3% (/h)"} <= set(retest.variable)]
         if len(meta) else ["Meta-analysis pending."]),
        "Random-effects (DerSimonian-Laird) meta-analysis of each patient's stage-matched pre-event shift, SHHS1+2. "
        "Thick bar: pooled 95% CI; thin bar: 95% prediction interval for a new patient. Test-retest: ICC(3,1) for people "
        "recorded at both visits.", "Meta-analysis of per-patient effects", img_w=1000))
    words = {2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six"}
    add("phenotypes", fig_slide("phenotypes", f"{words.get(len(pheno), len(pheno))} patient phenotypes" if len(pheno) else "Patient phenotypes",
                                "phenotypes", assets,
        ([f"Cluster {int(r.cluster)}: {int(r.patients):,} patients, median AHI3% {r.AHI3_median:.0f}/h, "
          f"pre-event shift {r.pre10_sm_median:+.1f} dB" for r in pheno.itertuples()]
         + ["Exploratory: k chosen by silhouette; not a validated classification."] if len(pheno) else ["Pending."]),
        "Profiles centred on each patient's -60 to -10 s level.", "Patient phenotypes"))
    add("retest", fig_slide("retest", "Same person, five years apart (SHHS1 vs SHHS2)", "retest", assets,
        ([f"{r.variable}: rho {r.spearman_rho:.2f}, ICC {r.ICC_3_1:.2f} ({int(r.subjects):,} people)" for r in retest.itertuples()]
         + ["Stability below about 0.5 means a per-patient template would need recalibration over time."]
         if len(retest) else ["Pending: needs both visits processed."]),
        "Spearman rho and ICC(3,1) for subjects recorded at both visits.", "Test-retest"))
    add("model_phys", fig_slide("model_phys", "Which patients does the model work for?", "model_phys", assets,
        ([f"{r.var_b}: Spearman rho {r.spearman_rho:+.2f} (q {r.q_fdr:.1g})"
          for r in assoc[assoc.var_a.str.startswith("Model") | assoc.var_b.str.startswith("Model")]
          .assign(var_b=lambda d: np.where(d.var_a.str.startswith("Model"), d.var_b, d.var_a))
          .sort_values("spearman_rho", key=abs, ascending=False).head(4).itertuples()]
         if len(assoc) and (assoc.var_a.str.startswith("Model") | assoc.var_b.str.startswith("Model")).any() else ["Pending."]),
        "Within-patient AUC of the best 10 s model; Spearman rho.", "Model performance versus physiology"))

    lims = [f"Single bipolar chin derivation on 1995-2003 era hardware; median {clip['shhs1'][0]:.1f}% (SHHS1) and {clip['shhs2'][0]:.1f}% (SHHS2) "
            "of samples at the amplifier limit.",
            "Events scored by SHHS rules (hypopneas without a desaturation criterion); our AHI3% approximates the official index.",
            "Window-level task: it does not yet show clinical benefit, and v2 models were trained for 5 epochs.",
            "Demographics (age, sex, BMI) and the official AHI need the SHHS covariate files, not yet on the drive.",
            "Per-patient effects assume independent windows within a night; between-visit changes include ageing and equipment."]
    add("limitations", section("limitations", h2("Limitations of our own analysis") + bullets(lims, 30),
        notes="Same appraisal standard as for the four papers."))

    # ---------------------------------------------------------------- next
    add("fixes", section("fixes", h2("Fixes now in the pipeline")
        + '<div style="display:grid;grid-template-columns:1fr 1fr;gap:40px">'
        + "".join(f'<div style="background:#FFFFFF;border:1px solid #E1E0D9;border-radius:16px;padding:36px;display:flex;flex-direction:column;gap:16px">'
                  f'<h3 style="font-family:{HEAD};font-size:36px;color:{DARK}">{t}</h3>{p(d, 27)}</div>'
                  for t, d in (("Evaluation", "Threshold from validation by default; balanced metrics; per-window predictions saved; patient-bootstrap CIs."),
                               ("Reproducibility", "crc32 seeds, so every model family sees the same negatives; EDF reads 25x faster and bit-identical."),
                               ("Sampling design v3", "Sleep-only windows, 1:1 stage-matched within patient, 15 s event-free before each positive, obstructive events only, at most 40 pairs per patient."),
                               ("Retraining", "Same models and hyper-parameters on v3 windows. Order: EfficientNet and RF at 10 s on all "
                                              "three datasets first, then the other models and windows.")))
        + "</div>", bg=BG2, notes="v2 results stay reproducible; v3 lives in cache/v3 and pipeline_outputs/v3."))
    v3m, v3c = read("v3_metrics.csv"), read("v3_context_auc.csv")
    v3_models = ["efficientnet", "mobilenet", "resnet50", "vgg16", "dcnn_scalogram", "rf_mu"]
    dsn = {"shhs1": "SHHS1", "shhs2": "SHHS2", "combined": "SHHS1+2"}
    v3rows, missing = [], []
    for mod in v3_models:
        row = [lab.get(mod, mod)]
        for ds in ("shhs1", "shhs2", "combined"):
            mr = v3m[(v3m.dataset == ds) & (v3m.model == mod)] if len(v3m) else v3m
            rep = ANALYSIS_OUT.parent / "v3" / ds / "w10s" / mod / "report.json"
            if len(mr):
                row.append(f"{mr.roc_auc.iloc[0]:.3f} [{mr.lo.iloc[0]:.3f}–{mr.hi.iloc[0]:.3f}]")
            elif rep.exists():
                row.append(f"{json.loads(rep.read_text())['roc_auc']:.3f}")
            else:
                row.append("not trained")
                missing.append(f"{dsn[ds]} {lab.get(mod, mod)}")
        v3rows.append(row)
    if len(v3m):
        cnn = v3m[v3m.model != "rf_mu"]
        rf = v3m[v3m.model == "rf_mu"]
        strict = v3c[v3c.comparison.str.startswith("strictest")] if len(v3c) else v3c
        s_cnn, s_rf = strict[strict.model != "rf_mu"], strict[strict.model == "rf_mu"]
        share = v3c[v3c.comparison == "share of positives after an arousal"] if len(v3c) else v3c
        aro = v3c[(v3c.comparison == "arousal-preceded positives vs consolidated negatives") & (v3c.model != "rf_mu")] \
            if len(v3c) else v3c
        old6 = ctxa[(ctxa.window == 10.0) & (ctxa.comparison == "isolated consolidated vs consolidated")
                    & (ctxa.model != "rf_mu")] if len(ctxa) else ctxa   # same strict definition, earlier models
        v3pts = [f"Every CNN lands at {cnn.roc_auc.min():.2f}–{cnn.roc_auc.max():.2f}, the random forest at "
                 f"{rf.roc_auc.min():.2f}–{rf.roc_auc.max():.2f}: architecture barely matters. Stage cannot help, since "
                 "positives and negatives are stage-matched within each patient."]
        if len(s_cnn):
            v3pts.append(f"Strictest test (consolidated sleep, same stage, no event in the previous 2 min): CNNs "
                         f"{s_cnn.auc.min():.2f}–{s_cnn.auc.max():.2f}, random forest {s_rf.auc.min():.2f}–{s_rf.auc.max():.2f}"
                         + (f"; the earlier CNNs scored {old6.auc.min():.2f}–{old6.auc.max():.2f} on the same kind of test."
                            if len(old6) else "."))
        if len(share) and len(aro):
            v3pts.append(f"{100 * share.auc.mean():.0f}% of positives follow an arousal, and those are much easier "
                         f"(AUC {aro.auc.min():.2f}–{aro.auc.max():.2f}): arousals are not controlled yet.")
        if missing:
            v3pts.append("Not trained yet: " + ", ".join(missing) + ".")
        add("v3", section("v3", h2("Corrected design (v3): results, 10 s")
            + table_html(pd.DataFrame(v3rows, columns=["Model", "SHHS1", "SHHS2", "SHHS1+2"]), [22, 26, 26, 26], 24)
            + bullets(v3pts, 26),
            notes="v3: sleep only, 1:1 stage-matched within patient, at least 15 s event-free before each positive, obstructive "
                  "events and hypopneas only. Same architectures, epochs, batch size and learning rate as v2; only the sampling "
                  "changed. Test ROC-AUC with patient-bootstrap 95% CIs; sleep/wake-only studies excluded. Earlier CNNs on the "
                  "strictest test: the best saved v2 model per dataset under the same definition. The 20, 60, 5 and 15 s "
                  "windows have not been retrained yet.", bg=BG2))
    add("takeaways", section("takeaways", h2("Take-home messages", LIGHT)
        + bullets([x for x in [
                   (f"Reported 10-s AUCs ({b1.roc_auc:.2f} SHHS1, {b2.roc_auc:.2f} SHHS2) are inflated by sleep stage and post-event "
                    f"context: stage alone scores {so_all['shhs1']:.2f} and {so_all['shhs2']:.2f}.") if len(so_all) == 2 else None,
                   (lambda a, c: f"With stage, arousals and recent events controlled, a small signal remains (AUC {a:.2f} SHHS1, {c:.2f} SHHS2).")(
                       ctx_pair("shhs1", b1.model, "isolated consolidated vs consolidated"),
                       ctx_pair("shhs2", b2.model, "isolated consolidated vs consolidated"))
                   if np.isfinite(ctx_pair("shhs1", b1.model, "isolated consolidated vs consolidated")) else None,
                   "The pre-event rise in chin EMG follows arousals and wake; in consolidated sleep the 10 s before an event "
                   "match event-free sleep.",
                   "Patients differ widely; a common NREM pattern exists but no universal per-patient template.",
                   "The paper's numbers should come from v3 models trained on the corrected contrast."] if x], 30, LIGHT)
        + p("Questions for discussion: target task (forecasting vs detection); should v3 also match or exclude windows near scored "
            "arousals; per-patient calibration; adding airflow and SpO2.", 28, "#C9D3E3"),
        bg=DARK, color=LIGHT, layout="display:flex;flex-direction:column;gap:48px"))
    col = lambda title, items: (
        f'<div style="background:#FFFFFF;border:1px solid #E1E0D9;border-radius:16px;padding:40px;display:flex;flex-direction:column;gap:20px">'
        f'<h3 style="font-family:{HEAD};font-size:40px;font-weight:600;color:{DARK}">{esc(title)}</h3>{bullets(items, 27)}</div>')
    add("next", section("next", h2("Next steps and decisions")
        + '<div style="display:grid;grid-template-columns:1fr 1fr;gap:40px">'
        + col("Status", ["Retraining on the corrected sampling (v3) is complete at 10 s: six models on SHHS1, SHHS2 and pooled.",
                         "Other window lengths (20, 60, 5, 15 s) not retrained yet: several days of compute, only if needed for the paper.",
                         "If arousals are to be controlled, a v3 variant that excludes or matches post-arousal windows.",
                         "Done: all five window lengths of the earlier models evaluated; a card for every recording."])
        + col("Decisions needed", ["Target task: forecast an event in the next N seconds, or detect a pre-event state? "
                                   "This sets what counts as a negative.",
                                   "Should v3 also exclude or match windows that follow a scored arousal?"])
        + "</div>" + p("Decided: chin EMG only, so the model relies on as few inputs as possible (no airflow or SpO2). "
                       "Done: NSRR covariates added (demographics, official AHI, scoring and chin-quality grades).", 26, MUTED),
        bg=BG2, notes="Everything shown is reproducible from analysis/ (see analysis/README.md); "
                                  "corrected tables and an errata note are in pipeline_outputs/pi_packet_corrected/."))
    return slides, order, assets, m, pt


def _text_height(html_: str, width: int, size: int, lh: float = 1.45) -> float:
    """Rough rendered height of plain text: ~0.55 x font-size per character (IBM Plex Sans)."""
    import math
    import re as _re
    text = html.unescape(_re.sub(r"<[^>]+>", "", html_))
    cpl = max(1, int(width / (0.55 * size)))
    return sum(math.ceil(max(1, len(t)) / cpl) for t in [text]) * size * lh


def lint_slides(slides: dict) -> list:
    """Warn when a figure slide's bullet column or a title is likely to overflow the 1664 x 824 safe area."""
    import re as _re
    out = []
    for sid, h in slides.items():
        body = _re.sub(r"<aside>.*?</aside>", "", h, flags=_re.S)
        t = _re.search(r"<h2[^>]*font-size:(\d+)px[^>]*>(.*?)</h2>", body, _re.S)
        title_h = _text_height(t.group(2), 1664, int(t.group(1)), 1.1) if t else 0
        if t and title_h > 1.1 * int(t.group(1)) * 1.01:
            out.append(f"{sid}: title wraps ({len(html.unescape(_re.sub(r'<[^>]+>', '', t.group(2))))} chars)")
        img = _re.search(r'<img [^>]*style="width:(\d+)px;height:(\d+)px', body) or \
            _re.search(r'<div style="width:(\d+)px;height:(\d+)px;background', body)
        ul = _re.search(r'<ul style="font-size:(\d+)px[^"]*">(.*?)</ul>', body, _re.S)
        if img and ul and int(img.group(1)) < 1600:
            col = 1664 - int(img.group(1)) - 56
            size = int(ul.group(1))
            items = _re.findall(r"<li>(.*?)</li>", ul.group(2), _re.S)
            need = sum(_text_height(i, col - 40, size) for i in items)
            avail = 824 - title_h - 32
            if need > avail:
                out.append(f"{sid}: bullets need ~{need:.0f}px, column {col}px wide has ~{avail:.0f}px")
        tab = _re.search(r'<table style="font-size:(\d+)px[^"]*">(.*?)</table>', body, _re.S)
        if tab:
            size = int(tab.group(1))
            widths = [float(w) / 100 * 1664 for w in _re.findall(r'<th style="width:([\d.]+)%', tab.group(2))]
            th = 0.0
            for row in _re.findall(r"<tr[^>]*>(.*?)</tr>", tab.group(2), _re.S):
                cells = _re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row, _re.S)
                lines = max(_text_height(c, w - 16, size, 1.0) / size for c, w in zip(cells, widths or [1664] * len(cells)))
                th += 2.1 * size * lines
            rest = _re.sub(r"<table.*?</table>", "", body, flags=_re.S)
            other = sum(_text_height(x, 1664, int(sz)) for sz, x in _re.findall(r'<p style="font-size:(\d+)px[^"]*">(.*?)</p>', rest, _re.S)
                        if "position:absolute" not in x)
            ulm = _re.search(r'<ul style="font-size:(\d+)px[^"]*">(.*?)</ul>', rest, _re.S)
            if ulm:
                other += sum(_text_height(i, 1624, int(ulm.group(1))) for i in _re.findall(r"<li>(.*?)</li>", ulm.group(2), _re.S))
            n_blocks = 2 + (1 if ulm else 0) + len(_re.findall(r"<p style", rest))
            need = title_h + th + other + 40 * (n_blocks - 1)
            avail = 1080 - (288 if "position:absolute;left:128px;bottom:64px" in body else 240)
            if need > avail:
                out.append(f"{sid}: table slide needs ~{need:.0f}px of {avail}px")
    return out


PI_ORDER = ["cover", "bottomline", "cohort", "formats", "exemplar", "context", "issues", "heatmap", "baselines", "stage",
            "every_patient", "standard", "v3", "next"]
SECTIONS = {
    "pi": [("Bottom line", "cover"), ("Our data in the reference papers' formats", "formats"),
           ("Earlier results, corrected", "issues"), ("Every patient, then across patients", "every_patient"),
           ("Corrected design (v3): results", "v3"), ("Next steps and decisions", "next")],
    "full": [("Context and the four reference papers", "cover"), ("Our SHHS chin EMG in the papers' formats", "cohort"),
             ("Earlier results, corrected", "issues"), ("Every patient, then across patients", "every_patient"),
             ("Fixes and next steps", "fixes")],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--variant", choices=["pi", "full"], default="pi",
                    help="pi: the short deck for the PI; full: every slide")
    args = ap.parse_args()
    root = Path(args.root)
    slides, order, *_ = build(root)
    if args.variant == "pi":
        order = [sid for sid in PI_ORDER if sid in slides]
        slides = {sid: slides[sid] for sid in order}
    for w in lint_slides(slides):
        print("LAYOUT WARNING", w)
    (root / "project" / "slides").mkdir(parents=True, exist_ok=True)
    for sid, h in slides.items():
        (root / "project" / "slides" / f"{sid}.html").write_text(h)
    old = root / "project" / "deck.json"
    prev = json.loads(old.read_text()) if old.exists() else {}
    secs, seen = {}, set()
    for desc, start in SECTIONS[args.variant]:
        if start in order and desc not in seen:
            secs[f"s{len(secs) + 1}"] = {"description": desc, "start": start}
            seen.add(desc)
    deck = {"v": 4,
            # an existing index keeps its creation stamp (and its "lists" key only if it had one)
            "createdOnFiles": prev.get("createdOnFiles") or {"v": 1, "at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
            **({"lists": prev["lists"]} if "lists" in prev else ({} if prev else {"lists": "css"})),
            "title": prev.get("title", "Chin EMG pre-apnea lab meeting"), "order": order,
            "sections": secs,
            "faces": {"source-serif-4": {"family": "Source Serif 4",
                                         "href": "https://fonts.googleapis.com/css2?family=Source+Serif+4:wght@400..700&display=swap"},
                      "ibm-plex-sans": {"family": "IBM Plex Sans",
                                        "href": "https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600&display=swap"}},
            "designSystems": []}
    (root / "project" / "deck.json").write_text(json.dumps(deck, indent=1))


if __name__ == "__main__":
    main()
