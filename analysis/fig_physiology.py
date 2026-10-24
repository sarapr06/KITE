"""Chin-EMG data representation in the formats of the four reference papers.

Moradhasel et al. (BSPC 2023)
  Fig 2/4 -> fig_psd_phases        Welch PSD before / during / after vs event-free sleep
  Fig 3   -> fig_ersp              event-locked spectrogram (dB re. baseline)
  Tab 1-3 -> table_phase_*         omnibus test, pairwise differences, normalised power
Rehman et al. (EAAI 2025; ESWA 2027)
  Tab 1/S2 -> table_cohort          cohort characteristics
  Tab 6    -> table_events_by_stage respiratory events by sleep stage
  Tab 2 / Tab 1 -> table_semg_features  features, equations, pre-event vs sleep, by severity
  Fig 9 / Fig 2a -> fig_mrmr       MRMR feature ranking
  Fig 8 / Fig 2b -> fig_feature_scatter
plus fig_event_locked_rms (onset/offset-locked chin-EMG level) for the
pre-apnea framing.

Every inferential statistic uses one value per patient (patients are the
independent units); window-level pooling is used only for description.

Usage::

    python -m analysis.fig_physiology
"""
from __future__ import annotations

import json
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats as ss

from analysis import plotstyle as ps
from analysis.aggregate import AGG
from analysis.common import ANALYSIS_OUT, SLEEP_CODES, STAGE_LABEL
from analysis.semg_features import FEATURES, NAMES as FEAT
from analysis.stats import bh_fdr, holm
from pipeline.utils import get_logger

LOG = get_logger("analysis.fig_physiology")
FIG = ANALYSIS_OUT / "figures" / "physiology"
TAB = ANALYSIS_OUT / "tables" / "physiology"
COHORTS = ("shhs1", "shhs2", "both")
BAND = (10.0, 57.6)


def _cohort_mask(df: pd.DataFrame, cohort: str) -> np.ndarray:
    return np.ones(len(df), bool) if cohort == "both" else (df["cohort"] == cohort).values


def _mean_ci(a: np.ndarray, axis=0):
    a = np.asarray(a, float)
    n = np.sum(np.isfinite(a), axis=axis)
    m = np.nanmean(a, axis=axis)
    se = np.nanstd(a, axis=axis, ddof=1) / np.sqrt(np.maximum(n, 1))
    return m, m - 1.96 * se, m + 1.96 * se, n


def _fmt(m, s, d=2):
    return f"{m:.{d}f} ± {s:.{d}f}"


def _qc_ok(pt: pd.DataFrame) -> np.ndarray:
    """Recordings with usable chin EMG (<10% clipped samples, plausible baseline RMS) and full sleep staging
    (sleep/wake-only studies have every sleep epoch scored N2 and no arousals)."""
    sw = pt["sleep_wake_only"].fillna(False).astype(bool) if "sleep_wake_only" in pt else False
    return ((pt["qc_clip_frac"] < 0.10) & (pt["qc_rms_ref"].between(0.3, 15.0)) & ~sw).values


# --------------------------------------------------------------------------- tables
def table_cohort(pt: pd.DataFrame) -> pd.DataFrame:
    def summ(d: pd.DataFrame) -> Dict[str, str]:
        out = {"Recordings (N)": f"{len(d)}"}
        if "age" in d:   # NSRR covariates (analysis.covariates)
            out["Age (years), mean +/- SD"] = _fmt(d["age"].mean(), d["age"].std(ddof=1), 1)
            fem = d["sex"].eq("female")
            out["Female, n (%)"] = f"{int(fem.sum())} ({100 * fem.mean():.1f}%)"
            out["BMI (kg/m2), mean +/- SD"] = _fmt(d["bmi"].mean(), d["bmi"].std(ddof=1), 1)
            wh = d["race"].eq("white")
            out["Race: white, n (%)"] = f"{int(wh.sum())} ({100 * wh.mean():.1f}%)"
            v = d["ahi_official"].astype(float)
            out["Official AHI, apneas + hypopneas >=3% desaturation (/h)"] = \
                f"{v.median():.1f} ({v.quantile(.25):.1f}-{v.quantile(.75):.1f})"
            out["Chin EMG >=4 h artifact-free (official grade)"] = \
                f"{int(d['chin_ok_official'].sum())} ({100 * d['chin_ok_official'].mean():.1f}%)"
            out["Scored sleep/wake only (excluded from stage analyses)"] = f"{int(d['sleep_wake_only'].sum())}"
        for col, lab, dig in (("tst_h", "Total sleep time (h)", 2), ("se", "Sleep efficiency", 2),
                              ("pct_N1", "N1 (% TST)", 1), ("pct_N2", "N2 (% TST)", 1), ("pct_N3", "N3 (% TST)", 1),
                              ("pct_REM", "REM (% TST)", 1), ("ahi_all", "Respiratory event index, all events (/h)", 1),
                              ("ahi3", "AHI from our event matching, >=3% desaturation (/h)", 1),
                              ("ahi4", "AHI from our event matching, >=4% desaturation (/h)", 1),
                              ("cai", "Central apnea index (/h)", 2), ("arousal_index", "Arousal index (/h)", 1),
                              ("odi3", "ODI >=3% (/h)", 1), ("qc_rms_ref", "Chin EMG event-free sleep RMS (uV)", 2),
                              ("qc_clip_frac", "Chin EMG samples at amplifier limit (%)", 2)):
            v = d[col].astype(float) * (100 if col == "qc_clip_frac" else 1)
            out[lab] = f"{v.median():.{dig}f} ({v.quantile(.25):.{dig}f}-{v.quantile(.75):.{dig}f})"
        for sev in ("normal", "mild", "moderate", "severe"):
            k = int((d["severity"] == sev).sum())
            src = "official AHI" if "severity_official" in d else "AHI3%"
            out[f"Severity {sev} ({src} {'<5' if sev=='normal' else '5-15' if sev=='mild' else '15-30' if sev=='moderate' else '>=30'})"] = f"{k} ({100*k/max(len(d),1):.1f}%)"
        for k, lab in (("n_H", "Hypopneas"), ("n_OA", "Obstructive apneas"), ("n_CA", "Central apneas"), ("n_MA", "Mixed apneas")):
            out[f"{lab}, total"] = f"{int(d[k].sum()):,}"
        out["Usable chin EMG (our QC pass, full staging)"] = f"{int(_qc_ok(d).sum())} ({100*_qc_ok(d).mean():.1f}%)"
        return out
    cols = {}
    for c in COHORTS:
        d = pt[_cohort_mask(pt, c)]
        cols[ps.COHORT_LABEL.get(c, "SHHS1+2 (all recordings)")] = summ(d)
        dt = d[(d["split_own"] == "test")]
        cols[f"{ps.COHORT_LABEL.get(c, 'SHHS1+2')} test split"] = summ(dt) if len(dt) else {}
    tab = pd.DataFrame(cols)
    tab.to_csv(TAB / "table1_cohort_characteristics.csv")
    return tab


def table_events_by_stage(pt: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in COHORTS:
        d = pt[_cohort_mask(pt, c)]
        for sev in ("all", "normal", "mild", "moderate", "severe"):
            dd = d if sev == "all" else d[d["severity"] == sev]
            if not len(dd):
                continue
            tot = dd[[f"events_in_{s}" for s in ("W", "N1", "N2", "N3", "REM")]].sum()
            tot.index = ["W", "N1", "N2", "N3", "REM"]
            row = {"Cohort": ps.COHORT_LABEL.get(c, "SHHS1+2"), "Severity": sev, "Recordings": len(dd)}
            for s in ("W", "N1", "N2", "N3", "REM"):
                per = dd[f"events_in_{s}"]
                row[f"{s}: total (%)"] = f"{int(tot[s]):,} ({100*tot[s]/max(tot.sum(),1):.1f}%)"
                row[f"{s}: per patient median (IQR)"] = f"{per.median():.0f} ({per.quantile(.25):.0f}-{per.quantile(.75):.0f})"
            rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(TAB / "table_events_by_sleep_stage.csv", index=False)
    # Rehman-style per-subject table: 12 random test patients, 4 per severity
    rng = np.random.default_rng(7)
    pick = []
    for sev in ("mild", "moderate", "severe"):
        pool = pt[(pt["severity"] == sev) & (pt["split_own"] == "test")]
        if len(pool):
            pick.append(pool.iloc[rng.choice(len(pool), min(4, len(pool)), replace=False)])
    if pick:
        sub = pd.concat(pick)
        per = pd.DataFrame({
            "Subject": sub["record"], "Severity": sub["severity"], "AHI3%": sub["ahi3"].round(1),
            **{f"Events in {s}": sub[f"events_in_{s}"] for s in ("W", "N1", "N2", "N3", "REM")},
        })
        per.to_csv(TAB / "table_events_by_stage_example_subjects.csv", index=False)
    return tab


def _band_power_db(psd_db: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    m = (freqs >= BAND[0]) & (freqs <= BAND[1])
    lin = 10 ** (psd_db[:, m] / 10)
    return 10 * np.log10(lin.mean(1))


def table_phase_power(psd: Dict, pt: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Moradhasel Tables 1-3 with patients as the unit (not 1-s segments)."""
    freqs = psd["freqs"]
    rec_sets = {k: list(psd[f"{k}|rec"]) for k in ("before", "during", "after", "baseline")}
    common = set.intersection(*(set(v) for v in rec_sets.values()))
    ok_rec = set(pt.loc[_qc_ok(pt), "record"])
    out = {}
    omni, pair, norm = [], [], []
    for c in COHORTS:
        recs = sorted(r for r in common & ok_rec if c == "both" or r.startswith(c))
        if len(recs) < 10:
            continue
        bp = {}
        for k in ("before", "during", "after", "baseline"):
            idx = {r: i for i, r in enumerate(rec_sets[k])}
            bp[k] = _band_power_db(np.stack([psd[f"{k}|db"][idx[r]] for r in recs]), freqs)
        M = np.column_stack([bp[k] for k in ("before", "during", "after", "baseline")])
        # repeated-measures ANOVA (patients x phase) and Friedman
        n, kph = M.shape
        grand = M.mean()
        ss_ph = n * np.sum((M.mean(0) - grand) ** 2)
        ss_sub = kph * np.sum((M.mean(1) - grand) ** 2)
        ss_err = np.sum((M - grand) ** 2) - ss_ph - ss_sub
        F = (ss_ph / (kph - 1)) / (ss_err / ((kph - 1) * (n - 1)))
        pF = ss.f.sf(F, kph - 1, (kph - 1) * (n - 1))
        chi, pfr = ss.friedmanchisquare(*M.T)
        omni.append({"Cohort": ps.COHORT_LABEL.get(c, "SHHS1+2"), "Patients": n,
                     "RM-ANOVA F (df)": f"{F:.1f} ({kph-1}, {(kph-1)*(n-1)})", "RM-ANOVA p": pF,
                     "Friedman chi2": round(chi, 1), "Friedman p": pfr,
                     "partial eta^2": round(ss_ph / (ss_ph + ss_err), 3)})
        comps = [("during", "before"), ("during", "after"), ("before", "baseline"),
                 ("during", "baseline"), ("after", "baseline"), ("after", "before")]
        ps_raw, rows = [], []
        for a, b in comps:
            d = bp[a] - bp[b]
            w = ss.wilcoxon(d)
            rng = np.random.default_rng(0)
            boots = [np.median(d[rng.integers(0, n, n)]) for _ in range(2000)]
            dz = d.mean() / d.std(ddof=1)
            ps_raw.append(w.pvalue)
            rows.append({"Cohort": ps.COHORT_LABEL.get(c, "SHHS1+2"), "Comparison": f"{a} - {b}",
                         "Median difference (dB)": round(float(np.median(d)), 3),
                         "95% CI": f"{np.quantile(boots, .025):.3f} to {np.quantile(boots, .975):.3f}",
                         "Mean difference (dB)": round(float(d.mean()), 3), "Cohen's dz": round(float(dz), 3),
                         "Wilcoxon p": w.pvalue, "Patients": n})
        for r, p_adj in zip(rows, holm(ps_raw)):
            r["Holm-adjusted p"] = p_adj
        pair.extend(rows)
        lin = {k: 10 ** (bp[k] / 10) for k in bp}
        share = np.column_stack([lin["before"], lin["during"], lin["after"]])
        share = share / share.sum(1, keepdims=True)
        for j, k in enumerate(("before", "during", "after")):
            rel = 10 ** ((bp[k] - bp["baseline"]) / 10)
            norm.append({"Cohort": ps.COHORT_LABEL.get(c, "SHHS1+2"), "Period": k,
                         "Normalised mean power (share of before+during+after)": _fmt(share[:, j].mean(), share[:, j].std(ddof=1), 4),
                         "Power relative to event-free sleep (ratio)": f"{np.median(rel):.3f} ({np.quantile(rel,.25):.3f}-{np.quantile(rel,.75):.3f})",
                         "Band power (dB re 1 uV^2/Hz)": _fmt(bp[k].mean(), bp[k].std(ddof=1))})
        norm.append({"Cohort": ps.COHORT_LABEL.get(c, "SHHS1+2"), "Period": "event-free sleep",
                     "Normalised mean power (share of before+during+after)": "-",
                     "Power relative to event-free sleep (ratio)": "1 (reference)",
                     "Band power (dB re 1 uV^2/Hz)": _fmt(bp["baseline"].mean(), bp["baseline"].std(ddof=1))})
    out["omnibus"] = pd.DataFrame(omni)
    out["pairwise"] = pd.DataFrame(pair)
    out["normalised"] = pd.DataFrame(norm)
    out["omnibus"].to_csv(TAB / "table_phase_power_1_omnibus.csv", index=False)
    out["pairwise"].to_csv(TAB / "table_phase_power_2_pairwise.csv", index=False)
    out["normalised"].to_csv(TAB / "table_phase_power_3_normalised.csv", index=False)
    return out


def _stage_matched_feature_diff(win: pd.DataFrame) -> pd.DataFrame:
    """Per patient x feature: pre-event minus event-free sleep, matched within stage."""
    w = win[np.isin(win["stage"], SLEEP_CODES)]
    rows = []
    for rec, d in w.groupby("record"):
        pos, neg = d[d.label == 1], d[d.label == 0]
        num = np.zeros(len(FEAT))
        den = 0
        pre_acc = np.zeros(len(FEAT))
        base_acc = np.zeros(len(FEAT))
        for s, dp in pos.groupby("stage"):
            dn = neg[neg.stage == s]
            if len(dp) >= 2 and len(dn) >= 2:
                a, b = dp[FEAT].median().values, dn[FEAT].median().values
                num += len(dp) * (a - b)
                pre_acc += len(dp) * a
                base_acc += len(dp) * b
                den += len(dp)
        if den:
            rows.append({"record": rec, "cohort": d["cohort"].iloc[0], "severity": d["severity"].iloc[0],
                         "n": den, **{f"d_{f}": v for f, v in zip(FEAT, num / den)},
                         **{f"pre_{f}": v for f, v in zip(FEAT, pre_acc / den)},
                         **{f"base_{f}": v for f, v in zip(FEAT, base_acc / den)}})
    return pd.DataFrame(rows)


def table_semg_features(win: pd.DataFrame) -> pd.DataFrame:
    dd = _stage_matched_feature_diff(win)
    rows = []
    for c in COHORTS:
        d = dd[_cohort_mask(dd, c)] if len(dd) else dd
        if len(d) < 10:
            continue
        pvals = []
        for abbr, name, eq in FEATURES:
            diff = d[f"d_{abbr}"].values
            diff = diff[np.isfinite(diff)]
            p = ss.wilcoxon(diff).pvalue if diff.size >= 10 and np.any(diff != 0) else np.nan
            pvals.append(p)
            row = {"Cohort": ps.COHORT_LABEL.get(c, "SHHS1+2"), "Feature": name, "Abbr.": abbr, "Equation": eq,
                   "Pre-event (mean ± SD)": _fmt(d[f"pre_{abbr}"].mean(), d[f"pre_{abbr}"].std(), 3),
                   "Event-free sleep, stage-matched (mean ± SD)": _fmt(d[f"base_{abbr}"].mean(), d[f"base_{abbr}"].std(), 3),
                   "Paired difference, median": round(float(np.median(diff)), 4) if diff.size else np.nan,
                   "Cohen's dz": round(float(diff.mean() / diff.std(ddof=1)), 3) if diff.size > 2 else np.nan,
                   "Wilcoxon p": p, "Patients": int(diff.size)}
            for sev in ("mild", "moderate", "severe"):
                s = d[d.severity == sev][f"pre_{abbr}"]
                row[f"Pre-event, {sev} OSA"] = _fmt(s.mean(), s.std(), 3) if len(s) > 2 else "-"
            rows.append(row)
        q = bh_fdr(np.nan_to_num(np.array(pvals, float), nan=1.0))
        for r, qq in zip(rows[-len(FEATURES):], q):
            r["FDR q"] = qq
    tab = pd.DataFrame(rows)
    tab.to_csv(TAB / "table_semg_features.csv", index=False)
    return tab


# --------------------------------------------------------------------------- MRMR
def _discretize(x: np.ndarray, bins: int = 10) -> np.ndarray:
    q = np.unique(np.nanquantile(x, np.linspace(0, 1, bins + 1)[1:-1]))
    return np.digitize(x, q)


def _mi(a: np.ndarray, b: np.ndarray) -> float:
    ca = np.unique(a, return_inverse=True)[1]
    cb = np.unique(b, return_inverse=True)[1]
    joint = np.zeros((ca.max() + 1, cb.max() + 1))
    np.add.at(joint, (ca, cb), 1)
    joint /= joint.sum()
    pa, pb = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nz = joint > 0
    return float(np.sum(joint[nz] * np.log(joint[nz] / (pa @ pb)[nz])))


def mrmr_rank(X: np.ndarray, y: np.ndarray, names: List[str]) -> pd.DataFrame:
    """MRMR with the MIQ criterion (relevance / mean redundancy), as in MATLAB's
    fscmrmr used by Rehman et al.; features discretised into deciles."""
    D = np.column_stack([_discretize(X[:, j]) for j in range(X.shape[1])])
    rel = np.array([_mi(D[:, j], y) for j in range(D.shape[1])])
    sel, score = [], []
    remaining = list(range(D.shape[1]))
    red_cache = {}
    while remaining:
        best, best_s = None, -np.inf
        for j in remaining:
            red = np.mean([red_cache.setdefault((min(j, k), max(j, k)), _mi(D[:, j], D[:, k])) for k in sel]) if sel else 1.0
            s = rel[j] / max(red, 1e-12)
            if s > best_s:
                best, best_s = j, s
        sel.append(best)
        score.append(best_s)
        remaining.remove(best)
    return pd.DataFrame({"rank": np.arange(1, len(sel) + 1), "feature": [names[j] for j in sel],
                         "mrmr_score": score, "relevance_MI": rel[sel]})


def _stage_matched_sample(w: pd.DataFrame, rng) -> pd.DataFrame:
    """Within each record and stage, keep equal numbers of pre-event and event-free windows."""
    out = []
    w = w[np.isin(w["stage"], SLEEP_CODES)]
    for (rec, s), d in w.groupby(["record", "stage"]):
        p, n = d[d.label == 1], d[d.label == 0]
        k = min(len(p), len(n))
        if k:
            out.append(p.sample(k, random_state=int(rng.integers(1e9))))
            out.append(n.sample(k, random_state=int(rng.integers(1e9))))
    return pd.concat(out, ignore_index=True) if out else w.iloc[:0]


def _axes_robust(ax, d: pd.DataFrame, f1: str, f2: str) -> None:
    """Axis limits at the 1st-99th percentiles; log scale for positive, skewed features."""
    for f, setlim, setscale, setlab in ((f1, ax.set_xlim, ax.set_xscale, ax.set_xlabel),
                                        (f2, ax.set_ylim, ax.set_yscale, ax.set_ylabel)):
        v = d[f].values
        lo, hi = np.nanquantile(v, [0.01, 0.99])
        if lo > 0 and hi / lo > 30:
            setscale("log")
            setlim(lo / 1.2, hi * 1.2)
        else:
            pad = 0.05 * (hi - lo)
            setlim(lo - pad, hi + pad)
        setlab(dict((a, n) for a, n, _ in FEATURES).get(f, f) + f" ({f})")


def fig_mrmr_and_scatter(win: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    train = win[(win["split_own"] == "train")] if (win["split_own"] == "train").sum() > 1000 else win
    sm = _stage_matched_sample(train, rng)
    if len(sm) < 200:
        return pd.DataFrame()
    X = sm[FEAT].values.astype(float)
    X[:, FEAT.index("TTP")] = np.log10(np.maximum(X[:, FEAT.index("TTP")], 1e-12))
    rank = mrmr_rank(X, sm["label"].values, FEAT)
    rank.to_csv(TAB / "table_mrmr_ranking.csv", index=False)
    fig, axes = ps.plt.subplots(1, 3, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    ax = axes[0]
    top = rank.head(15).iloc[::-1]
    ax.barh([f"{r}. {f}" for r, f in zip(top["rank"], top["feature"])], top["relevance_MI"] * 1000, color=ps.CAT[0], height=0.6)
    ax.set_xlabel("Mutual information with class (millinats)")
    ax.set_title("MRMR (MIQ) ranking", loc="left")
    ax.grid(axis="y", visible=False)
    ps.panel_label(ax, "a", x=-0.45)
    f1, f2 = rank["feature"].iloc[0], rank["feature"].iloc[1]
    samp = sm.groupby("label", group_keys=False).apply(lambda d: d.sample(min(len(d), 2500), random_state=1))
    ax = axes[1]
    for lab, col, name in ((0, ps.CAT[0], "Event-free sleep"), (1, ps.CAT[1], "Pre-event (10 s)")):
        d = samp[samp.label == lab]
        ax.scatter(d[f1], d[f2], s=4, color=col, alpha=0.35, lw=0, label=name)
    _axes_robust(ax, samp, f1, f2)
    ax.legend(markerscale=3, loc="upper right")
    ax.set_title("Top-2 features by class", loc="left")
    ps.panel_label(ax, "b")
    ax = axes[2]
    pre = samp[samp.label == 1]
    for sev, col in (("mild", ps.CAT[0]), ("moderate", ps.CAT[1]), ("severe", ps.CAT[2])):
        d = pre[pre.severity == sev]
        ax.scatter(d[f1], d[f2], s=4, color=col, alpha=0.4, lw=0, label=f"{sev.capitalize()} OSA")
    _axes_robust(ax, samp, f1, f2)
    ax.legend(markerscale=3, loc="upper right")
    ax.set_title("Pre-event windows by severity", loc="left")
    ps.panel_label(ax, "c")
    fig.tight_layout()
    ps.save(fig, FIG / "fig_mrmr_feature_scatter")
    return rank


# --------------------------------------------------------------------------- figures
def fig_psd_phases(psd: Dict, pt: pd.DataFrame) -> None:
    freqs = psd["freqs"]
    fm = (freqs >= 5) & (freqs <= 60)
    ok = set(pt.loc[_qc_ok(pt), "record"])
    fig, axes = ps.plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True)
    for j, c in enumerate(COHORTS):
        base_idx = {r: i for i, r in enumerate(psd["baseline|rec"])}
        for k, lab in (("baseline", "Event-free sleep"), ("before", "Before (10 s)"), ("during", "During"),
                       ("after", "After (10 s)")):
            recs = [r for r in psd[f"{k}|rec"] if (c == "both" or r.startswith(c)) and r in ok and r in base_idx]
            if len(recs) < 5:
                continue
            idx = {r: i for i, r in enumerate(psd[f"{k}|rec"])}
            A = np.stack([psd[f"{k}|db"][idx[r]] for r in recs])
            Bb = np.stack([psd["baseline|db"][base_idx[r]] for r in recs])
            m, lo, hi, n = _mean_ci(A)
            ps.band(axes[0, j], freqs[fm], m[fm], lo[fm], hi[fm], ps.PHASE_COLORS[k], lab)
            if k != "baseline":
                m2, lo2, hi2, _ = _mean_ci(A - Bb)
                ps.band(axes[1, j], freqs[fm], m2[fm], lo2[fm], hi2[fm], ps.PHASE_COLORS[k], lab)
        nrec = len([r for r in psd["baseline|rec"] if (c == "both" or r.startswith(c)) and r in ok])
        axes[0, j].set_title(f"{ps.COHORT_LABEL.get(c, 'SHHS1+2')} (n = {nrec:,})", loc="left")
        axes[1, j].axhline(0, color=ps.AXIS, lw=0.8)
        axes[1, j].set_xlabel("Frequency (Hz)")
        for a in axes[:, j]:
            a.axvspan(57.6, 60, color=ps.NEUTRAL, lw=0)
    axes[0, 0].set_ylabel("PSD (dB re 1 uV$^2$/Hz)")
    axes[1, 0].set_ylabel("Change vs event-free sleep (dB)")
    axes[0, 0].legend(loc="lower center")
    for a, l in zip(axes.flat, "abcdef"):
        ps.panel_label(a, l)
    fig.tight_layout()
    ps.save(fig, FIG / "fig_psd_before_during_after")


def fig_ersp(ersp) -> None:
    keys = list(ersp["keys"])
    freqs, times = ersp["freqs"], ersp["times"]
    fm = (freqs >= 10) & (freqs <= 57.6)
    fig, axes = ps.plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True, sharey=True)
    vmax = 3.0
    im = None
    for i, sub in enumerate(("all", "v3like")):
        for j, c in enumerate(COHORTS):
            key = f"{c}|{sub}|all"
            ax = axes[i, j]
            if key not in keys:
                ax.set_visible(False)
                continue
            k = keys.index(key)
            mean = ersp["sums"][k] / ersp["ns"][k]
            im = ax.pcolormesh(times, freqs[fm], mean[fm], cmap=ps.DIV, vmin=-vmax, vmax=vmax, shading="auto", rasterized=True)
            ax.axvline(0, color=ps.INK, lw=0.8)
            ax.grid(False)
            ttl = "all events" if sub == "all" else "OA/H, >=15 s clean"
            ax.set_title(f"{ps.COHORT_LABEL.get(c, 'SHHS1+2')}, {ttl} (n={ersp['ns'][k]:,})", loc="left", fontsize=7)
            if i == 1:
                ax.set_xlabel("Time from event onset (s)")
            if j == 0:
                ax.set_ylabel("Frequency (Hz)")
    for a, l in zip(axes.flat, "abcdef"):
        ps.panel_label(a, l)
    if im is not None:
        cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
        cb.set_label("Power change vs event-free sleep (dB)")
    ps.save(fig, FIG / "fig_event_locked_spectrogram")


def table_pre_event_trend(prof, pt: pd.DataFrame) -> pd.DataFrame:
    """Is there a ramp before the event, or an elevated state?

    Per patient, the onset-locked RMS profile (dB re event-free sleep) is averaged
    over three periods: -90..-60 s, -40..-20 s and -10..0 s (the model window).
    The within-patient change (-10..0) - (-90..-60) is tested with Wilcoxon
    signed-rank (Holm within cohort); median and bootstrap 95% CI (B=2000).
    For isolated events (no event in the previous 120 s) the -90..-60 s period
    is free of the previous event's recovery, so it is the cleanest test.
    """
    t_on = np.arange(-90, 60) + 0.5
    ok = set(pt.loc[_qc_ok(pt), "record"])
    seg = lambda M, a, b: np.nanmean(M[:, (t_on >= a) & (t_on < b)], 1)
    subsets = [("isolated", "Isolated (no event in previous 120 s)"), ("v3like", ">=15 s event-free before window"),
               ("short_gap", "<15 s after previous event"), ("OA", "Obstructive apneas"), ("H", "Hypopneas"),
               ("CA", "Central apneas"), ("NREM", "Events in NREM"), ("REM", "Events in REM")]
    rows = []
    for c in COHORTS:
        block, praw = [], []
        for sub, lab in subsets:
            key = f"{sub}|mean"
            if key not in prof:
                continue
            recs = prof[f"{sub}|rec"]
            m = np.array([(c == "both" or r.startswith(c)) and r in ok for r in recs])
            M = prof[key][m]
            early, mid, late = seg(M, -90, -60), seg(M, -40, -20), seg(M, -10, 0)
            d = late - early
            keep = np.isfinite(d)
            d, early, mid, late = d[keep], early[keep], mid[keep], late[keep]
            if d.size < 20:
                continue
            rng = np.random.default_rng(0)
            boots = [np.median(d[rng.integers(0, d.size, d.size)]) for _ in range(2000)]
            pval = ss.wilcoxon(d).pvalue
            praw.append(pval)
            block.append({"Cohort": ps.COHORT_LABEL.get(c, "SHHS1+2"), "Events": lab, "Patients": int(d.size),
                          "Level -90..-60 s (dB)": round(float(np.median(early)), 2),
                          "Level -40..-20 s (dB)": round(float(np.median(mid)), 2),
                          "Level -10..0 s (dB)": round(float(np.median(late)), 2),
                          "Change -10..0 vs -90..-60 (median dB)": round(float(np.median(d)), 2),
                          "95% CI": f"{np.quantile(boots, .025):.2f} to {np.quantile(boots, .975):.2f}",
                          "IQR": f"{np.quantile(d, .25):.2f} to {np.quantile(d, .75):.2f}",
                          "Patients rising (%)": round(100 * float(np.mean(d > 0)), 1),
                          "Wilcoxon p": pval})
        for r, q in zip(block, holm(praw)):
            r["Holm-adjusted p"] = q
        rows.extend(block)
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "table_pre_event_trend.csv", index=False)
    return df


def fig_event_locked_rms(prof, pt: pd.DataFrame) -> None:
    t_on = np.arange(-90, 60) + 0.5
    t_end = np.arange(-30, 60) + 0.5
    ok = set(pt.loc[_qc_ok(pt), "record"])
    fig, axes = ps.plt.subplots(2, 3, figsize=(7.2, 4.6))

    def curves(ax, subsets, cohort, end=False, counts=True):
        ns = []
        for sub, col, lab in subsets:
            key = f"{sub}|{'end' if end else 'mean'}"
            if key not in prof:
                continue
            recs = prof[f"{sub}|rec"]
            m = np.array([(cohort == "both" or r.startswith(cohort)) and r in ok for r in recs])
            if m.sum() < 5:
                continue
            mean, lo, hi, n = _mean_ci(prof[key][m])
            ps.band(ax, t_end if end else t_on, mean, lo, hi, col, f"{lab} (n={m.sum():,})" if counts else lab)
            ns.append(int(m.sum()))
        ax.axvline(0, color=ps.INK, lw=0.8)
        ax.axhline(0, color=ps.AXIS, lw=0.8)
        return ns

    gap_sets = [("v3like", ps.CAT[0], ">=15 s event-free before"), ("short_gap", ps.CAT[1], "<15 s after previous event"),
                ("isolated", ps.CAT[2], "isolated (no event in previous 120 s)")]
    span = lambda ns: f"{min(ns):,}" if min(ns) == max(ns) else f"{min(ns):,}-{max(ns):,}"
    npts = []
    for j, c in enumerate(COHORTS):
        ns = curves(axes[0, j], gap_sets, c, counts=False)
        npts.append(f"{ps.COHORT_LABEL.get(c, 'SHHS1+2')} {span(ns)}")
        axes[0, j].set_title(f"{ps.COHORT_LABEL.get(c, 'SHHS1+2')}, onset-locked", loc="left")
        axes[0, j].set_xlabel("Time from event onset (s)")
    curves(axes[1, 0], [("OA", ps.CAT[0], "OA"), ("H", ps.CAT[1], "Hypopnea"), ("CA", ps.CAT[2], "CA")], "both")
    axes[1, 0].set_title("By event type (SHHS1+2)", loc="left")
    axes[1, 0].set_xlabel("Time from event onset (s)")
    curves(axes[1, 1], [("NREM", ps.CAT[0], "NREM"), ("REM", ps.CAT[1], "REM")], "both")
    axes[1, 1].set_title("By sleep stage (SHHS1+2)", loc="left")
    axes[1, 1].set_xlabel("Time from event onset (s)")
    curves(axes[1, 2], gap_sets, "both", end=True, counts=False)
    axes[1, 2].set_title("Offset-locked (SHHS1+2)", loc="left")
    axes[1, 2].set_xlabel("Time from event end (s)")
    for a in axes[:, 0]:
        a.set_ylabel("Chin EMG RMS (dB)")
    for a in list(axes[0]) + [axes[1, 0], axes[1, 1]]:
        a.axvspan(-10, 0, color=ps.CAT[0], alpha=0.07, lw=0)   # the 10-s window the models see
    # one legend for the three event-history groups (panels a-c, f), outside the plots
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=6, bbox_to_anchor=(0.5, 1.0), frameon=False)
    lo_, hi_ = axes[1, 0].get_ylim()
    axes[1, 0].set_ylim(lo_, hi_ + 0.35 * (hi_ - lo_))   # headroom so the legend clears the central-apnea peak
    axes[1, 0].legend(loc="upper left", fontsize=5.5)
    axes[1, 1].legend(loc="center left", fontsize=5.5)
    for a, l in zip(axes.flat, "abcdef"):
        ps.panel_label(a, l)
    fig.text(0.01, 0.0, "Shaded: the 10-s pre-event window used by the models. dB relative to each patient's "
             "event-free sleep; mean and 95% CI across patients.\nOA obstructive, CA central apnea. Patients per curve: "
             + "; ".join(npts) + ".", fontsize=5.5, color=ps.INK2)
    fig.tight_layout(rect=(0, 0.035, 1, 0.96))
    ps.save(fig, FIG / "fig_event_locked_rms")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    pt = pd.read_parquet(AGG / "patients.parquet")
    win = pd.read_parquet(AGG / "window_features.parquet")
    psd = dict(np.load(AGG / "psd.npz", allow_pickle=True))
    prof = dict(np.load(AGG / "profiles.npz", allow_pickle=True))
    LOG.info("%d recordings (%s)", len(pt), pt.cohort.value_counts().to_dict())
    table_cohort(pt)
    table_events_by_stage(pt)
    table_phase_power(psd, pt)
    table_semg_features(win)
    fig_mrmr_and_scatter(win)
    fig_psd_phases(psd, pt)
    if (AGG / "ersp_sums.npz").exists():
        fig_ersp(dict(np.load(AGG / "ersp_sums.npz", allow_pickle=True)))
    fig_event_locked_rms(prof, pt)
    table_pre_event_trend(prof, pt)
    LOG.info("figures -> %s ; tables -> %s", FIG, TAB)


if __name__ == "__main__":
    main()
