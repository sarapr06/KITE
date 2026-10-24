"""Every patient represented, then compared across patients.

Per patient (one PNG per recording, figures/patients/<cohort>/<severity>/):
  night overview (hypnogram + respiratory events, chin-EMG trend), event-locked
  RMS profile, event raster, PSD before/during/after vs event-free sleep,
  event-locked spectrogram, stage-matched pre-event vs event-free levels, and
  a summary (AHI, QC, the patient's own model AUC when in a test set).

Across patients:
  fig_all_patients_heatmap   every patient's event-locked profile, sorted by AHI
  small_multiples_<cohort>.pdf  per-patient mini-profiles, 100 per page
  table_meta_analysis        random-effects (DerSimonian-Laird) pooling of the
                             per-patient stage-matched pre-event effect: is there
                             a common effect, how large is between-patient
                             heterogeneity (tau, I^2), 95% prediction interval
  fig_phenotypes             k-means clusters of patient profiles (exploratory)
  table_associations         Spearman correlations of per-patient features
  fig_test_retest            SHHS1 vs SHHS2 for subjects recorded at both visits
  fig_model_vs_physiology    per-patient model AUC vs the patient's physiology

Usage::

    python -m analysis.fig_patients --cards test   # cards for test-set patients
    python -m analysis.fig_patients --cards all
    python -m analysis.fig_patients --summary      # cross-patient analyses only
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.gridspec import GridSpec
from scipy import stats as ss

from analysis import plotstyle as ps
from analysis.aggregate import AGG
from analysis.common import best_by_validation, ANALYSIS_OUT, PASS_DIR, REM, SLEEP_CODES, STAGE_LABEL, load_pickle, window_stage
from analysis.stats import bh_fdr
from pipeline.utils import get_logger, subject_key

LOG = get_logger("analysis.fig_patients")
FIG = ANALYSIS_OUT / "figures" / "patients"
TAB = ANALYSIS_OUT / "tables" / "patients"
HYP_Y = {0: 4, 5: 3, 1: 2, 2: 1, 3: 0}          # W, REM, N1, N2, N3 from top
KIND_COLOR = {"OA": ps.CAT[1], "H": ps.CAT[0], "CA": ps.CAT[2], "MA": ps.CAT[4]}


def _qc_flag(pt_row) -> str:
    flags = []
    if pt_row.get("qc_clip_frac", 0) >= 0.10:
        flags.append(f"clipping {100*pt_row['qc_clip_frac']:.0f}%")
    if not (0.3 <= pt_row.get("qc_rms_ref", 1) <= 15):
        flags.append(f"baseline RMS {pt_row['qc_rms_ref']:.1f} uV")
    return ", ".join(flags) if flags else "pass"


def patient_card(rec: dict, pt_row: dict, model_auc: str, out: Path) -> None:
    hyp, rms1, ev = rec["hyp"], rec["rms1"].astype(float), rec["events"]
    ref = rec["qc"]["rms_ref"]
    fig = ps.plt.figure(figsize=(7.5, 6.4))
    gs = GridSpec(4, 3, figure=fig, height_ratios=[0.8, 0.9, 1.5, 1.5], hspace=0.75, wspace=0.38)
    # --- night overview: hypnogram + events
    ax0 = fig.add_subplot(gs[0, :])
    t_ep = np.arange(hyp.size) * 30 / 3600
    y = np.array([HYP_Y.get(int(c), np.nan) for c in hyp], float)
    ax0.step(t_ep, y, where="post", color=ps.INK2, lw=0.8)
    for k, col in KIND_COLOR.items():
        m = ev["kind"] == k
        if m.any():
            ax0.vlines(ev["onset"][m] / 3600, 4.4, 5.2, color=col, lw=0.6, label=k)
    ax0.set_yticks([0, 1, 2, 3, 4], ["N3", "N2", "N1", "REM", "W"], fontsize=6)
    ax0.set_ylim(-0.5, 5.4)
    ax0.set_xlim(0, max(t_ep[-1] if t_ep.size else 1, 1))
    ax0.legend(ncol=4, fontsize=5.5, loc="upper right", bbox_to_anchor=(1.0, 1.55))
    ax0.set_title("Hypnogram and scored respiratory events", loc="left", fontsize=7.5)
    ax0.grid(False)
    # --- chin EMG trend
    ax1 = fig.add_subplot(gs[1, :], sharex=ax0)
    db = 20 * np.log10(np.maximum(rms1, 1e-6) / ref)
    k = 30
    if db.size > k:
        sm = pd.Series(db).rolling(k, center=True, min_periods=5).median().values
    else:
        sm = db
    ax1.plot(np.arange(db.size) / 3600, sm, color=ps.CAT[0], lw=0.6)
    ax1.axhline(0, color=ps.AXIS, lw=0.8)
    ax1.set_ylabel("RMS (dB)", fontsize=6.5)
    ax1.set_xlabel("Time from recording start (h)", fontsize=6.5)
    ax1.set_ylim(-12, 25)
    ax1.set_title("Chin EMG level, 30-s median of 1-s RMS (0 dB = event-free sleep)", loc="left", fontsize=7.5)
    # --- event-locked profile
    ax2 = fig.add_subplot(gs[2, 0])
    t = np.arange(-90, 60) + 0.5
    for sub, col, lab in (("all", ps.CAT[0], "all events"), ("v3like", ps.CAT[1], ">=15 s clean")):
        pr = rec["profiles"].get(sub)
        if pr is None:
            continue
        n = pr["n"].max()
        se = pr["sd"] / np.sqrt(np.maximum(pr["n"], 1))
        ps.band(ax2, t, pr["mean"], pr["mean"] - 1.96 * se, pr["mean"] + 1.96 * se, col, f"{lab} (n={n})", lw=1.0)
    ax2.axvline(0, color=ps.INK, lw=0.7)
    ax2.axhline(0, color=ps.AXIS, lw=0.7)
    ax2.set_xlim(-60, 60)
    ax2.set_xlabel("Time from onset (s)", fontsize=6.5)
    ax2.set_ylabel("RMS (dB)", fontsize=6.5)
    ax2.legend(fontsize=5.2, loc="upper left")
    ax2.set_title("Event-locked chin EMG", loc="left", fontsize=7.5)
    # --- raster
    ax3 = fig.add_subplot(gs[2, 1])
    if rec["raster"].size:
        order = np.argsort(ev["gap_prev"][rec["raster_idx"]])
        R = rec["raster"].astype(float)[order]
        ax3.imshow(R[:, 30:150], aspect="auto", cmap=ps.DIV, vmin=-10, vmax=10, extent=[-60, 60, len(R), 0],
                   interpolation="nearest", rasterized=True)
        ax3.axvline(0, color=ps.INK, lw=0.7)
    ax3.set_xlabel("Time from onset (s)", fontsize=6.5)
    ax3.set_ylabel("Events (short gap at top)", fontsize=6.5)
    ax3.grid(False)
    ax3.set_title("Every event (dB)", loc="left", fontsize=7.5)
    # --- PSD
    ax4 = fig.add_subplot(gs[2, 2])
    f = rec["psd"]["freqs"]
    fm = (f >= 8) & (f <= 60)
    for key, lab in (("baseline", "event-free sleep"), ("before", "before"), ("during", "during"), ("after", "after")):
        if key in rec["psd"]:
            ax4.plot(f[fm], rec["psd"][key][fm], color=ps.PHASE_COLORS[key], lw=1.0, label=lab)
    ax4.set_xlabel("Frequency (Hz)", fontsize=6.5)
    ax4.set_ylabel("PSD (dB)", fontsize=6.5)
    ax4.legend(fontsize=5.2)
    ax4.set_title("Welch PSD", loc="left", fontsize=7.5)
    # --- ERSP
    ax5 = fig.add_subplot(gs[3, 0])
    e = rec["ersp"]
    if "all" in e and "freqs" in e:
        fr = (e["freqs"] >= 10) & (e["freqs"] <= 57.6)
        ax5.pcolormesh(e["times"], e["freqs"][fr], e["all"][fr], cmap=ps.DIV, vmin=-6, vmax=6, shading="auto",
                       rasterized=True)
        ax5.axvline(0, color=ps.INK, lw=0.7)
    ax5.set_xlabel("Time from onset (s)", fontsize=6.5)
    ax5.set_ylabel("Hz", fontsize=6.5)
    ax5.grid(False)
    ax5.set_title("Event-locked spectrogram", loc="left", fontsize=7.5)
    # --- stage-matched pre-event vs event-free sleep
    ax6 = fig.add_subplot(gs[3, 1])
    v3 = ev["in_sleep"] & np.isin(ev["kind"], ["OA", "MA", "H"]) & (ev["gap_prev"] >= 25) & np.isfinite(ev["pre10"])
    pst = np.array([window_stage(hyp, x - 10, x)[0] for x in ev["onset"][v3]], int)
    neg = rec["neg10"]
    bm = (neg["set"] == "stage")
    bdb = 20 * np.log10(np.maximum(neg["feat"][bm, 1], 1e-9) / ref)
    bst = neg["stage"][bm].astype(int)
    xs, labels = 0, []
    for s in (2, 3, REM, 1, 0):
        a, b = ev["pre10"][v3][pst == s], bdb[bst == s]
        if not (a.size or b.size):
            continue
        for vals, col, dx in ((b, ps.INK2, -0.18), (a, ps.CAT[1], 0.18)):
            if vals.size:
                jit = np.random.default_rng(0).uniform(-0.08, 0.08, vals.size)
                ax6.scatter(xs + dx + jit, vals, s=3, color=col, alpha=0.5, lw=0)
                ax6.plot([xs + dx - 0.12, xs + dx + 0.12], [np.median(vals)] * 2, color=col, lw=1.6)
        labels.append(STAGE_LABEL[s])
        xs += 1
    ax6.set_xticks(range(len(labels)), labels, fontsize=6)
    ax6.set_ylabel("10-s window RMS (dB)", fontsize=6.5)
    ax6.set_title("Pre-event (orange) vs event-free", loc="left", fontsize=7.5)
    # --- summary text
    ax7 = fig.add_subplot(gs[3, 2])
    ax7.axis("off")
    s = rec["sleep"]
    lines = [
        f"{rec['record']}  ({rec['cohort'].upper()}, split {rec['split_own']})",
        (f"Age {pt_row['age']:.0f}, {pt_row['sex']}, BMI {pt_row['bmi']:.1f}  |  official AHI {pt_row['ahi_official']:.1f}/h "
         f"({pt_row['severity']})" if pt_row.get("ahi_official") == pt_row.get("ahi_official") and "age" in pt_row
         else f"Severity: {s['severity']}  |  AHI3% {s['ahi3']:.1f}/h"),
        (f"Chin EMG artifact-free {pt_row['chin_hours']:.0f} h (official)" + ("; scored sleep/wake only" if pt_row.get("sleep_wake_only") else "")
         if pt_row.get("chin_hours") == pt_row.get("chin_hours") and "chin_hours" in pt_row else f"Our AHI3% {s['ahi3']:.1f}/h"),
        f"All-event index {s['ahi_all']:.1f}/h; ODI3 {s['odi3']:.1f}/h",
        f"TST {s['tst_h']:.1f} h; SE {100*s['se']:.0f}%; REM {s['pct_REM']:.0f}%",
        f"Events: H {s['n_H']}, OA {s['n_OA']}, CA {s['n_CA']}, MA {s['n_MA']}",
        f"Event-free sleep RMS {rec['qc']['rms_ref']:.2f} uV",
        f"Stage-matched pre-event shift {pt_row.get('pre10_sm_v3', np.nan):+.2f} dB",
        f"Pre vs event-free AUC (RMS) {pt_row.get('mw_auc_pre_vs_base', np.nan):.2f}",
        f"Model (best, 10 s): {model_auc}",
        f"EMG QC: {_qc_flag(pt_row)}",
    ]
    ax7.text(0, 1, "\n".join(lines), va="top", fontsize=6.2, color=ps.INK, linespacing=1.5)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    ps.plt.close(fig)


def _best_model_auc() -> dict:
    p = ANALYSIS_OUT / "tables" / "results" / "per_patient_auc.csv"
    m = ANALYSIS_OUT / "tables" / "results" / "main_metrics.csv"
    if not (p.exists() and m.exists()):
        return {}
    pp, mm = pd.read_csv(p), pd.read_csv(m)
    mm = mm[(mm.window == 10.0) & (mm.tag.isna() | (mm.tag == ""))]
    out = {}
    for ds in ("shhs1", "shhs2"):
        b = best_by_validation(mm[mm.dataset == ds])
        if not len(b):
            continue
        mo = b.model.iloc[0]
        d = pp[(pp.dataset == ds) & (pp.window == 10.0) & (pp.model == mo) & (pp.tag.isna() | (pp.tag == ""))]
        for r in d.itertuples():
            out[r.patient] = f"{ps.MODEL_LABEL[mo]} within-patient AUC {r.auc:.2f}"
    return out


def make_cards(which: str) -> None:
    pt = pd.read_parquet(AGG / "patients.parquet").set_index("record")
    model_auc = _best_model_auc()
    files = sorted(glob.glob(str(PASS_DIR / "*" / "*.pkl.gz")))
    rows = []
    for i, f in enumerate(files, 1):
        rid = Path(f).name.replace(".pkl.gz", "")
        if rid not in pt.index:
            continue
        row = pt.loc[rid]
        if which == "test" and not row["is_test"]:
            continue
        sev = row["severity"]
        ahi = row["ahi_official"] if "ahi_official" in row and row["ahi_official"] == row["ahi_official"] else row["ahi3"]
        out = FIG / row["cohort"] / sev / f"{sev}_AHI{ahi:05.1f}_{rid}.png"
        rows.append({"record": rid, "cohort": row["cohort"], "severity": sev, "ahi": ahi, "ahi3_xml": row["ahi3"],
                     "file": str(out)})
        if out.exists():
            continue
        try:
            patient_card(load_pickle(f), row.to_dict(), model_auc.get(rid, "not in a test set"), out)
        except Exception as exc:  # keep going
            LOG.warning("card %s failed: %s", rid, exc)
        if i % 200 == 0:
            LOG.info("  cards %d/%d", i, len(files))
    pd.DataFrame(rows).to_csv(FIG / "index.csv", index=False)


# --------------------------------------------------------------------------- cross-patient
def _qc_ok(pt):
    """Usable chin EMG and full sleep staging (sleep/wake-only studies excluded)."""
    sw = pt["sleep_wake_only"].fillna(False).astype(bool) if "sleep_wake_only" in pt else False
    return (pt["qc_clip_frac"] < 0.10) & pt["qc_rms_ref"].between(0.3, 15.0) & ~sw


def fig_all_patients_heatmap(pt: pd.DataFrame) -> None:
    """Every patient as one row: level re event-free sleep (left) and shape only (right)."""
    prof = dict(np.load(AGG / "profiles.npz", allow_pickle=True))
    recs = list(prof["v3like|rec"])
    P = prof["v3like|mean"]
    ahi = pt.set_index("record")["ahi_official" if "ahi_official" in pt else "ahi3"]   # sort by the official AHI
    ok = set(pt.loc[_qc_ok(pt), "record"])
    cohorts = [c for c in ("shhs1", "shhs2") if sum(r.startswith(c) and r in ok for r in recs) >= 5]
    if not cohorts:
        return
    # one row (cohort x {level, shape}) so the figure fits a 16:9 slide
    fig, axes_row = ps.plt.subplots(1, 2 * len(cohorts), figsize=(3.3 * 2 * len(cohorts), 4.6), squeeze=False)
    axes = axes_row.reshape(len(cohorts), 2)
    letters = iter("abcdefgh")
    for row, c in enumerate(cohorts):
        idx = sorted([i for i, r in enumerate(recs) if r.startswith(c) and r in ok], key=lambda i: ahi.get(recs[i], np.nan))
        M = np.array([P[i] for i in idx])[:, 30:150]
        a = np.array([ahi.get(recs[i]) for i in idx])
        shape = M - np.nanmean(M[:, :50], axis=1, keepdims=True)
        for col, (A, lim, lab) in enumerate(((M, 4, "Level (dB re event-free sleep)"), (shape, 3, "Shape (dB re -60..-10 s)"))):
            ax = axes[row, col]
            # more patients than pixel rows: anti-alias instead of dropping rows (every patient still contributes)
            im = ax.imshow(A, aspect="auto", cmap=ps.DIV, vmin=-lim, vmax=lim, extent=[-60, 60, len(idx), 0],
                           interpolation="antialiased" if len(idx) > 800 else "nearest", rasterized=True)
            ax.axvline(0, color=ps.INK, lw=0.7)
            ticks = [int(np.argmax(a >= v)) for v in (5, 15, 30) if (a >= v).any()]
            ax.set_yticks(ticks, [f"AHI {v}" for v in (5, 15, 30)][: len(ticks)], fontsize=6)
            ax.grid(False)
            ax.set_xlabel("Time from event onset (s)")
            ax.set_title(f"{ps.COHORT_LABEL[c]}, {'level' if col == 0 else 'shape'}: {len(idx):,} patients",
                         loc="left", fontsize=7.5)
            ps.panel_label(ax, next(letters))
            cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02, aspect=30)
            cb.set_label(lab, fontsize=6)
            cb.ax.tick_params(labelsize=5.5)
    fig.tight_layout()
    ps.save(fig, FIG.parent / "cross_patient" / "fig_all_patients_heatmap")


def small_multiples(pt: pd.DataFrame, per_page: int = 100) -> None:
    prof = dict(np.load(AGG / "profiles.npz", allow_pickle=True))
    recs = list(prof["v3like|rec"])
    P = prof["v3like|mean"]
    meta = pt.set_index("record")
    t = np.arange(-90, 60) + 0.5
    for c in ("shhs1", "shhs2"):
        idx = sorted([i for i, r in enumerate(recs) if r.startswith(c)], key=lambda i: meta.loc[recs[i], "ahi3"])
        if not idx:
            continue
        path = FIG.parent / "cross_patient" / f"small_multiples_{c}.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        with PdfPages(path) as pdf:
            for start in range(0, len(idx), per_page):
                chunk = idx[start:start + per_page]
                fig, axes = ps.plt.subplots(10, 10, figsize=(8.27, 11.69), sharex=True, sharey=True)
                for ax, i in zip(axes.flat, chunk):
                    r = recs[i]
                    ax.plot(t, P[i], color=ps.CAT[0], lw=0.6)
                    ax.axvline(0, color=ps.INK, lw=0.4)
                    ax.axhline(0, color=ps.AXIS, lw=0.4)
                    ax.set_title(f"{r[6:]} AHI {meta.loc[r, 'ahi3']:.0f}", fontsize=4.5, pad=1)
                    ax.tick_params(labelsize=4, length=1)
                    ax.grid(False)
                for ax in list(axes.flat)[len(chunk):]:
                    ax.axis("off")
                axes[0, 0].set_ylim(-8, 10)
                axes[0, 0].set_xlim(-60, 60)
                fig.suptitle(f"{ps.COHORT_LABEL[c]}: event-locked chin EMG per patient (dB re event-free sleep; "
                             f"x = s from onset). Patients {start + 1}-{start + len(chunk)} of {len(idx)}, by AHI.",
                             fontsize=7)
                fig.tight_layout(rect=(0, 0, 1, 0.98))
                pdf.savefig(fig)
                ps.plt.close(fig)


def dersimonian_laird(d: np.ndarray, se: np.ndarray) -> dict:
    ok = np.isfinite(d) & np.isfinite(se) & (se > 0)
    d, se = d[ok], se[ok]
    k = d.size
    if k < 3:
        return {}
    w = 1 / se ** 2
    mu_fe = np.sum(w * d) / w.sum()
    Q = np.sum(w * (d - mu_fe) ** 2)
    C = w.sum() - np.sum(w ** 2) / w.sum()
    tau2 = max(0.0, (Q - (k - 1)) / C)
    wr = 1 / (se ** 2 + tau2)
    mu = np.sum(wr * d) / wr.sum()
    se_mu = np.sqrt(1 / wr.sum())
    t = ss.t.ppf(0.975, k - 2)
    return {"patients": k, "pooled_dB": mu, "ci_lo": mu - 1.96 * se_mu, "ci_hi": mu + 1.96 * se_mu,
            "p": 2 * ss.norm.sf(abs(mu / se_mu)), "tau_dB": np.sqrt(tau2),
            "I2_pct": 100 * max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0,
            "PI_lo": mu - t * np.sqrt(tau2 + se_mu ** 2), "PI_hi": mu + t * np.sqrt(tau2 + se_mu ** 2),
            "frac_patients_positive": float(np.mean(d > 0)),
            "frac_sig_increase_FDR": float(np.mean((bh_fdr(2 * ss.norm.sf(np.abs(d / se))) < 0.05) & (d > 0))),
            "frac_sig_decrease_FDR": float(np.mean((bh_fdr(2 * ss.norm.sf(np.abs(d / se))) < 0.05) & (d < 0)))}


def table_meta_analysis(pt: pd.DataFrame) -> pd.DataFrame:
    rows = []
    q = pt[_qc_ok(pt)]
    for c in ("shhs1", "shhs2", "both"):
        d0 = q if c == "both" else q[q.cohort == c]
        for stage in ("N2", "N3", "REM"):
            if f"eff_d_{stage}" not in d0:
                continue
            r = dersimonian_laird(d0[f"eff_d_{stage}"].values, d0[f"eff_se_{stage}"].values)
            if r:
                rows.append({"cohort": ps.COHORT_LABEL.get(c, "SHHS1+2"), "stage": stage, **r})
            for sev in ("mild", "moderate", "severe"):
                dd = d0[d0.severity == sev]
                r = dersimonian_laird(dd[f"eff_d_{stage}"].values, dd[f"eff_se_{stage}"].values)
                if r:
                    rows.append({"cohort": ps.COHORT_LABEL.get(c, "SHHS1+2"), "stage": stage, "severity": sev, **r})
    tab = pd.DataFrame(rows)
    TAB.mkdir(parents=True, exist_ok=True)
    tab.to_csv(TAB / "table_meta_analysis_pre_event_effect.csv", index=False)
    # figure: per-patient effects (N2) with pooled estimate and prediction interval
    fig, axes = ps.plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for ax, stage, letter in zip(axes, ("N2", "N3", "REM"), "abc"):
        for k, c in enumerate(("shhs1", "shhs2")):
            d0 = q[q.cohort == c]
            if f"eff_d_{stage}" not in d0:
                continue
            dd = d0[f"eff_d_{stage}"].dropna().values
            if dd.size < 3:
                continue
            parts = ax.violinplot([dd], positions=[k], widths=0.7, showextrema=False)
            for pc in parts["bodies"]:
                pc.set_facecolor(ps.COHORT_COLORS[c])
                pc.set_alpha(0.35)
            r = tab[(tab.cohort == ps.COHORT_LABEL[c]) & (tab.stage == stage) & tab.get("severity", pd.Series(dtype=str)).isna()] \
                if "severity" in tab else tab[(tab.cohort == ps.COHORT_LABEL[c]) & (tab.stage == stage)]
            if len(r):
                r = r.iloc[0]
                ax.errorbar([k + 0.42], [r.pooled_dB], yerr=[[r.pooled_dB - r.PI_lo], [r.PI_hi - r.pooled_dB]],
                            fmt="none", ecolor=ps.INK2, elinewidth=0.8)
                ax.errorbar([k + 0.42], [r.pooled_dB], yerr=[[r.pooled_dB - r.ci_lo], [r.ci_hi - r.pooled_dB]],
                            fmt="o", ms=4, color=ps.COHORT_COLORS[c], elinewidth=2.0)
        ax.axhline(0, color=ps.AXIS, lw=0.8)
        ax.set_xticks([0, 1], ["SHHS1", "SHHS2"])
        ax.set_ylim(-8, 8)
        ax.set_title(f"{stage}: pre-event minus event-free", loc="left", fontsize=7.5)
        ps.panel_label(ax, letter)
    axes[0].set_ylabel("Per-patient difference (dB)")
    fig.text(0.01, -0.03, "Violins: per-patient effects. Dot + thick bar: random-effects pooled mean and 95% CI; "
             "thin bar: 95% prediction interval for a new patient.", fontsize=6, color=ps.INK2)
    fig.tight_layout()
    ps.save(fig, FIG.parent / "cross_patient" / "fig_meta_analysis")
    return tab


def table_associations(pt: pd.DataFrame) -> pd.DataFrame:
    cols = {"pre10_sm_v3": "Pre-event shift, stage-matched (dB)", "during_v3": "During-event level (dB)",
            "post10_v3": "Post-event level (dB)", "mw_auc_pre_vs_base": "Pre vs event-free AUC (RMS)",
            "ahi3": "AHI3%", "ahi_all": "All-event index", "frac_OA": "Fraction obstructive apneas",
            "pct_REM": "REM (% TST)", "arousal_index": "Arousal index", "qc_rms_ref": "Event-free EMG RMS (uV)",
            "qc_clip_frac": "Clipped samples", "se": "Sleep efficiency", "median_gap_prev": "Median inter-event gap (s)",
            "age": "Age (years)", "bmi": "BMI (kg/m2)", "female": "Female (0/1)", "ahi_official": "Official AHI (/h)",
            "chin_hours": "Artifact-free chin EMG (h, official)"}
    pa = ANALYSIS_OUT / "tables" / "results" / "per_patient_auc.csv"
    q = pt[_qc_ok(pt)].copy()
    if "sex" in q:
        q["female"] = q["sex"].map({"female": 1.0, "male": 0.0})
    if pa.exists():
        pp = pd.read_csv(pa)
        mm = pd.read_csv(ANALYSIS_OUT / "tables" / "results" / "main_metrics.csv")
        for ds in ("shhs1", "shhs2"):
            b = best_by_validation(mm[(mm.dataset == ds) & (mm.window == 10.0)])
            if len(b):
                d = pp[(pp.dataset == ds) & (pp.window == 10.0) & (pp.model == b.model.iloc[0])]
                q.loc[q.record.isin(d.patient), "model_auc"] = q.record.map(d.set_index("patient")["auc"])
        cols["model_auc"] = "Model within-patient AUC (best, 10 s)"
    keys = [c for c in cols if c in q]
    rows = []
    for a in keys:
        for b in keys:
            if a >= b:
                continue
            x, y = q[a].astype(float), q[b].astype(float)
            m = x.notna() & y.notna()
            if m.sum() < 20:
                continue
            rho, p = ss.spearmanr(x[m], y[m])
            rows.append({"var_a": cols[a], "var_b": cols[b], "n": int(m.sum()), "spearman_rho": rho, "p": p})
    tab = pd.DataFrame(rows)
    if len(tab):
        tab["q_fdr"] = bh_fdr(tab.p.values)
    tab.to_csv(TAB / "table_associations_spearman.csv", index=False)
    return tab


def fig_test_retest(pt: pd.DataFrame) -> pd.DataFrame:
    q = pt[_qc_ok(pt)]
    a = q[q.cohort == "shhs1"].set_index("subject")
    b = q[q.cohort == "shhs2"].set_index("subject")
    both = a.index.intersection(b.index)
    vars_ = [("ahi3", "AHI3% (/h)"), ("qc_rms_ref", "Event-free EMG RMS (uV)"),
             ("pre10_sm_v3", "Pre-event shift (dB)"), ("post10_v3", "Post-event level (dB)")]
    rows = []
    fig, axes = ps.plt.subplots(1, 4, figsize=(7.2, 2.2))
    for ax, (v, lab), letter in zip(axes, vars_, "abcd"):
        x, y = a.loc[both, v].astype(float), b.loc[both, v].astype(float)
        m = x.notna() & y.notna()
        if m.sum() < 10:
            continue
        rho, p = ss.spearmanr(x[m], y[m])
        # ICC(3,1), consistency
        M = np.column_stack([x[m], y[m]])
        n = M.shape[0]
        ms_r = 2 * np.var(M.mean(1), ddof=1)
        ms_e = np.sum((M - M.mean(1, keepdims=True) - M.mean(0) + M.mean()) ** 2) / (n - 1)
        icc = (ms_r - ms_e) / (ms_r + ms_e)
        rows.append({"variable": lab, "subjects": int(m.sum()), "spearman_rho": rho, "p": p, "ICC_3_1": icc})
        ax.scatter(x[m], y[m], s=3, color=ps.CAT[0], alpha=0.4, lw=0)
        lo, hi = np.nanquantile(np.r_[x[m], y[m]], [0.01, 0.99])
        ax.plot([lo, hi], [lo, hi], color=ps.AXIS, lw=0.8)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("SHHS1", fontsize=6.5)
        ax.set_ylabel("SHHS2", fontsize=6.5)
        ax.set_title(f"{lab}\nrho={rho:.2f}, ICC={icc:.2f}", loc="left", fontsize=6.5)
        ps.panel_label(ax, letter)
    fig.tight_layout()
    ps.save(fig, FIG.parent / "cross_patient" / "fig_test_retest")
    tab = pd.DataFrame(rows)
    tab.to_csv(TAB / "table_test_retest.csv", index=False)
    return tab


def fig_phenotypes(pt: pd.DataFrame, k_max: int = 6) -> pd.DataFrame:
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    prof = dict(np.load(AGG / "profiles.npz", allow_pickle=True))
    recs = np.array(prof["v3like|rec"])
    P = prof["v3like|mean"][:, 30:130]          # -60..+40 s
    ok = np.isin(recs, pt.loc[_qc_ok(pt), "record"]) & np.isfinite(P).all(1)
    X, recs = P[ok], recs[ok]
    if len(X) < 50:
        return pd.DataFrame()
    Xc = X - X[:, :50].mean(1, keepdims=True)    # shape relative to the -60..-10 s level
    rng_sub = np.random.default_rng(0).choice(len(Xc), min(3000, len(Xc)), replace=False)
    sil = {k: silhouette_score(Xc[rng_sub], KMeans(k, n_init=10, random_state=0).fit_predict(Xc[rng_sub]))
           for k in range(2, k_max + 1)}
    k = max(sil, key=sil.get)
    km = KMeans(k, n_init=20, random_state=0).fit(Xc)
    lab = km.labels_
    meta = pt.set_index("record").loc[recs]
    t = np.arange(-60, 40) + 0.5
    fig, axes = ps.plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.3, 1]})
    rows = []
    for c in range(k):
        m = lab == c
        mean, sd = Xc[m].mean(0), Xc[m].std(0)
        axes[0].plot(t, mean, color=ps.CAT[c], lw=1.5, label=f"Cluster {c + 1} (n={m.sum():,})")
        axes[0].fill_between(t, mean - sd / np.sqrt(m.sum()) * 1.96, mean + sd / np.sqrt(m.sum()) * 1.96,
                             color=ps.CAT[c], alpha=0.15, lw=0)
        mm = meta[m]
        rows.append({"cluster": c + 1, "patients": int(m.sum()), "frac_shhs2": float((mm.cohort == "shhs2").mean()),
                     "AHI3_median": mm.ahi3.median(), "frac_OA_median": mm.frac_OA.median(),
                     "pct_REM_median": mm.pct_REM.median(), "rms_ref_median": mm.qc_rms_ref.median(),
                     "pre10_sm_median": mm.pre10_sm_v3.median(), "post10_median": mm.post10_v3.median()})
    axes[0].axvline(0, color=ps.INK, lw=0.7)
    axes[0].axhline(0, color=ps.AXIS, lw=0.7)
    axes[0].set_xlabel("Time from event onset (s)")
    axes[0].set_ylabel("Chin EMG (dB, re -60..-10 s)")
    axes[0].legend(fontsize=5.5)
    axes[0].set_title(f"Patient phenotypes (k-means, k={k} by silhouette)", loc="left", fontsize=7.5)
    ps.panel_label(axes[0], "a")
    tab = pd.DataFrame(rows)
    sev_ct = pd.crosstab(lab + 1, meta.severity.values, normalize="index")
    bottom = np.zeros(len(sev_ct))
    for s in ("normal", "mild", "moderate", "severe"):
        if s in sev_ct:
            axes[1].bar(sev_ct.index.astype(str), sev_ct[s], bottom=bottom, color=ps.SEVERITY_COLORS[s], label=s, width=0.5)
            bottom += sev_ct[s].values
    axes[1].set_xlabel("Cluster")
    axes[1].set_ylabel("Share of patients")
    axes[1].legend(fontsize=5.5, loc="upper right")
    axes[1].set_title("OSA severity mix", loc="left", fontsize=7.5)
    ps.panel_label(axes[1], "b")
    fig.tight_layout()
    ps.save(fig, FIG.parent / "cross_patient" / "fig_phenotypes")
    tab["silhouette_by_k"] = str({kk: round(v, 3) for kk, v in sil.items()})
    tab.to_csv(TAB / "table_phenotypes.csv", index=False)
    return tab


def fig_model_vs_physiology(pt: pd.DataFrame) -> None:
    pa = ANALYSIS_OUT / "tables" / "results" / "per_patient_auc.csv"
    if not pa.exists():
        return
    pp = pd.read_csv(pa)
    mm = pd.read_csv(ANALYSIS_OUT / "tables" / "results" / "main_metrics.csv")
    q = pt.set_index("record")
    vars_ = [("ahi3", "AHI3% (/h)", True), ("pre10_sm_v3", "Pre-event shift (dB)", False),
             ("qc_rms_ref", "Event-free EMG RMS (uV)", True), ("frac_gap_lt25", "Events <25 s after previous", False)]
    fig, axes = ps.plt.subplots(1, 4, figsize=(7.2, 2.3), sharey=True)
    for ax, (v, lab, logx), letter in zip(axes, vars_, "abcd"):
        for ds in ("shhs1", "shhs2"):
            b = best_by_validation(mm[(mm.dataset == ds) & (mm.window == 10.0)])
            if not len(b):
                continue
            d = pp[(pp.dataset == ds) & (pp.window == 10.0) & (pp.model == b.model.iloc[0])]
            d = d[d.patient.isin(q.index)]
            x = q.loc[d.patient, v].astype(float).values
            m = np.isfinite(x)
            ax.scatter(x[m], d.auc.values[m], s=3, alpha=0.4, color=ps.COHORT_COLORS[ds], lw=0, label=ps.COHORT_LABEL[ds])
            if m.sum() > 20:
                rho, p = ss.spearmanr(x[m], d.auc.values[m])
                ax.text(0.02, 0.02 + 0.08 * (ds == "shhs2"), f"{ps.COHORT_LABEL[ds]} rho={rho:.2f}", transform=ax.transAxes,
                        fontsize=5.5, color=ps.INK2)
        if logx:
            ax.set_xscale("log")
        ax.axhline(0.5, color=ps.AXIS, lw=0.8)
        ax.set_xlabel(lab, fontsize=6.5)
        ps.panel_label(ax, letter)
    axes[0].set_ylabel("Within-patient AUC (best model, 10 s)")
    axes[0].legend(fontsize=5.5, markerscale=3, loc="upper left")
    fig.tight_layout()
    ps.save(fig, FIG.parent / "cross_patient" / "fig_model_vs_physiology")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", choices=["none", "test", "all"], default="none")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    TAB.mkdir(parents=True, exist_ok=True)
    pt = pd.read_parquet(AGG / "patients.parquet")
    if args.summary:
        fig_all_patients_heatmap(pt)
        small_multiples(pt)
        table_meta_analysis(pt)
        table_associations(pt)
        fig_test_retest(pt)
        fig_phenotypes(pt)
        fig_model_vs_physiology(pt)
    if args.cards != "none":
        make_cards(args.cards)


if __name__ == "__main__":
    main()
