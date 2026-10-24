"""What precedes isolated events? Arousals and wake versus a true pre-event change.

The onset-locked chin EMG of isolated events (no respiratory event in the
previous 120 s) sits above event-free sleep for the whole 90 s before onset and
shows a small bump ~8 s before onset. This script splits isolated events by
what happened just before them, using the per-event raster saved by
``analysis.patient_pass`` (up to 400 sleep events per recording, 1-s RMS in dB
re the patient's event-free sleep):

  arousal       a scored arousal overlaps the 20 s before onset
  wake          no such arousal, but an epoch staged W within the 30 s before onset
  consolidated  no arousal and only sleep epochs in the whole 90 s before onset
  other         arousal or wake only 20/30-90 s before onset (table only)

Per patient, profiles are averaged within each context (>= 3 events), then
summarised across patients (mean and 95% CI); the within-patient change
(-10..0 s minus -90..-60 s) is tested with Wilcoxon signed-rank.

Usage::

    python -m analysis.pre_event_context
"""
from __future__ import annotations

import glob
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import scipy.stats as ss

from analysis import plotstyle as ps
from analysis.common import ANALYSIS_OUT, CONTEXT_LABEL, PASS_DIR, load_pickle, pre_event_context, sleep_wake_only_records
from analysis.stats import holm
from pipeline.utils import get_logger

LOG = get_logger("analysis.pre_event_context")
FIG = ANALYSIS_OUT / "figures" / "physiology"
TAB = ANALYSIS_OUT / "tables" / "physiology"
T_ON = np.arange(-90, 60) + 0.5
MIN_EVENTS = 3              # per patient and context
CONTEXTS = tuple(CONTEXT_LABEL.items())   # definitions: analysis.common.pre_event_context
PLOTTED = ("arousal", "wake", "consolidated")


def _qc_ok(rec) -> bool:
    q = rec["qc"]
    return q["clip_frac"] < 0.10 and 0.3 <= q["rms_ref"] <= 15


def patient_profiles(rec):
    """Per-context mean onset-locked profile of this recording's isolated events."""
    ev, idx, prof = rec["events"], rec["raster_idx"], rec["raster"].astype(np.float32)
    iso = ev["gap_prev"][idx] >= 120
    if not iso.any():
        return {}
    ctx = [pre_event_context(float(ev["onset"][k]), rec["arousals"], rec["hyp"]) for k in idx[iso]]
    ctx = np.array(ctx)
    P = prof[iso]
    out = {}
    for c, _ in CONTEXTS:
        m = ctx == c
        if m.sum() >= MIN_EVENTS:
            with np.errstate(all="ignore"):
                out[c] = (np.nanmean(P[m], 0), int(m.sum()))
    out["_counts"] = {c: int((ctx == c).sum()) for c, _ in CONTEXTS}
    return out


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    sw_only = sleep_wake_only_records()   # no arousals scored, every sleep epoch "N2": context cannot be judged
    files = [f for f in sorted(glob.glob(str(PASS_DIR / "*" / "*.pkl.gz")))
             if Path(f).name.replace(".pkl.gz", "") not in sw_only]
    LOG.info("%d pass files (%d sleep/wake-only studies excluded)", len(files), len(sw_only))
    curves = defaultdict(list)
    counts = defaultdict(int)
    n_rec = 0
    for i, f in enumerate(files, 1):
        try:
            rec = load_pickle(f)
        except Exception as exc:   # a file being written by a running pass
            LOG.warning("skip %s: %s", f, exc)
            continue
        if not _qc_ok(rec):
            continue
        n_rec += 1
        res = patient_profiles(rec)
        for c, n in res.get("_counts", {}).items():
            counts[c] += n
        for c, _ in CONTEXTS:
            if c in res:
                curves[c].append(res[c][0])
        if i % 1000 == 0:
            LOG.info("  %d/%d", i, len(files))
    rows, praw = [], []
    seg = lambda M, a, b: np.nanmean(M[:, (T_ON >= a) & (T_ON < b)], 1)
    fig, ax = ps.plt.subplots(figsize=(3.6, 2.6))
    for j, (c, lab) in enumerate(CONTEXTS):
        if not curves[c]:
            continue
        M = np.vstack(curves[c])
        mean = np.nanmean(M, 0)
        se = np.nanstd(M, 0, ddof=1) / np.sqrt(np.sum(np.isfinite(M), 0))
        if c in PLOTTED:
            ps.band(ax, T_ON, mean, mean - 1.96 * se, mean + 1.96 * se, ps.CAT[j], f"{lab} ({len(M):,} patients)")
        d = seg(M, -10, 0) - seg(M, -90, -60)
        d = d[np.isfinite(d)]
        p = ss.wilcoxon(d).pvalue if d.size >= 20 else np.nan
        praw.append(p)
        rng = np.random.default_rng(0)
        boots = [np.median(d[rng.integers(0, d.size, d.size)]) for _ in range(2000)] if d.size else [np.nan]
        rows.append({"Context before isolated event": lab, "Events": counts[c],
                     "Share of isolated events (%)": round(100 * counts[c] / max(sum(counts.values()), 1), 1), "Patients (>=3 events)": int(len(M)),
                     "Level -90..-60 s (dB)": round(float(np.nanmedian(seg(M, -90, -60))), 2),
                     "Level -10..0 s (dB)": round(float(np.nanmedian(seg(M, -10, 0))), 2),
                     "Peak of mean curve in -20..0 s (dB)": round(float(np.nanmax(mean[(T_ON >= -20) & (T_ON < 0)])), 2),
                     "Change -10..0 vs -90..-60 (median dB)": round(float(np.median(d)), 2) if d.size else np.nan,
                     "95% CI": f"{np.quantile(boots, .025):.2f} to {np.quantile(boots, .975):.2f}",
                     "Wilcoxon p": p})
    for r, q in zip(rows, holm(praw)):
        r["Holm-adjusted p"] = q
    tab = pd.DataFrame(rows)
    tab.to_csv(TAB / "table_isolated_events_by_context.csv", index=False)
    ax.axvspan(-10, 0, color=ps.CAT[0], alpha=0.07, lw=0)
    ax.axvline(0, color=ps.INK, lw=0.8)
    ax.axhline(0, color=ps.AXIS, lw=0.8)
    ax.set_xlabel("Time from event onset (s)")
    ax.set_ylabel("Chin EMG RMS (dB)")
    ax.set_title("Isolated events by what precedes them", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), fontsize=5.5, ncol=1)
    fig.tight_layout()
    ps.save(fig, FIG / "fig_isolated_events_by_context")
    LOG.info("%d QC recordings; events by context %s", n_rec, dict(counts))
    LOG.info("\n%s", tab.to_string(index=False))


if __name__ == "__main__":
    main()
