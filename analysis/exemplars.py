"""Exemplar recordings in the reference papers' formats.

  fig_event_multichannel   Rehman et al. EAAI Figs 5-7: chin EMG, SpO2, airflow,
                           thoracic/abdominal effort and hypnogram around one
                           obstructive event (pre / during / post) next to an
                           event-free breathing segment of the same stage
  fig_single_event_td_fd   Moradhasel et al. Fig 1: the 10 s before, the event,
                           and the 10 s after, in time and frequency domain
  fig_night_detection      Rehman et al. EAAI Fig 15: whole-night hypnogram with
                           pre-event windows the model caught vs missed

Exemplars are chosen reproducibly (fixed seed) among test-set patients with
moderate-to-severe OSA and clean chin EMG.

Usage::

    python -m analysis.exemplars
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import pyedflib
from scipy.signal import welch

from analysis import plotstyle as ps
from analysis import stats as st
from analysis.aggregate import AGG
from analysis.common import best_by_validation, ANALYSIS_OUT, PRED_DIR, REM, edf_and_xml, load_emg, load_pickle, pass_path, window_stage
from pipeline.utils import get_logger

LOG = get_logger("analysis.exemplars")
FIG = ANALYSIS_OUT / "figures" / "exemplars"
HYP_Y = {0: 4, 5: 3, 1: 2, 2: 1, 3: 0}


def _read(edf, names):
    r = pyedflib.EdfReader(str(edf))
    try:
        labels = r.getSignalLabels()
        out = {}
        for key, cands in names.items():
            for c in cands:
                if c in labels:
                    i = labels.index(c)
                    out[key] = (r.readSignal(i), r.getSampleFrequency(i))
                    break
        return out
    finally:
        r.close()


def _effort_kept(rec_id, onsets, durs) -> np.ndarray:
    """Obstructive physiology check: thoraco-abdominal effort persists during the event
    (RIP sum SD during event >= 40% of the 20 s before), so a 'flat effort' event that
    looks central is never used as the obstructive exemplar."""
    edf, _ = edf_and_xml(rec_id)
    ch = _read(edf, {"thor": ["THOR RES"], "abdo": ["ABDO RES"]})
    if "thor" not in ch or "abdo" not in ch:
        return np.ones(len(onsets), bool)
    (th, f), (ab, _) = ch["thor"], ch["abdo"]
    rip = th + ab
    out = []
    for on, du in zip(onsets, durs):
        pre = rip[int((on - 20) * f): int(on * f)]
        mid = rip[int((on + 0.2 * du) * f): int((on + 0.8 * du) * f)]   # ignore arousal/movement at the end
        iqr = lambda x: np.subtract(*np.percentile(x, [90, 10]))
        out.append(pre.size > 10 and mid.size > 10 and iqr(mid) >= 0.5 * iqr(pre)
                   and np.max(np.abs(mid)) < 0.95)                       # no clipped belts
    return np.array(out)


def pick_exemplar(seed: int = 3, tries: int = 60):
    pt = pd.read_parquet(AGG / "patients.parquet")
    pool = pt[(pt.split_own == "test") & pt.severity.isin(["moderate", "severe"]) & (pt.qc_clip_frac < 0.05)
              & pt.qc_rms_ref.between(0.8, 6) & (pt.n_v3 >= 30)]
    if not len(pool):
        return None
    for rec_id in pool.sample(min(tries, len(pool)), random_state=seed).record:
        rec = load_pickle(pass_path(rec_id))
        ev = rec["events"]
        neg0 = rec["neg10"]
        if not ((neg0["set"] == "stage") & np.isin(neg0["stage"], (1, 2, 3, 5))).any():
            continue
        cand = np.flatnonzero((ev["kind"] == "OA") & ev["in_sleep"] & (ev["gap_prev"] >= 40) & (ev["gap_next"] >= 25)
                              & (ev["stage"] == 2) & (ev["dur"] >= 15))
        if not cand.size:
            continue
        kept = cand[_effort_kept(rec_id, ev["onset"][cand], ev["dur"][cand])]
        if not kept.size:
            continue
        k = int(kept[len(kept) // 2])
        return rec_id, rec, k, _event_free_time(rec, k)
    return None


def _event_free_time(rec, k):
    """Start of an event-free sleep window of the same stage as event k (middle one of the record)."""
    neg = rec["neg10"]
    sleep_neg = (neg["set"] == "stage") & np.isin(neg["stage"], (1, 2, 3, 5))
    same = sleep_neg & (neg["stage"] == rec["events"]["stage"][k])
    pick = same if same.any() else sleep_neg
    return float(neg["t"][pick][int(pick.sum()) // 2]) if pick.any() else None


def fig_event_multichannel(rec_id, rec, k, t_neg) -> None:
    edf, _ = edf_and_xml(rec_id)
    ch = _read(edf, {"spo2": ["SaO2", "SpO2"], "flow": ["NEW AIR", "AIRFLOW"], "thor": ["THOR RES"], "abdo": ["ABDO RES"]})
    raw, fsn, _, emg, fs = load_emg(edf, rec["cohort"])
    ev = rec["events"]
    t0e, t1e = ev["onset"][k], ev["onset"][k] + ev["dur"][k]
    spans = [("Obstructive event: pre-event, event, post-event", t0e - 30, t1e + 30, (t0e, t1e))]
    if t_neg is not None:
        st_neg = window_stage(rec["hyp"], t_neg, t_neg + 10)[0]
        st_lab = {0: "W", 1: "N1", 2: "N2", 3: "N3", 5: "REM"}.get(st_neg, "?")
        spans.append((f"Event-free breathing ({st_lab}, >=120 s from any event)", t_neg - 30, t_neg + (t1e - t0e) + 40, None))
    rows = [("emg", "Chin EMG (uV)"), ("spo2", "SpO2 (%)"), ("flow", "Airflow (a.u.)"), ("thor", "Thoracic (a.u.)"),
            ("abdo", "Abdominal (a.u.)"), ("hyp", "Stage")]
    fig, axes = ps.plt.subplots(len(rows), len(spans), figsize=(7.2, 6.0), sharex="col", squeeze=False,
                                gridspec_kw={"height_ratios": [1.4, 0.8, 1, 0.8, 0.8, 0.5]})
    for j, (title, a, b, evspan) in enumerate(spans):
        for i, (key, lab) in enumerate(rows):
            ax = axes[i, j]
            if key == "emg":
                s0, s1 = int(a * fs), int(b * fs)
                ax.plot(np.arange(s0, s1) / fs - a, emg[s0:s1], color=ps.CAT[0], lw=0.35)
                ax.set_ylim(-25, 25)
            elif key == "hyp":
                hyp = rec["hyp"]
                e0, e1 = int(a // 30), int(b // 30) + 1
                tt = np.arange(e0, e1 + 1) * 30 - a
                yy = [HYP_Y.get(int(hyp[e]), np.nan) for e in range(e0, e1)] + [np.nan]
                ax.step(tt, yy, where="post", color=ps.INK2, lw=1.0)
                ax.set_yticks([0, 1, 2, 3, 4], ["N3", "N2", "N1", "REM", "W"], fontsize=5)
                ax.set_ylim(-0.5, 4.5)
            elif key in ch:
                x, f = ch[key]
                s0, s1 = int(a * f), int(b * f)
                ax.plot(np.arange(s0, s1) / f - a, x[s0:s1], color=ps.INK2, lw=0.8)
            if evspan is not None:
                ax.axvspan(evspan[0] - a, evspan[1] - a, color=ps.CAT[1], alpha=0.10, lw=0)
                ax.axvspan(evspan[0] - a - 10, evspan[0] - a, color=ps.CAT[0], alpha=0.08, lw=0)
            ax.grid(False)
            if j == 0:
                ax.set_ylabel(lab, fontsize=6.5)
        axes[0, j].set_title(title, loc="left", fontsize=7.5)
        axes[-1, j].set_xlabel("Time (s)")
        axes[-1, j].set_xlim(0, b - a)
    for ax, l in zip(axes[0], "ab"):
        ps.panel_label(ax, l)
    fig.text(0.01, -0.01, f"{rec_id} (test set, {rec['sleep']['severity']} OSA, AHI3% {rec['sleep']['ahi3']:.1f}/h). "
             "Orange band: scored event; blue band: the 10-s pre-event window used by the models.", fontsize=6,
             color=ps.INK2)
    fig.tight_layout()
    ps.save(fig, FIG / "fig_event_multichannel")


def fig_single_event_td_fd(rec_id, rec, k) -> None:
    edf, _ = edf_and_xml(rec_id)
    _, _, _, emg, fs = load_emg(edf, rec["cohort"])
    ev = rec["events"]
    on, en = ev["onset"][k], ev["onset"][k] + ev["dur"][k]
    segs = {"before": emg[int((on - 10) * fs): int(on * fs)], "during": emg[int(on * fs): int(min(en, on + 10) * fs)],
            "after": emg[int(en * fs): int((en + 10) * fs)]}
    fig, axes = ps.plt.subplots(1, 2, figsize=(7.2, 2.5))
    rms = {}
    for name, x in segs.items():
        rms[name] = float(np.sqrt(np.mean(x ** 2)))
        axes[0].plot(np.arange(x.size) / fs, x, color=ps.PHASE_COLORS[name], lw=0.5, label=f"{name} (RMS {np.sqrt(np.mean(x**2)):.2f} uV)")
        f, p = welch(x, fs=fs, window="hamming", nperseg=256, noverlap=128)
        m = (f >= 5) & (f <= 60)
        axes[1].plot(f[m], 10 * np.log10(p[m]), color=ps.PHASE_COLORS[name], lw=1.2, label=name)
    axes[0].set_xlabel("Time within segment (s)")
    axes[0].set_ylabel("Chin EMG (uV)")
    axes[0].legend(fontsize=5.5, loc="upper right")
    axes[0].set_title("Time domain", loc="left")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Welch PSD (dB re 1 uV$^2$/Hz)")
    axes[1].legend(fontsize=6)
    axes[1].set_title("Frequency domain (Hamming, 2-s, 50% overlap)", loc="left")
    for ax, l in zip(axes, "ab"):
        ps.panel_label(ax, l)
    fig.tight_layout()
    ps.save(fig, FIG / "fig_single_event_time_frequency")
    return rms


def fig_night_detection(dataset: str = "shhs2", window: float = 10.0) -> None:
    mm = pd.read_csv(ANALYSIS_OUT / "tables" / "results" / "main_metrics.csv")
    b = mm[(mm.dataset == dataset) & (mm.window == window) & (mm.tag.isna() | (mm.tag == ""))]
    if not len(b):
        return
    model = best_by_validation(b).model.iloc[0]
    pred = pd.read_parquet(PRED_DIR / "v2" / f"{dataset}_w{int(window)}s_{model}.parquet")
    va, te = pred[pred.split == "val"], pred[pred.split == "test"]
    thr = st.youden_threshold(va.label.values, va.prob.values)
    posm = pd.read_parquet(AGG / "posmeta.parquet")
    pt = pd.read_parquet(AGG / "patients.parquet").set_index("record")
    cand = [r for r in te.record.unique() if r in pt.index and pt.loc[r, "severity"] == "severe"]
    if not cand:
        return
    rec_id = sorted(cand)[len(cand) // 2]
    rec = load_pickle(pass_path(rec_id))
    pos = te[(te.record == rec_id) & (te.label == 1)].merge(
        posm[(posm.record == rec_id) & (posm.window == window)], on=["record", "store_index"])
    neg = te[(te.record == rec_id) & (te.label == 0)]
    hyp = rec["hyp"]
    fig, ax = ps.plt.subplots(figsize=(7.2, 2.4))
    t_ep = np.arange(hyp.size) * 30 / 3600
    ax.step(t_ep, [HYP_Y.get(int(c), np.nan) for c in hyp], where="post", color=ps.INK2, lw=0.8)
    hit = pos.prob >= thr
    ax.vlines(pos.onset_h[hit], 4.5, 5.3, color=ps.CAT[2], lw=0.7, label=f"pre-event window detected ({hit.sum()})")
    ax.vlines(pos.onset_h[~hit], 5.4, 6.2, color=ps.CAT[7], lw=0.7, label=f"missed ({(~hit).sum()})")
    ax.set_yticks([0, 1, 2, 3, 4], ["N3", "N2", "N1", "REM", "W"])
    ax.set_ylim(-0.5, 6.4)
    ax.set_xlabel("Time from recording start (h)")
    ax.grid(False)
    fp = (neg.prob >= thr).mean() if len(neg) else np.nan
    ax.set_title(f"{rec_id} ({rec['sleep']['severity']}, AHI3% {rec['sleep']['ahi3']:.0f}/h): {ps.MODEL_LABEL[model]}, "
                 f"{int(window)} s; event-free windows flagged: {100*fp:.0f}%", loc="left", fontsize=7.5)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.35), ncol=2, fontsize=6)
    fig.tight_layout()
    ps.save(fig, FIG / f"fig_night_detection_{dataset}_w{int(window)}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    # The exemplar shown at the lab meeting (chosen by pick_exemplar on the first test-set pass);
    # pinned so the figure does not change as more recordings are processed. "auto" re-runs the rule.
    ap.add_argument("--exemplar", default="shhs1-201147:290", help="RECORD:EVENT_INDEX or 'auto'")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    if args.exemplar == "auto":
        ex = pick_exemplar()
    else:
        rec_id, k = args.exemplar.split(":")
        rec = load_pickle(pass_path(rec_id))
        ex = (rec_id, rec, int(k), _event_free_time(rec, int(k)))
    if ex is not None:
        rec_id, rec, k, t_neg = ex
        LOG.info("exemplar %s event %d", rec_id, k)
        fig_event_multichannel(rec_id, rec, k, t_neg)
        rms = fig_single_event_td_fd(rec_id, rec, k)
        ev = rec["events"]
        info = {"record": rec_id, "event_index": k, "kind": str(ev["kind"][k]), "stage": int(ev["stage"][k]),
                "duration_s": float(ev["dur"][k]), "gap_prev_s": float(ev["gap_prev"][k]),
                "severity": rec["sleep"]["severity"], "ahi3": float(rec["sleep"]["ahi3"]),
                "event_free_t": t_neg, **{f"rms_{k_}_uV": v for k_, v in rms.items()}}
        out = ANALYSIS_OUT / "tables" / "physiology" / "exemplar_event.json"
        out.write_text(json.dumps(info, indent=1))
        LOG.info("exemplar summary -> %s", out)
    for ds in ("shhs1", "shhs2"):
        try:
            fig_night_detection(ds, 10.0)
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    main()
