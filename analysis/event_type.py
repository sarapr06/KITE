"""Strictest test by event type: obstructive apnea against hypopnea (E30).

v3 positives are obstructive or mixed apneas and hypopneas (central apneas are never positives); about 95% are
hypopneas, which SHHS scores with a 4% oxygen drop. This splits the strictest test (E15 definition: sleep only,
consolidated, no event in the previous 120 s, within-stage AUC against the same consolidated negatives, person
bootstrap) by the type of the positive's event:

  chin_effnet     the v3 chin EfficientNet, windows at onset (paper_analysis/predictions/v3) and 5 s before
                  (predictions/v3_horizon5)
  small_<config>  the E22 small models (modality_ablation/cohorts2, train_h 0, seed-averaged), windows at onset and
                  with the positives 5 s earlier. The event type of a positive is that of the scored event whose
                  onset is its window end plus the gap (within 0.1 s; the 64-Hz window grid differs slightly
                  from the EMG grid of the EfficientNet windows).

Apnea = OA + MA (MA is a handful of windows). Recordings scored sleep/wake only are left out, as everywhere.

    python -m analysis.event_type
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis import modality_cohort as mc
from analysis.common import ANALYSIS_OUT, parse_annotations_full, sleep_wake_only_records
from analysis.modality_reeval import isolated, within_stage
from analysis.modality_signals import frames
from pipeline.config import PROJECT_ROOT, config_for_run
from pipeline.io import annotation_for

OUT = PROJECT_ROOT / "pipeline_outputs" / "event_type"
PRED = ANALYSIS_OUT / "predictions"
SMALL = ("emg", "resp", "spo2", "eeg", "all")
TYPES = {"apnea (OA, MA)": ("OA", "MA"), "hypopnea": ("H",)}


def onset_kinds(records, cohort: str) -> dict:
    """record -> (sorted event onsets, their kinds) of the scored respiratory events."""
    cfg = config_for_run(mc.WINDOW, cohort, design="v3")
    out = {}
    for r in records:
        ev = sorted(parse_annotations_full(annotation_for(r, cfg)).resp, key=lambda e: e.start)
        out[r] = (np.array([e.start for e in ev]), np.array([e.kind for e in ev]))
    return out


def kind_at(d: pd.DataFrame, onsets: dict, gap: float) -> np.ndarray:
    """Event type of each positive in d (window end + gap = onset), "normal" for negatives, None if no match."""
    out = np.full(len(d), "normal", dtype=object)
    for i in np.flatnonzero(d.label.values == 1):
        st_, kd = onsets[d.record.values[i]]
        t = d.t_start.values[i] + mc.WINDOW + gap
        j = int(np.argmin(np.abs(st_ - t))) if len(st_) else -1
        out[i] = kd[j] if j >= 0 and abs(st_[j] - t) < 0.1 else None
    return out


def strict(d: pd.DataFrame) -> list[tuple[str, dict]]:
    """Strictest AUC for all positives and per event type (d has label, prob, stage, prev_gap, context, event_type)."""
    pos, neg = d[d.label == 1], d[d.label == 0]
    cons_neg = neg[neg.context == "consolidated"]
    sp = pos[(pos.context == "consolidated") & isolated(pos)]
    out = [("all events", within_stage(sp, cons_neg))]
    out += [(name, within_stage(sp[sp.event_type.isin(kinds)], cons_neg)) for name, kinds in TYPES.items()]
    return out


def main() -> None:
    sw = sleep_wake_only_records()
    rows = []
    for cohort in ("shhs1", "shhs2"):
        p0 = pd.read_parquet(PRED / "v3" / f"{cohort}_w10s_efficientnet.parquet")
        p0 = p0[(p0.split == "test") & ~p0.record.isin(sw)]
        p5 = pd.read_parquet(PRED / "v3_horizon5" / f"{cohort}_w10s_efficientnet.parquet")
        p5 = p5[(p5.split == "test") & ~p5.record.isin(sw)]
        d5 = pd.concat([p5[p5.label == 1], p0[p0.label == 0]], ignore_index=True)
        for h, d in ((0.0, p0), (5.0, d5)):
            rows += [{"cohort": cohort, "model": "chin_effnet", "horizon_sec": h, "events": k, **r} for k, r in strict(d)]

        sc = pd.read_parquet(mc.ROOT / cohort / "scores.parquet")
        sc = sc[(sc.train_h == 0) & ~sc.record.isin(sw)]
        meta, meta_h = mc.test_meta(sorted({mc.cache_dir(cohort) / f"{r}.npz" for r in sc.record.unique()}))
        onsets = onset_kinds(sorted(sc.record.unique()), cohort)
        for name in SMALL:
            d0, dh = frames(sc, meta, meta_h, name)
            for h, d in ((0.0, d0), (5.0, dh)):
                d = d.assign(event_type=kind_at(d, onsets, h))
                miss = int(((d.label == 1) & pd.isna(d.event_type)).sum())
                if miss:
                    print(f"{cohort} {name} h={h:g}: {miss} positives without an event type (left out)", flush=True)
                rows += [{"cohort": cohort, "model": f"small_{name}", "horizon_sec": h, "events": k_, **r,
                          "positives_without_type": miss} for k_, r in strict(d)]
        for r in rows[-(2 + 2 * len(SMALL)) * 3:]:
            if r["cohort"] == cohort:
                print(f"{cohort} {r['model']} h={r['horizon_sec']:g} {r['events']}: {r['auc']:.3f} "
                      f"[{r['lo']:.3f}-{r['hi']:.3f}] n_pos {r['n_pos']}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "event_type_auc.csv", index=False)
    print(f"wrote {OUT / 'event_type_auc.csv'}", flush=True)


if __name__ == "__main__":
    main()
