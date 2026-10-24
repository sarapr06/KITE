"""Stage-matched AUC of the saved v2 models within each pre-event context.

The stratified table compares subsets of positives with *all* test negatives,
so it inherits the stage confound. Here both classes are restricted:

  positives  cached v2 positive windows of a given context (common.pre_event_context
             at the event onset), window in N1/N2/N3/REM
  negatives  the stage-labelled event-free sleep windows of analysis.infer_eval_stage,
             with their own context at the window end

and the AUC is stratified by sleep stage (stats.stratified_auc), with a
patient-level bootstrap CI. "Consolidated vs consolidated" asks whether the
model separates the 10 s before an event from event-free sleep when neither
follows an arousal or wake and both are in the same stage; "isolated consolidated"
also requires no respiratory event in the 120 s before onset, the same distance
rule the negatives obey.

Usage::

    python -m analysis.context_auc
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import stats as st
from analysis.aggregate import AGG
from analysis.common import (ANALYSIS_OUT, PASS_DIR, PRED_DIR, SLEEP_CODES, best_by_validation, load_pickle,
                             pre_event_context, sleep_wake_only_records)
from pipeline.config import window_tag
from pipeline.utils import get_logger

LOG = get_logger("analysis.context_auc")
RES = ANALYSIS_OUT / "tables" / "results"
WINDOWS = (10.0, 20.0)


def negative_contexts(records: set, windows=WINDOWS) -> pd.DataFrame:
    """Context at the end of every stage-labelled negative window of the given test records."""
    neg = []
    for w in windows:
        for f in glob.glob(str(PRED_DIR / "eval_stage" / f"*_{window_tag(w)}_*.parquet")):
            d = pd.read_parquet(f, columns=["record", "neg_set", "stage", "t_start"])
            neg.append(d[d.neg_set == "stage"].assign(window=w))
    neg = pd.concat(neg).drop_duplicates(["record", "window", "t_start"])
    neg = neg[neg.record.isin(records)]
    out = []
    for rec_id, d in neg.groupby("record"):
        f = PASS_DIR / rec_id.split("-")[0] / f"{rec_id}.pkl.gz"
        if not f.exists():
            continue
        rec = load_pickle(f)
        ctx = [pre_event_context(float(t + w), rec["arousals"], rec["hyp"]) for t, w in zip(d.t_start, d.window)]
        out.append(d.assign(context=ctx))
    return pd.concat(out, ignore_index=True)


def main() -> None:
    m = pd.read_csv(RES / "main_metrics.csv")
    m = m[m.tag.isna() | (m.tag == "")]
    posmeta = pd.read_parquet(AGG / "posmeta.parquet")
    if "context" not in posmeta:
        raise SystemExit("posmeta has no context column: re-run analysis.aggregate")
    sw_only = sleep_wake_only_records()   # stage and arousal context are not scored in these studies
    posmeta = posmeta[~posmeta.record.isin(sw_only)]
    test_recs = set(posmeta.record)
    cache = AGG / "eval_stage_negative_context.parquet"
    if cache.exists():
        negctx = pd.read_parquet(cache)
    else:
        LOG.info("computing negative-window contexts for %d test records", len(test_recs))
        negctx = negative_contexts(test_recs)
        negctx.to_parquet(cache, index=False)
    LOG.info("negatives by context: %s", negctx.groupby("window").context.value_counts().to_dict())
    rows = []
    for w in WINDOWS:
        for ds in ("shhs1", "shhs2", "combined"):
            cand = m[(m.dataset == ds) & (m.window == w) & m.model.isin(["efficientnet", "mobilenet", "vgg16", "resnet50", "rf_mu"])]
            if not len(cand):
                continue
            for model in [best_by_validation(cand[cand.model != "rf_mu"]).model.iloc[0], "rf_mu"]:
                pf = PRED_DIR / "v2" / f"{ds}_{window_tag(w)}_{model}.parquet"
                ef = PRED_DIR / "eval_stage" / f"{ds}_{window_tag(w)}_{model}.parquet"
                if not (pf.exists() and ef.exists()):
                    continue
                te = pd.read_parquet(pf)
                te = te[(te.split == "test") & (te.label == 1) & ~te.record.isin(sw_only)]
                pos = te.merge(posmeta[posmeta.window == w], on=["record", "store_index"], how="inner")
                pos = pos[pos.stage_win.isin(SLEEP_CODES)]
                ev = pd.read_parquet(ef)
                ev = ev[(ev.neg_set == "stage") & ev.stage.isin(SLEEP_CODES) & ev.record.isin(set(te.record))]
                ev = ev.merge(negctx[negctx.window == w][["record", "t_start", "context"]], on=["record", "t_start"],
                              how="left")
                for pc, nc, label in (("all", "all", "all sleep vs all sleep"),
                                      ("consolidated", "consolidated", "consolidated vs consolidated"),
                                      ("isolated", "consolidated", "isolated consolidated vs consolidated"),
                                      ("arousal", "consolidated", "arousal-preceded vs consolidated"),
                                      ("arousal", "arousal", "arousal-preceded vs arousal-preceded")):
                    if pc == "isolated":   # no event in the previous 120 s either: same distance rule as the negatives
                        pp = pos[(pos.context == "consolidated") & (pos.gap_prev >= 120)]
                    else:
                        pp = pos if pc == "all" else pos[pos.context == pc]
                    nn = ev if nc == "all" else ev[ev.context == nc]
                    if len(pp) < 20 or len(nn) < 20:
                        continue
                    y = np.r_[np.ones(len(pp)), np.zeros(len(nn))]
                    p = np.r_[pp.prob.values, nn.prob.values]
                    g = np.r_[pp.record.values, nn.record.values]
                    strata = np.r_[pp.stage_win.values, nn.stage.values]
                    a = st.stratified_auc(y, p, strata, g, B=500)
                    rows.append({"dataset": ds, "window": w, "model": model, "comparison": label,
                                 "n_pos": len(pp), "n_neg": len(nn), "patients": len(set(g)),
                                 "auc": a["est"], "lo": a["lo"], "hi": a["hi"]})
                    LOG.info("%s %s %s %-38s AUC %.3f [%.3f, %.3f] (%d pos, %d neg)", ds, window_tag(w), model, label,
                             a["est"], a["lo"], a["hi"], len(pp), len(nn))
    pd.DataFrame(rows).to_csv(RES / "context_stage_matched_auc.csv", index=False)


if __name__ == "__main__":
    main()
