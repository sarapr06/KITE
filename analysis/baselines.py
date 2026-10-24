"""Negative-control baselines under the original (v2) sampling protocol.

How much of the reported discrimination could a trivially simple model reach?
Windows reproduce the v2 design at 10 s: positives are exactly the cached v2
positive windows (event index from the pass), negatives are the pipeline's own
negative sampler with a fixed seed (same distribution as the cached ones).

  stage only           one-hot sleep stage of the window (W, N1, N2, N3, REM)
  RMS only             log10 window RMS (uV) -- absolute level
  sEMG features        the 33 features of analysis.semg_features (log where skewed)
  features + stage

Logistic regressions (class-balanced) are fitted on validation-split patients
and tested on test-split patients; AUCs carry patient-bootstrap 95% CIs.
Within-stage AUCs show what remains once stage cannot help.

Usage::

    python -m analysis.baselines
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from analysis import stats as st
from analysis.common import ANALYSIS_OUT, PASS_DIR, SLEEP_CODES, STAGE_LABEL, load_pickle, sleep_wake_only_records, window_stage
from analysis.semg_features import NAMES as FEAT
from pipeline.utils import get_logger

LOG = get_logger("analysis.baselines")
TAB = ANALYSIS_OUT / "tables" / "results"
LOGF = {"VAR", "WL", "IEMG", "SSI", "TTP", "TM3", "PRHL", "RMS", "MAV", "SD", "LOG", "AAC", "DASDV", "V3",
        "MMAV1", "MMAV2", "EMAV", "EWL"}


def collect(split_key: str) -> pd.DataFrame:
    rows = []
    sw_only = sleep_wake_only_records()   # every sleep epoch "N2" in these studies: stage carries no information
    for f in sorted(glob.glob(str(PASS_DIR / "*" / "*.pkl.gz"))):
        if Path(f).name.replace(".pkl.gz", "") in sw_only:
            continue
        rec = load_pickle(f)
        if rec["split_own"] != split_key:
            continue
        ev, hyp = rec["events"], rec["hyp"]
        ks = rec["posmap"][10.0]
        X = rec["feat_pre10"][ks]
        ok = np.isfinite(X).all(1)
        st_pos = np.array([window_stage(hyp, t - 10, t)[0] for t in ev["onset"][ks]], int)
        neg = rec["neg10"]
        nm = neg["set"] == "protocol"
        df = pd.DataFrame(np.vstack([X[ok], neg["feat"][nm]]), columns=FEAT)
        df["label"] = np.r_[np.ones(ok.sum()), np.zeros(nm.sum())].astype(int)
        df["stage"] = np.r_[st_pos[ok], neg["stage"][nm].astype(int)]
        df["record"] = rec["record"]
        df["cohort"] = rec["cohort"]
        rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _design(df: pd.DataFrame, kind: str) -> np.ndarray:
    feats = df[FEAT].astype(float).copy()
    for c in LOGF & set(FEAT):
        feats[c] = np.log10(np.maximum(feats[c], 1e-12))
    stage = OneHotEncoder(categories=[[-1, 0, 1, 2, 3, 5]], handle_unknown="ignore", sparse_output=False) \
        .fit_transform(df[["stage"]].values)
    if kind == "stage only":
        return stage
    if kind == "RMS only":
        return feats[["RMS"]].values
    if kind == "sEMG features":
        return feats.values
    return np.hstack([feats.values, stage])


def main() -> None:
    LOG.info("collecting validation (fit) and test windows from the pass")
    fit, test = collect("val"), collect("test")
    LOG.info("fit %d windows (%d patients); test %d windows (%d patients)", len(fit), fit.record.nunique(),
             len(test), test.record.nunique())
    rows = []
    for cohort in ("shhs1", "shhs2"):
        a, b = fit[fit.cohort == cohort], test[test.cohort == cohort]
        if len(a) < 200 or len(b) < 200:
            continue
        for kind in ("stage only", "RMS only", "sEMG features", "features + stage"):
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
            Xa, Xb = np.nan_to_num(_design(a, kind)), np.nan_to_num(_design(b, kind))
            model.fit(Xa, a.label.values)
            p = model.predict_proba(Xb)[:, 1]
            res = st.evaluate(b.label.values, p, b.record.values, {}, B=1000, within=True)
            row = {"cohort": cohort, "model": kind, "test_patients": b.record.nunique(), "test_windows": len(b),
                   "prevalence": b.label.mean(), "roc_auc": res["roc_auc"]["est"], "lo": res["roc_auc"]["lo"],
                   "hi": res["roc_auc"]["hi"],
                   "within_patient_auc": res.get("within_auc_pooled", {}).get("est", np.nan)}
            sl = b.stage.isin(SLEEP_CODES).values
            sm = st.stratified_auc(b.label.values[sl], p[sl], b.stage.values[sl], b.record.values[sl], B=500)
            row.update({"stage_matched_auc": sm["est"], "sm_lo": sm["lo"], "sm_hi": sm["hi"]})
            rows.append(row)
            LOG.info("%s %-16s AUC %.3f [%.3f, %.3f]  stage-matched %.3f", cohort, kind, row["roc_auc"],
                     row["lo"], row["hi"], row["stage_matched_auc"])
        mix = []
        for lab, d in (("positives (cached)", b[b.label == 1]), ("negatives (protocol)", b[b.label == 0])):
            vc = d.stage.map(STAGE_LABEL).value_counts(normalize=True)
            mix.append({"cohort": cohort, "class": lab, **{k: round(100 * v, 1) for k, v in vc.items()}})
        pd.DataFrame(mix).to_csv(TAB / f"stage_mix_{cohort}.csv", index=False)
    pd.DataFrame(rows).to_csv(TAB / "baselines_negative_control.csv", index=False)


if __name__ == "__main__":
    main()
