"""Corrected evaluation of every saved (v2) model.

Fixes applied relative to ``pipeline.evaluate`` / the PI packet:

* operating thresholds are chosen on validation patients only (90 %
  sensitivity rule as before, plus Youden's J) and then applied unchanged to
  the test patients;
* every metric carries a 95 % CI from a patient-level bootstrap (B = 1000);
* prevalence-robust metrics are reported (balanced accuracy, MCC, kappa,
  LR+/LR-, DOR) and accuracy is always shown next to the always-positive
  baseline (= prevalence);
* within-patient AUC (positive and negative from the same night only) removes
  between-patient confounding;
* positives are stratified by the clean time before the window, event type,
  the window's sleep stage and the patient's OSA severity; the pooled model
  is also split by visit.

``--stage`` adds the stage-controlled re-evaluation on the new reproducible
negatives from ``analysis.infer_eval_stage``.

Usage::

    python -m analysis.eval_models            # prediction files not yet in main_metrics.csv
    python -m analysis.eval_models --force    # re-evaluate everything (e.g. after re-aggregating)
    python -m analysis.eval_models --stage    # + stage-controlled analysis
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from analysis import stats as st
from analysis.aggregate import AGG
from analysis.common import ANALYSIS_OUT, CONTEXT_LABEL, PRED_DIR, SLEEP_CODES, STAGE_LABEL, sleep_wake_only_records
from pipeline.config import config_for_run, window_tag
from pipeline.utils import get_logger, subject_key

LOG = get_logger("analysis.eval_models")
RES = ANALYSIS_OUT / "tables" / "results"
B = 1000
CLEAN_BINS = [(0, 5), (5, 15), (15, 30), (30, 60), (60, 120), (120, np.inf)]
SEVERITY = ("normal", "mild", "moderate", "severe")


def list_predictions() -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(str(PRED_DIR / "v2" / "*.parquet"))):
        m = re.match(r"(shhs1|shhs2|combined)_w(\d+)s(?:_(ft))?_(.+)$", Path(f).stem)
        if m:
            ds, w, tag, model = m.groups()
            rows.append({"dataset": ds, "window": float(w), "tag": tag or "", "model": model, "path": f})
    return pd.DataFrame(rows)


def original_report(ds: str, w: float, model: str, tag: str = "") -> Dict:
    out = config_for_run(w, ds).paths.output_dir
    if tag:
        out = Path(str(out) + f"_{tag}")
    p = out / model / "report.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _flat(prefix: str, d: Dict) -> Dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and "est" in v:
            out[f"{prefix}{k}"] = v["est"]
            out[f"{prefix}{k}_lo"] = v["lo"]
            out[f"{prefix}{k}_hi"] = v["hi"]
        elif isinstance(v, (int, float, np.floating, np.integer)):
            out[f"{prefix}{k}"] = float(v)
    return out


def evaluate_file(row: pd.Series, posmeta: pd.DataFrame, pt: pd.DataFrame) -> Dict:
    df = pd.read_parquet(row.path)
    va, te = df[df.split == "val"], df[df.split == "test"]
    thr = {"sens90": st.threshold_for_sensitivity(va.label.values, va.prob.values, 0.90),
           "youden": st.youden_threshold(va.label.values, va.prob.values)}
    res = st.evaluate(te.label.values, te.prob.values, te.record.values, thr, B=B)
    thr_t = st.threshold_for_sensitivity(te.label.values, te.prob.values, 0.90)
    tt = st.metrics_from_counts(st.threshold_counts(te.label.values, te.prob.values, thr_t))
    rep = original_report(row.dataset, row.window, row.model, row.tag)
    flat = {"dataset": row.dataset, "window": row.window, "model": row.model, "tag": row.tag,
            "n_val_windows": len(va), "n_val_patients": va.record.nunique(),
            "val_roc_auc": st.auc_mw(va.label.values, va.prob.values),   # for model selection (never test)
            **{k: res[k] for k in ("n_windows", "n_pos", "n_patients", "prevalence")},
            **_flat("", {k: res[k] for k in ("roc_auc", "pr_auc", "pr_auc_adj")}),
            "orig_roc_auc": rep.get("roc_auc"), "orig_sensitivity": rep.get("sensitivity"),
            "orig_specificity": rep.get("specificity"), "orig_accuracy": rep.get("accuracy"),
            "orig_threshold": rep.get("threshold"), "orig_n_test": rep.get("n_test_windows"),
            "testtuned_threshold": thr_t, "testtuned_sensitivity": float(tt["sensitivity"]),
            "testtuned_specificity": float(tt["specificity"])}
    for name in thr:
        r = res[f"thr_{name}"]
        flat[f"{name}_threshold"] = r["threshold"]
        flat.update(_flat(f"{name}_", {k: v for k, v in r.items() if isinstance(v, dict)}))
    for k in ("within_auc_pooled", "within_auc_mean"):
        if k in res:
            flat.update(_flat("", {k: res[k]}))
    flat["within_auc_median"] = res.get("within_auc_median")
    flat["within_n_patients"] = res.get("within_n_patients")
    per_patient = pd.DataFrame(res.get("_per_patient", {"patient": [], "auc": [], "pairs": []}))
    strat = stratify(row, te, posmeta, pt)
    return {"flat": flat, "per_patient": per_patient, "strata": strat}


def _auc_subset(y, p, g, Bs=500) -> Dict:
    if y.sum() < 20 or (1 - y).sum() < 20:
        return {"est": np.nan, "lo": np.nan, "hi": np.nan}
    r = st.evaluate(y, p, g, {}, B=Bs, within=False)
    return r["roc_auc"]


def stratify(row, te: pd.DataFrame, posmeta: pd.DataFrame, pt: pd.DataFrame) -> pd.DataFrame:
    out = []
    neg = te[te.label == 0]
    pos = te[te.label == 1].merge(posmeta[posmeta.window == row.window], on=["record", "store_index"], how="left")
    ny, npb, ng = np.zeros(len(neg)), neg.prob.values, neg.record.values

    def add(var, level, pmask):
        pp = pos[pmask]
        if not len(pp):
            return
        y = np.r_[np.ones(len(pp)), ny]
        p = np.r_[pp.prob.values, npb]
        g = np.r_[pp.record.values, ng]
        r = _auc_subset(y, p, g)
        out.append({"variable": var, "level": level, "n_pos": len(pp), **{f"auc_{k}": v for k, v in r.items()}})

    have = pos["kind"].notna()
    out.append({"variable": "coverage", "level": "positives with metadata", "n_pos": int(have.sum()),
                "auc_est": float(have.mean())})
    for lo, hi in CLEAN_BINS:
        add("clean time before window (s)", f"{lo}-{hi if np.isfinite(hi) else 'inf'}",
            have & (pos.clean_before >= lo) & (pos.clean_before < hi))
    for k in ("OA", "H", "CA", "MA"):
        add("event type", k, have & (pos.kind == k))
    for s in (0, 1, 2, 3, 5):
        add("sleep stage of window", STAGE_LABEL[s], have & (pos.stage_win == s))
    if "context" in pos:
        for c in ("arousal", "wake", "consolidated", "other"):
            add("context before event", CONTEXT_LABEL[c], have & (pos.context == c))
    add("v3-like positives", "OA/MA/H, >=15 s clean, in sleep",
        have & pos.kind.isin(["OA", "MA", "H"]) & (pos.clean_before >= 15) & pos.stage_win.isin(SLEEP_CODES))
    # severity: both classes restricted to patients of that severity
    sev = pt.set_index("record")["severity"]
    te_sev = te.record.map(sev)
    for s in SEVERITY:
        m = (te_sev == s).values
        if m.sum():
            r = _auc_subset(te.label.values[m], te.prob.values[m], te.record.values[m])
            out.append({"variable": "OSA severity (AHI3%)", "level": s, "n_pos": int(te.label.values[m].sum()),
                        "n_patients": int(te.record[m].nunique()), **{f"auc_{k}": v for k, v in r.items()}})
    if row.dataset == "combined":
        for c in ("shhs1", "shhs2"):
            m = te.record.str.startswith(c).values
            r = _auc_subset(te.label.values[m], te.prob.values[m], te.record.values[m])
            out.append({"variable": "visit (pooled model)", "level": c, "n_pos": int(te.label.values[m].sum()),
                        "n_patients": int(te.record[m].nunique()), **{f"auc_{k}": v for k, v in r.items()}})
    df = pd.DataFrame(out)
    for k in ("dataset", "window", "model", "tag"):
        df[k] = getattr(row, k)
    return df


def pairwise(preds: pd.DataFrame) -> pd.DataFrame:
    """Paired patient-bootstrap AUC differences between CNNs scored on identical windows."""
    rows = []
    cnn = ["efficientnet", "mobilenet", "vgg16", "resnet50"]
    for (ds, w), grp in preds[(preds.tag == "") & preds.model.isin(cnn)].groupby(["dataset", "window"]):
        frames = {}
        for r in grp.itertuples():
            d = pd.read_parquet(r.path)
            d = d[d.split == "test"].set_index(["record", "store_index", "is_legacy", "label"])["prob"]
            frames[r.model] = d
        res = []
        for a, b in itertools.combinations(sorted(frames), 2):
            j = pd.concat([frames[a].rename("a"), frames[b].rename("b")], axis=1, join="inner").reset_index()
            r = st.paired_auc_difference(j.label.values, j.a.values, j.b.values, j.record.values, B=B)
            res.append({"dataset": ds, "window": w, "model_a": a, "model_b": b, "n_windows": len(j), **r})
        if res:
            adj = st.holm([x["p"] for x in res])
            for x, q in zip(res, adj):
                x["p_holm"] = q
            rows.extend(res)
    return pd.DataFrame(rows)


def stage_controlled(preds: pd.DataFrame, posmeta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    sw_only = sleep_wake_only_records()   # no real staging or arousal scoring in these studies
    for r in preds[(preds.tag == "")].itertuples():
        evp = PRED_DIR / "eval_stage" / f"{r.dataset}_{window_tag(r.window)}_{r.model}.parquet"
        if not evp.exists():
            continue
        te = pd.read_parquet(r.path)
        te = te[(te.split == "test") & ~te.record.isin(sw_only)]
        ev = pd.read_parquet(evp)
        ev = ev[ev.record.isin(set(te.record))]
        pos = te[te.label == 1].merge(posmeta[posmeta.window == r.window], on=["record", "store_index"], how="inner")
        cached_neg = te[te.label == 0]

        def scen(name, pp, nn, strata=None):
            if len(pp) < 20 or len(nn) < 20:
                return
            y = np.r_[np.ones(len(pp)), np.zeros(len(nn))]
            p = np.r_[pp.prob.values, nn.prob.values]
            g = np.r_[pp.record.values, nn.record.values]
            if strata is None:
                a = st.evaluate(y, p, g, {}, B=500, within=False)["roc_auc"]
            else:
                a = st.stratified_auc(y, p, np.r_[strata[0], strata[1]], g, B=500)
            rows.append({"dataset": r.dataset, "window": r.window, "model": r.model, "scenario": name,
                         "n_pos": len(pp), "n_neg": len(nn), "auc": a["est"], "lo": a["lo"], "hi": a["hi"]})

        stage_neg = ev[ev.neg_set == "stage"]
        sleep_neg = stage_neg[stage_neg.stage.isin(SLEEP_CODES)]
        pos_sleep = pos[pos.stage_win.isin(SLEEP_CODES)]
        v3 = pos_sleep[pos_sleep.kind.isin(["OA", "MA", "H"]) & (pos_sleep.clean_before >= 15)]
        scen("1 original cached negatives", pos, cached_neg)
        scen("2 reproduced protocol negatives", pos, ev[ev.neg_set == "protocol"])
        scen("3 wake negatives only", pos, stage_neg[stage_neg.stage == 0])
        scen("4 sleep negatives only", pos, sleep_neg)
        scen("5 stage-matched (N1/N2/N3/REM)", pos_sleep, sleep_neg,
             (pos_sleep.stage_win.values, sleep_neg.stage.values))
        scen("6 stage-matched, v3-like positives", v3, sleep_neg, (v3.stage_win.values, sleep_neg.stage.values))
        scen("7 stage-matched within patient, v3-like", v3, sleep_neg,
             ((v3.record + "|" + v3.stage_win.astype(str)).values,
              (sleep_neg.record + "|" + sleep_neg.stage.astype(str)).values))
        for s in SLEEP_CODES:
            scen(f"8 stage {STAGE_LABEL[s]} only", pos_sleep[pos_sleep.stage_win == s], sleep_neg[sleep_neg.stage == s])
    return pd.DataFrame(rows)


KEYS = ["dataset", "window", "model", "tag"]


def _upsert(path: Path, new: pd.DataFrame, keys: List[str]) -> pd.DataFrame:
    """Replace the rows of ``path`` whose key matches a row of ``new``; keep the rest."""
    if path.exists() and len(new):
        old = pd.read_csv(path)
        if "tag" in old:
            old["tag"] = old["tag"].fillna("").astype(str)
        done = set(map(tuple, new[keys].drop_duplicates().astype(str).values))
        old = old[~old[keys].astype(str).apply(tuple, axis=1).isin(done)]
        new = pd.concat([old, new], ignore_index=True)
    elif path.exists():
        new = pd.read_csv(path)
    return new.sort_values(keys).reset_index(drop=True) if len(new) else new


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="e.g. shhs2_w10s")
    ap.add_argument("--force", action="store_true", help="re-evaluate files already in main_metrics.csv")
    ap.add_argument("--val-auc", action="store_true",
                    help="only back-fill val_roc_auc into main_metrics.csv from the prediction files")
    ap.add_argument("--strata-only", action="store_true",
                    help="only recompute the stratified AUCs (e.g. after adding posmeta columns)")
    args = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    preds = list_predictions()
    if args.only:
        preds = preds[preds.path.apply(lambda p: any(o in p for o in args.only))]
    if not args.force and (RES / "main_metrics.csv").exists():
        old = pd.read_csv(RES / "main_metrics.csv", keep_default_na=False)
        done = set(zip(old.dataset, old.window.astype(float), old.model, old.tag.astype(str)))
        todo = preds[[(r.dataset, r.window, r.model, r.tag) not in done for r in preds.itertuples()]]
    else:
        todo = preds
    if args.val_auc:
        mm = pd.read_csv(RES / "main_metrics.csv")
        mm["tag"] = mm["tag"].fillna("").astype(str)
        paths = {(r.dataset, r.window, r.model, r.tag): r.path for r in preds.itertuples()}
        vals = []
        for r in mm.itertuples():
            f = paths.get((r.dataset, float(r.window), r.model, r.tag))
            if f is None:
                vals.append(np.nan)
                continue
            va = pd.read_parquet(f, columns=["split", "label", "prob"]).query("split == 'val'")
            vals.append(st.auc_mw(va.label.values, va.prob.values))
        mm["val_roc_auc"] = vals
        mm.to_csv(RES / "main_metrics.csv", index=False)
        LOG.info("val_roc_auc filled for %d of %d rows", int(np.isfinite(mm.val_roc_auc).sum()), len(mm))
        return
    posmeta = pd.read_parquet(AGG / "posmeta.parquet")
    pt = pd.read_parquet(AGG / "patients.parquet")
    if args.strata_only:
        strata = []
        for r in preds.itertuples():
            LOG.info("strata %s %s %s %s", r.dataset, window_tag(r.window), r.tag, r.model)
            df = pd.read_parquet(r.path)
            strata.append(stratify(r, df[df.split == "test"], posmeta, pt))
        if strata:
            _upsert(RES / "stratified_auc.csv", pd.concat(strata, ignore_index=True), KEYS) \
                .to_csv(RES / "stratified_auc.csv", index=False)
        return
    LOG.info("%d prediction files (%d to evaluate); posmeta for %d records", len(preds), len(todo),
             posmeta.record.nunique())
    flats, strata, perpat = [], [], []
    for r in todo.itertuples():
        LOG.info("evaluating %s %s %s %s", r.dataset, window_tag(r.window), r.tag, r.model)
        out = evaluate_file(r, posmeta, pt)
        flats.append(out["flat"])
        strata.append(out["strata"])
        pp = out["per_patient"]
        if len(pp):
            pp["dataset"], pp["window"], pp["model"], pp["tag"] = r.dataset, r.window, r.model, r.tag
            perpat.append(pp)
    if flats:
        _upsert(RES / "main_metrics.csv", pd.DataFrame(flats), KEYS).to_csv(RES / "main_metrics.csv", index=False)
        _upsert(RES / "stratified_auc.csv", pd.concat(strata, ignore_index=True), KEYS) \
            .to_csv(RES / "stratified_auc.csv", index=False)
    if perpat:
        _upsert(RES / "per_patient_auc.csv", pd.concat(perpat, ignore_index=True), KEYS) \
            .to_csv(RES / "per_patient_auc.csv", index=False)
    # paired CNN comparisons: redo every (dataset, window) group that gained a newly evaluated model
    groups = set(zip(todo.dataset, todo.window))
    pw_in = preds[[(d, w) in groups for d, w in zip(preds.dataset, preds.window)]]
    if len(pw_in):
        pw = pairwise(pw_in)
        if len(pw):
            _upsert(RES / "pairwise_cnn_auc_differences.csv", pw, ["dataset", "window", "model_a", "model_b"]) \
                .to_csv(RES / "pairwise_cnn_auc_differences.csv", index=False)
    if args.stage:
        sc = stage_controlled(preds, posmeta)
        if len(sc):
            _upsert(RES / "stage_controlled_auc.csv", sc, ["dataset", "window", "model", "scenario"]) \
                .to_csv(RES / "stage_controlled_auc.csv", index=False)
    LOG.info("tables -> %s", RES)


if __name__ == "__main__":
    main()
