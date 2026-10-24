"""Scores, patient-level CIs and context strata for the corrected-design (v3) models.

pipeline.evaluate saves predictions.parquet next to each report from now on; models
evaluated before that change are re-scored here on the CPU (the GPU stays with the
running sweep) without touching their report.json.

Each v3 test window gets the metadata of its cache store (start time, sleep stage, gap
since the previous event) and the pre-event context at the window end
(common.pre_event_context: arousal / wake / consolidated / other), so the AUC can be
split the same way as for the v2 models.

Outputs
  predictions/v3/{dataset}_w{W}s_{model}.parquet
  tables/results/v3_metrics.csv       ROC-AUC [95% CI], within-patient AUC, sens/spec at the
                                      validation 90%-sensitivity threshold (from report.json)
  tables/results/v3_context_auc.csv   AUC by context; "consolidated vs consolidated" and the
                                      strictest test (also no event in the previous 120 s)

All CIs are 95% percentile intervals from B = 1000 bootstrap replicates that resample subjects
(both visits of a person together), with a fixed seed (analysis.stats.SEED).

Usage::

    python -m analysis.v3_scores
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from analysis import stats as st
from analysis.common import (ANALYSIS_OUT, PASS_DIR, PRED_DIR, SLEEP_CODES, load_pickle, pre_event_context,
                             sleep_wake_only_records)
from pipeline.config import MODEL_SPECS, config_for_run, window_tag
from pipeline.utils import get_logger, subject_key

LOG = get_logger("analysis.v3_scores")
RES = ANALYSIS_OUT / "tables" / "results"
OUT = PRED_DIR / "v3"
DATASETS = ("shhs1", "shhs2", "combined")
MODELS = ("efficientnet", "rf_mu", "mobilenet", "resnet50", "vgg16", "dcnn_scalogram")
B = 1000


def _score(model: str, cfg, rows) -> np.ndarray:
    """Probabilities for rows, in row order (CPU)."""
    out_dir = cfg.paths.model_dir(model)
    if MODEL_SPECS[model]["trainer"] == "torch":
        import torch

        from pipeline.datasets import SpectrogramDataset, make_dataloader
        from pipeline.losses import FocalLoss
        from pipeline.models import build_torch_model, load_checkpoint
        from pipeline.train import evaluate_split

        net = load_checkpoint(build_torch_model(model, cfg), out_dir / "best_model.pt", device="cpu")
        _, _, p = evaluate_split(net, make_dataloader(SpectrogramDataset(rows, cfg, augment=False), cfg, shuffle=False),
                                 torch.device("cpu"), FocalLoss())
        return np.asarray(p, dtype=np.float32)
    from pipeline.datasets import FeatureDataset

    clf = joblib.load(out_dir / "best_model.joblib")
    X, _ = FeatureDataset.load_xy(rows)
    return clf.predict_proba(X)[:, 1].astype(np.float32)


@lru_cache(maxsize=None)
def _store_meta(store_path: str) -> dict:
    return json.loads(Path(store_path).with_suffix(".json").read_text())


@lru_cache(maxsize=4096)
def _rec_context(record: str):
    f = PASS_DIR / record.split("-")[0] / f"{record}.pkl.gz"
    rec = load_pickle(f)
    return rec["arousals"], rec["hyp"]


def predictions(ds: str, w: float, model: str) -> pd.DataFrame | None:
    cfg = config_for_run(w, ds, design="v3")
    out_dir = cfg.paths.model_dir(model)
    if not (out_dir / "report.json").exists():
        return None
    dst = OUT / f"{ds}_{window_tag(w)}_{model}.parquet"
    if dst.exists():
        return pd.read_parquet(dst)
    saved = out_dir / "predictions.parquet"
    from pipeline.evaluate import load_split_rows

    rows = load_split_rows(cfg, model)["test"]
    if saved.exists():
        df = pd.read_parquet(saved).query("split == 'test'").reset_index(drop=True)
    else:
        LOG.info("re-scoring %s %s %s on CPU (%d test windows)", ds, window_tag(w), model, len(rows))
        df = pd.DataFrame({"record": [r["patient_id"] for r in rows], "split": "test",
                           "store_index": [int(r["store_index"]) for r in rows],
                           "event_type": [r.get("event_type", "") for r in rows],
                           "label": [int(r["label"]) for r in rows], "prob": _score(model, cfg, rows)})
    meta = [_store_meta(r["store_path"]) for r in rows]
    df["t_start"] = [m["t_start"][i] for m, i in zip(meta, df.store_index)]
    df["stage"] = [m["stage"][i] for m, i in zip(meta, df.store_index)]
    df["prev_gap"] = [m["prev_gap"][i] for m, i in zip(meta, df.store_index)]
    ctx = []
    for rec_id, t in zip(df.record, df.t_start):
        ar, hyp = _rec_context(rec_id)
        ctx.append(pre_event_context(float(t) + w, ar, hyp))
    df["context"] = ctx
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(dst, index=False)
    return df


def clusters(records) -> np.ndarray:
    """Bootstrap unit: the person. The combined test set holds both visits of some subjects, and
    those two recordings are not independent, so they are resampled together. For SHHS1 or SHHS2
    alone this is one recording per subject and changes nothing."""
    return np.array([subject_key(r) for r in records])


def roc_auc_ci(df: pd.DataFrame) -> dict:
    """ROC-AUC with a subject-level bootstrap 95% CI (B replicates)."""
    return st.evaluate(df.label.values, df.prob.values, clusters(df.record.values), {}, B=B, within=False)["roc_auc"]


def within_patient_auc(df: pd.DataFrame) -> float:
    """Pair-weighted mean of per-recording AUCs (recordings with >= 5 windows of each class)."""
    uniq, g = np.unique(df.record.values, return_inverse=True)
    aucs, pairs = st.within_patient_auc(df.label.values.astype(int), df.prob.values.astype(float), g, len(uniq))
    ok = pairs > 0
    return float(np.nansum(aucs[ok] * pairs[ok]) / pairs[ok].sum()) if ok.any() else np.nan


def main() -> None:
    sw_only = sleep_wake_only_records()
    metrics, strata = [], []
    for w in (10.0,):
        for ds in DATASETS:
            for model in MODELS:
                df = predictions(ds, w, model)
                if df is None:
                    continue
                df = df[~df.record.isin(sw_only)]
                rep = json.loads((config_for_run(w, ds, design="v3").paths.model_dir(model) / "report.json").read_text())
                r = roc_auc_ci(df)
                metrics.append({"dataset": ds, "window": w, "model": model, "patients": df.record.nunique(),
                                "windows": len(df), "roc_auc": r["est"], "lo": r["lo"], "hi": r["hi"],
                                "within_patient_auc": within_patient_auc(df),
                                "sensitivity_val_thr": rep["sensitivity"], "specificity_val_thr": rep["specificity"],
                                "report_roc_auc": rep["roc_auc"], "subjects": len(set(clusters(df.record)))})
                r = {"roc_auc": r}
                LOG.info("%s %s %s AUC %.3f [%.3f, %.3f]", ds, window_tag(w), model, r["roc_auc"]["est"], r["roc_auc"]["lo"],
                         r["roc_auc"]["hi"])
                pos, neg = df[df.label == 1], df[df.label == 0]
                sleep = lambda d: d[d.stage.isin(SLEEP_CODES)]
                # prev_gap is missing when no event precedes the window that night: the most
                # isolated positives, so they belong in the strictest test.
                isolated = pos.prev_gap.fillna(np.inf) >= 120 + w
                comps = {
                    "share of positives after an arousal": None,
                    "all windows (v3 test set)": (pos, neg),
                    "consolidated vs consolidated": (pos[pos.context == "consolidated"], neg[neg.context == "consolidated"]),
                    "strictest: consolidated, no event in previous 120 s": (
                        pos[(pos.context == "consolidated") & isolated], neg[neg.context == "consolidated"]),
                    "arousal-preceded positives vs consolidated negatives": (pos[pos.context == "arousal"],
                                                                             neg[neg.context == "consolidated"]),
                }
                for name, pair in comps.items():
                    if pair is None:
                        strata.append({"dataset": ds, "window": w, "model": model, "comparison": name,
                                       "auc": float((pos.context == "arousal").mean()), "lo": np.nan, "hi": np.nan,
                                       "n_pos": len(pos), "n_neg": len(neg)})
                        continue
                    pp, nn = sleep(pair[0]), sleep(pair[1])
                    if len(pp) < 20 or len(nn) < 20:
                        continue
                    y = np.r_[np.ones(len(pp)), np.zeros(len(nn))]
                    a = st.stratified_auc(y, np.r_[pp.prob.values, nn.prob.values], np.r_[pp.stage.values, nn.stage.values],
                                          clusters(np.r_[pp.record.values, nn.record.values]), B=B)
                    strata.append({"dataset": ds, "window": w, "model": model, "comparison": name, "auc": a["est"],
                                   "lo": a["lo"], "hi": a["hi"], "n_pos": len(pp), "n_neg": len(nn)})
    pd.DataFrame(metrics).to_csv(RES / "v3_metrics.csv", index=False)
    pd.DataFrame(strata).to_csv(RES / "v3_context_auc.csv", index=False)
    LOG.info("v3 tables -> %s", RES)


if __name__ == "__main__":
    main()
