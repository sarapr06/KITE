"""Chin-EMG models re-trained on windows that end before onset (E23, E25) and on arousal-matched windows (E24).

Every run uses the v3 recipe of scripts/run_v3_sweep.py (5 epochs, batch 64, lr 5e-5, focal loss, best epoch by
validation PR-AUC, set_seed(42); the random forest refits with its v3 settings) and the cohort's v3 patient split;
only the training windows (and, for the extra runs, the seed) change. A variant is a kind plus an optional seed:

  h0rerun   the v3 training windows again: how far a re-run alone moves the AUC (MPS training is not
            bit-reproducible), the yardstick for the others
  h<h>      every training/validation positive replaced by its window ending h s before onset
            (analysis.v3_horizon.build_record; a positive that breaks a v3 rule there is dropped;
            negatives unchanged)
  ctx       arousal-matched windows: pipeline.windows_v3 with context = common.pre_event_context at the
            window end, so every positive is paired with a negative of the same stage *and* the same
            preceding context (arousal / wake / consolidated / other); seed design string "v3ctx";
            train, validation and test windows all rebuilt (STFT only)
  <kind>_s<k>  the same with set_seed(k) instead of 42

Test sets: the v3 test windows at onset ("v3"), the same with positives h s before onset ("v3h<h>",
cache/v3_horizon<h>, same negatives), and the arousal-matched test windows ("ctx"). The original v3
checkpoint ("orig") is scored on the sets it was not already scored on (its v3 and v3h<h> scores are the
saved ones). Evaluation as analysis.v3_horizon (recordings scored sleep/wake only are left out); paired
differences against the original checkpoint on the same windows share one subject bootstrap per cohort
(B = 1000). Where a kind has several seeds, the seed-averaged scores ("<kind>_avg") are also compared:
h<h>_avg against h0rerun_avg on v3h<h> is the effect of the training target with training noise averaged
out. Holm over the whole paired file.

Outputs
  cache/v3_retrain/<kind>/<cohort>/w10s/<family>/                      window stores (+ build logs)
  pipeline_outputs/v3_retrain/<variant>/<cohort>/w10s/<model>/        checkpoint, train_log.csv
  pipeline_outputs/v3_retrain/predictions/<cohort>_<model>_<variant>_<testset>.parquet
  pipeline_outputs/v3_retrain/retrain_metrics.csv, retrain_paired.csv, retrain_seeds.csv, ctx_counts.csv

    python -m analysis.retrain_cnn --phase build --cohort shhs2 --kinds h5 ctx --families stft --workers 6
    python -m analysis.retrain_cnn --phase train --cohort shhs2 --model efficientnet --variant h5 --device mps
    python -m analysis.retrain_cnn --phase score --cohort shhs2 --model efficientnet --device mps
    python -m analysis.retrain_cnn --phase eval
"""
from __future__ import annotations

import argparse
import json
import re
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial

import numpy as np
import pandas as pd

from analysis import stats as st
from analysis.common import SLEEP_CODES, pre_event_context, sleep_wake_only_records
from analysis.v3_horizon import (ALL, STRICT, W, _change, build_record, h0_dir, h0_predictions, isolated,
                                 positive_rows, pred_dir, score, test_rows)
from analysis.v3_scores import B, _rec_context, clusters, roc_auc_ci
from pipeline.cache_io import write_patient_store
from pipeline.config import MODEL_SPECS, PROJECT_ROOT, config_for_run, window_tag
from pipeline.io import annotation_for, load_channels, parse_annotations
from pipeline.io.annotations import parse_hypnogram
from pipeline.preprocess_v3 import _encode
from pipeline.utils import set_seed
from pipeline.windows_v3 import extract_windows_v3, stable_seed

MODELS = ("efficientnet", "mobilenet", "resnet50", "vgg16", "dcnn_scalogram", "rf_mu")
CACHE_R = PROJECT_ROOT / "cache" / "v3_retrain"
OUT_R = PROJECT_ROOT / "pipeline_outputs" / "v3_retrain"
PRED_R = OUT_R / "predictions"
COHORTS = ("shhs1", "shhs2")
DEFAULT_SEED = 42
AROUSAL = "arousal-preceded positives vs consolidated negatives"
CTX_AROUSAL = "arousal-preceded positives vs arousal-preceded negatives"
CTX_STRATA = "all windows, within stage and context"


def fam(model: str) -> str:
    return MODEL_SPECS[model]["family"]


def parse_variant(variant: str) -> tuple[str, float, int]:
    """'h5_s1' -> ('h5', 5.0, 1); 'h0rerun' -> ('h0rerun', 0.0, 42); 'ctx' -> ('ctx', 0.0, 42)."""
    m = re.fullmatch(r"(h0rerun|ctx|h(\d+(?:\.\d+)?))(?:_s(\d+))?", variant)
    if not m:
        raise ValueError(f"unknown variant {variant}")
    return m.group(1), float(m.group(2) or 0.0), int(m.group(3)) if m.group(3) else DEFAULT_SEED


def store_dir(kind: str, cohort: str, family: str = "stft"):
    return CACHE_R / kind / cohort / window_tag(W) / family


def split_of(cohort: str) -> dict:
    return json.loads(config_for_run(W, cohort, design="v3").paths.split_path.read_text())


def variant_cfg(variant: str, cohort: str, device: str = "mps"):
    cfg = config_for_run(W, cohort, design="v3")
    if variant != "orig":
        cfg.paths.output_dir = OUT_R / variant / cohort / window_tag(W)
    cfg.train.epochs, cfg.train.batch_size, cfg.train.lr = 5, 64, 5e-5
    cfg.train.device, cfg.train.resume = device, False
    return cfg


# --- build -----------------------------------------------------------------

def build_ctx_record(record: str) -> dict:
    """Arousal-matched v3 windows of one recording, STFT-encoded as pipeline.preprocess_v3."""
    cohort = record.split("-")[0]
    out = {"record": record}
    try:
        cfg = config_for_run(W, cohort, design="v3")
        ann = annotation_for(record, cfg)
        events, hyp = parse_annotations(ann), parse_hypnogram(ann)
        emg, fs = load_channels(cfg.paths.edf_dir / f"{record}.edf", ("emg",), cfg)["emg"]
        ar, hyp_pass = _rec_context(record)
        ctx = lambda t: pre_event_context(t, ar, hyp_pass)
        wins = extract_windows_v3(len(emg), fs, events, hyp, cfg, np.random.default_rng(stable_seed(record, W, "v3ctx")),
                                  context=ctx)
        contexts = [ctx(x.t_start + W) for x in wins]
        if wins:
            extra = {"design": "v3ctx", "t_start": [round(x.t_start, 4) for x in wins], "stage": [int(x.stage) for x in wins],
                     "prev_gap": [None if not np.isfinite(x.prev_gap) else round(x.prev_gap, 3) for x in wins],
                     "context": contexts}
            write_patient_store(store_dir("ctx", cohort), record, [_encode("stft", emg[x.start_idx:x.end_idx], fs, cfg)
                                                                   for x in wins],
                                [x.label for x in wins], [x.event_type for x in wins], window_sec=W, extra=extra)
        pos = [c for x, c in zip(wins, contexts) if x.label == 1]
        m0 = json.loads((h0_dir(cohort, "stft") / f"{record}.json").read_text())
        pos0 = [ctx(t + W) for t, lab in zip(m0["t_start"], m0["labels"]) if lab == 1]
        out.update(n_pos=len(pos), n_pos_v3=len(pos0),
                   **{f"pos_{c}": pos.count(c) for c in ("arousal", "wake", "consolidated", "other")},
                   **{f"pos_v3_{c}": pos0.count(c) for c in ("arousal", "wake", "consolidated", "other")})
    except Exception as exc:  # logged per record
        out["error"] = f"{exc}\n{traceback.format_exc()}"
    return out


def _log_path(kind: str, cohort: str, families=("stft",)):
    """One log per kind and family set (the first runs built STFT only, logged as build_log.jsonl)."""
    tag = "" if tuple(families) == ("stft",) else "_" + "+".join(families)
    return CACHE_R / kind / cohort / f"build_log{tag}.jsonl"


def _done(path) -> set:
    if not path.exists():
        return set()
    return {r["record"] for r in map(json.loads, path.read_text().splitlines()) if "error" not in r}


def _run_pool(kind: str, cohort: str, fn, records, workers: int, families=("stft",)) -> None:
    log = _log_path(kind, cohort, families)
    done = _done(log)
    todo = [r for r in records if r not in done]
    print(f"build {kind} {'+'.join(families)} {cohort}: {len(todo)} records ({len(done)} already built)", flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log, "a") as fh, ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fn, r) for r in todo]
        for k, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            if "error" in res:
                print(f"[{k}/{len(todo)}] {res['record']} ERROR {res['error'].splitlines()[0]}", flush=True)
            elif k % 200 == 0 or k == len(todo):
                print(f"[{k}/{len(todo)}] {kind} {res['record']} ({time.time() - t0:.0f}s)", flush=True)


def _build_shifted(record: str, h: float, families) -> dict:
    return build_record(record, h, out_root=CACHE_R / f"h{h:g}", families=tuple(families))


def build(cohort: str, kinds, families, workers: int, limit: int) -> None:
    have = {p.stem for p in h0_dir(cohort, "stft").glob("*.json")}  # the split also lists records without a v3 store
    split = split_of(cohort)
    pick = lambda ids: [r for r in sorted(ids) if r in have][: limit or None]
    for kind in kinds:
        if kind == "ctx":
            _run_pool("ctx", cohort, build_ctx_record, pick(split["train"]) + pick(split["val"]) + pick(split["test"]),
                      workers)
        else:
            h = parse_variant(kind)[1]
            _run_pool(kind, cohort, partial(_build_shifted, h=h, families=tuple(families)),
                      pick(split["train"]) + pick(split["val"]), workers, tuple(families))


# --- rows ------------------------------------------------------------------

def _store_rows(kind: str, cohort: str, records, family: str = "stft") -> list:
    rows = []
    for rec in records:
        p = store_dir(kind, cohort, family) / f"{rec}.json"
        if not p.exists():
            continue
        m = json.loads(p.read_text())
        rows += [{"patient_id": rec, "label": int(lab), "event_type": et, "npy_path": "",
                  "store_path": str(p.with_suffix(".npy")), "store_index": j}
                 for j, (lab, et) in enumerate(zip(m["labels"], m["event_types"]))]
    return rows


def splits_for(model: str, variant: str, cohort: str, limit: int = 0) -> dict:
    from pipeline.evaluate import load_split_rows

    kind = parse_variant(variant)[0]
    base = load_split_rows(config_for_run(W, cohort, design="v3"), model)
    if limit:
        keep = {k: set(sorted({r["patient_id"] for r in v})[:limit]) for k, v in base.items()}
        base = {k: [r for r in v if r["patient_id"] in keep[k]] for k, v in base.items()}
    recs = {k: sorted({r["patient_id"] for r in v}) for k, v in base.items()}
    if kind == "h0rerun":
        return base
    if kind == "ctx":
        if fam(model) != "stft":
            raise ValueError("arousal-matched windows are built for STFT models only")
        return {k: _store_rows("ctx", cohort, recs[k]) for k in base}
    return {k: [r for r in base[k] if r["label"] == 0] + _store_rows(kind, cohort, recs[k], fam(model))
            if k != "test" else base[k] for k in base}


# --- train and score --------------------------------------------------------

def _trained(cfg, model: str) -> bool:
    return (cfg.paths.model_dir(model) / "train_log.csv").exists()


def train(cohort: str, model: str, variant: str, device: str, limit: int) -> None:
    from pipeline.train import train_sklearn, train_torch

    cfg = variant_cfg(variant, cohort, device)
    if limit:
        cfg.paths.output_dir = OUT_R / "smoke" / variant / cohort / window_tag(W)
        cfg.train.epochs = 1
    if _trained(cfg, model):
        print(f"{cohort} {model} {variant}: already trained", flush=True)
        return
    splits = splits_for(model, variant, cohort, limit)
    for k, v in splits.items():
        print(f"{cohort} {model} {variant} {k}: {len(v)} windows, {sum(r['label'] for r in v)} positive, "
              f"{len({r['patient_id'] for r in v})} recordings", flush=True)
    set_seed(parse_variant(variant)[2])
    t0 = time.time()
    given = {"train": splits["train"], "val": splits["val"], "test": []}
    if MODEL_SPECS[model]["trainer"] == "torch":
        train_torch(model, cfg, splits=given)
    else:
        train_sklearn(model, cfg, splits=given)
    print(f"{cohort} {model} {variant}: trained in {time.time() - t0:.0f}s", flush=True)


def _ctx_meta(cohort: str, records) -> pd.DataFrame:
    parts = []
    for rec in records:
        p = store_dir("ctx", cohort) / f"{rec}.json"
        if not p.exists():
            continue
        m = json.loads(p.read_text())
        parts.append(pd.DataFrame({"record": rec, "store_index": np.arange(m["count"]), "event_type": m["event_types"],
                                   "label": m["labels"], "t_start": m["t_start"], "stage": m["stage"],
                                   "prev_gap": pd.Series(m["prev_gap"], dtype=float), "context": m["context"]}))
    return pd.concat(parts, ignore_index=True)


def pred_path(cohort: str, model: str, variant: str, testset: str, tag: str = ""):
    return PRED_R / f"{cohort}_{model}_{variant}_{testset}{tag}.parquet"


def variants_of(cohort: str, model: str, smoke: bool = False) -> list:
    root = OUT_R / "smoke" if smoke else OUT_R
    found = [p.parents[3].name for p in root.glob(f"*/{cohort}/{window_tag(W)}/{model}/train_log.csv")]
    return sorted(v for v in found if v != "smoke")


def score_all(cohort: str, model: str, device: str, limit: int = 0) -> None:
    """Every trained variant (and the original) of one model on the v3, v3h<h> and arousal-matched test windows."""
    PRED_R.mkdir(parents=True, exist_ok=True)
    rows0 = test_rows(cohort, model)
    if limit:
        keep = set(sorted({r["patient_id"] for r in rows0})[:limit])
        rows0 = [r for r in rows0 if r["patient_id"] in keep]
    recs = sorted({r["patient_id"] for r in rows0})
    tag = "_smoke" if limit else ""
    variants = variants_of(cohort, model, bool(limit))
    horizons = sorted({5.0} | {parse_variant(v)[1] for v in variants if parse_variant(v)[1] > 0})
    with_ctx = any(parse_variant(v)[0] == "ctx" for v in variants)
    d0 = h0_predictions(cohort, model)
    d0 = d0[d0.record.isin(recs)].reset_index(drop=True)
    key = {(r["patient_id"], int(r["store_index"])): i for i, r in enumerate(rows0)}
    ctx_rows = _store_rows("ctx", cohort, recs) if with_ctx else []
    for variant in ["orig"] + variants:
        cfg = variant_cfg(variant, cohort, device)
        if limit and variant != "orig":
            cfg.paths.output_dir = OUT_R / "smoke" / variant / cohort / window_tag(W)
        todo = {}
        if variant != "orig":
            todo["v3"] = None
            todo.update({f"v3h{h:g}": h for h in horizons})
        if ctx_rows:
            todo["ctx"] = None
        todo = {t: h for t, h in todo.items() if not pred_path(cohort, model, variant, t, tag).exists()}
        if not todo:
            continue
        s0 = None
        if variant != "orig":
            p0 = score(model, cfg, rows0, device)
            s0 = d0.assign(prob=[p0[key[k]] for k in zip(d0.record, d0.store_index)])
        for t, h in todo.items():
            if t == "v3":
                df = s0
            elif t == "ctx":
                df = _ctx_meta(cohort, recs).assign(prob=score(model, cfg, ctx_rows, device))
            else:
                dh = pd.read_parquet(pred_dir(h) / f"{cohort}_{window_tag(W)}_{model}.parquet")
                dh = dh[dh.record.isin(recs)].reset_index(drop=True)
                rows_h = positive_rows(rows0, model, h)
                pos = dh[dh.label == 1].set_index(["record", "store_index"])
                pos = pos.loc[[(r["patient_id"], int(r["store_index"])) for r in rows_h]].reset_index()
                pos = pos.assign(prob=score(model, cfg, rows_h, device))
                neg = dh[dh.label == 0].drop(columns="prob").merge(s0[["record", "store_index", "label", "prob"]],
                                                                    on=["record", "store_index", "label"],
                                                                    validate="one_to_one")
                df = pd.concat([pos, neg], ignore_index=True)
            df.to_parquet(pred_path(cohort, model, variant, t, tag), index=False)
            print(f"scored {cohort} {model} {variant} on {t}: {len(df)} windows", flush=True)


# --- evaluate ---------------------------------------------------------------

def load_pred(cohort: str, model: str, variant: str, testset: str, tag: str = "") -> pd.DataFrame | None:
    if variant == "orig" and testset == "v3":
        d = h0_predictions(cohort, model)
    elif variant == "orig" and testset.startswith("v3h"):
        d = pd.read_parquet(pred_dir(float(testset[3:])) / f"{cohort}_{window_tag(W)}_{model}.parquet")
    else:
        p = pred_path(cohort, model, variant, testset, tag)
        if not p.exists():
            return None
        d = pd.read_parquet(p)
    return d[~d.record.isin(sleep_wake_only_records())].reset_index(drop=True)


def comparisons(d: pd.DataFrame, testset: str) -> dict:
    """name -> (positives, negatives, stratify-by) for one scored test set."""
    sleep = lambda x: x[x.stage.isin(SLEEP_CODES)]
    pos, neg = d[d.label == 1], d[d.label == 0]
    cons = neg[neg.context == "consolidated"]
    out = {ALL: (pos, neg, None),
           "consolidated vs consolidated": (sleep(pos[pos.context == "consolidated"]), sleep(cons), "stage"),
           STRICT: (sleep(pos[(pos.context == "consolidated") & isolated(pos)]), sleep(cons), "stage"),
           AROUSAL: (sleep(pos[pos.context == "arousal"]), sleep(cons), "stage")}
    if testset == "ctx":
        out[CTX_STRATA] = (sleep(pos), sleep(neg), "stage_context")
        out[CTX_AROUSAL] = (sleep(pos[pos.context == "arousal"]), sleep(neg[neg.context == "arousal"]), "stage")
    return out


def label(name: str) -> str:
    return "all windows (plain ROC-AUC)" if name == ALL else name


def _strata(df: pd.DataFrame, by: str) -> np.ndarray:
    return df.stage.values if by == "stage" else (df.stage.astype(str) + "|" + df.context.astype(str)).values


def _auc(pp, nn, by, b=B):
    if by is None:
        return roc_auc_ci(pd.concat([pp, nn]))
    yy = np.r_[np.ones(len(pp)), np.zeros(len(nn))]
    return st.stratified_auc(yy, np.r_[pp.prob.values, nn.prob.values], _strata(pd.concat([pp, nn]), by),
                             clusters(np.r_[pp.record.values, nn.record.values]), B=b)


def _paired(a: pd.DataFrame, b: pd.DataFrame, testset: str, Wb, uniq) -> list:
    """AUC(b) - AUC(a) for every comparison on the same windows."""
    out = []
    ca, cb = comparisons(a, testset), comparisons(b, testset)
    for name in cb:
        if name in (AROUSAL, "consolidated vs consolidated"):
            continue
        (pa, na, by), (pb, nb, _) = ca[name], cb[name]
        if len(pb) < 20 or len(nb) < 20:
            continue
        da, db = pd.concat([pa, na]), pd.concat([pb, nb])
        if by == "stage_context":
            da, db = da.assign(stage=_strata(da, by)), db.assign(stage=_strata(db, by))
        c = _change(da, db, by is not None, Wb, uniq)
        out.append({"comparison": label(name), "auc_original": c["auc_h0"], "auc_retrained": c["auc_h"],
                    "change": c["change"], "lo": c["lo"], "hi": c["hi"], "p": c["p"], "n_pos": c["n_pos_h"],
                    "n_neg": c["n_neg"], "B": c["B"]})
    return out


def _seed_average(frames: list) -> pd.DataFrame:
    keys = ["record", "store_index", "label"]
    base = frames[0].drop(columns="prob")
    probs = pd.concat([f[keys + ["prob"]] for f in frames]).groupby(keys, as_index=False).prob.mean()
    return base.merge(probs, on=keys, validate="one_to_one")


def evaluate(tag: str = "") -> None:
    rows, pairs, seeds = [], [], []

    def testsets(c, m, v):
        pre = f"{c}_{m}_{v}_"
        return [p.name[len(pre):-len(f"{tag}.parquet")] for p in PRED_R.glob(f"{pre}*{tag}.parquet")
                if (tag or not p.name.endswith("_smoke.parquet")) and parse_ok(p.name[len(pre):-len(f"{tag}.parquet")])]

    parse_ok = lambda t: t == "v3" or t == "ctx" or re.fullmatch(r"v3h\d+(\.\d+)?", t) is not None
    for cohort in COHORTS:
        for model in MODELS:
            variants = variants_of(cohort, model, bool(tag))
            if not variants:
                continue
            sets = sorted({t for v in variants for t in testsets(cohort, model, v)})
            preds = {("orig", t): load_pred(cohort, model, "orig", t, tag) for t in sets}
            preds.update({(v, t): load_pred(cohort, model, v, t, tag) for v in variants for t in sets})
            preds = {k: d for k, d in preds.items() if d is not None}
            recs = sorted(set().union(*[set(d.record) for (v, _), d in preds.items() if v != "orig"]))
            preds = {k: d[d.record.isin(recs)].reset_index(drop=True) for k, d in preds.items()}
            kinds = {}
            for v in variants:
                kinds.setdefault(parse_variant(v)[0], []).append(v)
            for kind, vs in kinds.items():  # seed averages of kinds trained with several seeds
                if len(vs) < 2:
                    continue
                for t in sets:
                    fr = [preds[(v, t)] for v in vs if (v, t) in preds]
                    if len(fr) != len(vs):
                        continue
                    preds[(f"{kind}_avg", t)] = _seed_average(fr)
                    for v, f in zip(vs, fr):
                        pp, nn, by = comparisons(f, t)[STRICT]
                        seeds.append({"cohort": cohort, "network": model, "kind": kind, "variant": v,
                                      "seed": parse_variant(v)[2], "test_set": t, "comparison": STRICT,
                                      "auc": _auc(pp, nn, by, b=1)["est"]})
            uniq = np.unique(clusters(np.array(recs)))
            Wb = st.replicate_weights(len(uniq), B, st.SEED)
            for (variant, testset), d in preds.items():
                for name, (pp, nn, by) in comparisons(d, testset).items():
                    if len(pp) < 20 or len(nn) < 20:
                        continue
                    a = _auc(pp, nn, by)
                    rows.append({"cohort": cohort, "network": model, "model": variant, "test_set": testset,
                                 "comparison": label(name), "auc": a["est"], "lo": a["lo"], "hi": a["hi"],
                                 "n_pos": len(pp), "n_neg": len(nn),
                                 "share_pos_after_arousal": float((d[d.label == 1].context == "arousal").mean()),
                                 "recordings": d.record.nunique()})
            for (variant, testset), d in preds.items():
                if variant == "orig" or ("orig", testset) not in preds:
                    continue
                for r in _paired(preds[("orig", testset)], d, testset, Wb, uniq):
                    pairs.append({"cohort": cohort, "network": model, "model": variant, "test_set": testset,
                                  "reference": "orig", **r})
            # the training target with training noise averaged out: h<h>_avg - h0rerun_avg
            for kind in kinds:
                if kind in ("h0rerun", "ctx"):
                    continue
                for testset in sets:
                    a, b = preds.get(("h0rerun_avg", testset)), preds.get((f"{kind}_avg", testset))
                    if a is None or b is None:
                        continue
                    for r in _paired(a, b, testset, Wb, uniq):
                        pairs.append({"cohort": cohort, "network": model, "model": f"{kind}_avg", "test_set": testset,
                                      "reference": "h0rerun_avg", **r})
    dest = OUT_R / ("smoke" if tag else "")
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(dest / "retrain_metrics.csv", index=False)
    pc = pd.DataFrame(pairs)
    if len(pc):
        pc.assign(p_holm=st.holm(pc.p.values)).to_csv(dest / "retrain_paired.csv", index=False)
    if seeds:
        pd.DataFrame(seeds).to_csv(dest / "retrain_seeds.csv", index=False)
    counts = []
    for cohort in COHORTS:
        p = _log_path("ctx", cohort)
        if p.exists():
            c = pd.DataFrame([json.loads(x) for x in p.read_text().splitlines()]).drop_duplicates("record", keep="last")
            c = c[c.get("error").isna()] if "error" in c else c
            counts.append({"cohort": cohort, "recordings": len(c), "v3_positives": int(c.n_pos_v3.sum()),
                           "ctx_positives": int(c.n_pos.sum()),
                           **{f"{a}_pos_{k}": int(c[f"pos_{b}{k}"].sum()) for a, b in (("v3", "v3_"), ("ctx", ""))
                              for k in ("arousal", "wake", "consolidated", "other")}})
    if counts:
        pd.DataFrame(counts).to_csv(dest / "ctx_counts.csv", index=False)
    print(f"wrote {dest / 'retrain_metrics.csv'}, retrain_paired.csv, retrain_seeds.csv", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Chin-EMG models re-trained before onset and on arousal-matched windows.")
    ap.add_argument("--phase", choices=["build", "train", "score", "eval"], required=True)
    ap.add_argument("--cohort", choices=COHORTS)
    ap.add_argument("--model", choices=MODELS, default="efficientnet")
    ap.add_argument("--variant", help="h0rerun, h<h>, ctx, optionally with _s<seed>")
    ap.add_argument("--kinds", nargs="*", default=["h5", "ctx"], help="build: h<h> and/or ctx")
    ap.add_argument("--families", nargs="*", default=["stft"], help="build: families for the h<h> kinds")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--limit", type=int, default=0, help="records per split (dry run; 1 epoch, smoke outputs)")
    args = ap.parse_args()
    if args.phase == "build":
        build(args.cohort, args.kinds, args.families, args.workers, args.limit)
    elif args.phase == "train":
        train(args.cohort, args.model, args.variant, args.device, args.limit)
    elif args.phase == "score":
        score_all(args.cohort, args.model, args.device, args.limit)
    else:
        evaluate("_smoke" if args.limit else "")


if __name__ == "__main__":
    main()
