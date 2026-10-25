"""Chin-EMG EfficientNet re-trained on windows that end before onset (E23) and on arousal-matched windows (E24).

Every variant uses the v3 recipe of scripts/run_v3_sweep.py (5 epochs, batch 64, lr 5e-5, focal loss, best
epoch by validation PR-AUC, set_seed(42)) and the cohort's v3 patient split; only the training windows change:

  h0rerun  the v3 training windows again: how far a re-run alone moves the AUC (MPS training is not
           bit-reproducible), the yardstick for the other two
  h5       every training/validation positive replaced by its window ending 5 s before onset
           (analysis.v3_horizon.build_record; a positive that breaks a v3 rule there is dropped;
           negatives unchanged)
  ctx      arousal-matched windows: pipeline.windows_v3 with context = common.pre_event_context at the
           window end, so every positive is paired with a negative of the same stage *and* the same
           preceding context (arousal / wake / consolidated / other); seed design string "v3ctx";
           train, validation and test windows all rebuilt

Test sets: the v3 test windows at onset, the same with positives 5 s before onset (cache/v3_horizon5,
same negatives), and the arousal-matched test windows. The original v3 checkpoint is scored on the
sets it was not already scored on (its v3 and 5-s scores are the saved ones). Evaluation as
analysis.v3_horizon (recordings scored sleep/wake only are left out); paired differences against the
original checkpoint on the same windows share one subject bootstrap per cohort (B = 1000), Holm over
the whole file.

Outputs
  cache/v3_retrain/{h5,ctx}/<cohort>/w10s/stft/                       window stores (+ build logs)
  pipeline_outputs/v3_retrain/<variant>/<cohort>/w10s/efficientnet/   checkpoint, train_log.csv
  pipeline_outputs/v3_retrain/predictions/<cohort>_<variant>_<testset>.parquet
  pipeline_outputs/v3_retrain/retrain_metrics.csv, retrain_paired.csv, ctx_counts.csv

    python -m analysis.retrain_cnn --phase build --cohort shhs2 --workers 6
    python -m analysis.retrain_cnn --phase train --cohort shhs2 --variant h5 --device mps
    python -m analysis.retrain_cnn --phase score --cohort shhs2 --device mps
    python -m analysis.retrain_cnn --phase eval
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from analysis import stats as st
from analysis.common import PRED_DIR, SLEEP_CODES, pre_event_context, sleep_wake_only_records
from analysis.v3_horizon import (ALL, STRICT, W, _change, build_record, h0_dir, h0_predictions, isolated,
                                 positive_rows, pred_dir, score, test_rows)
from analysis.v3_scores import B, _rec_context, clusters, roc_auc_ci
from pipeline.cache_io import write_patient_store
from pipeline.config import PROJECT_ROOT, config_for_run, window_tag
from pipeline.io import annotation_for, load_channels, parse_annotations
from pipeline.io.annotations import parse_hypnogram
from pipeline.preprocess_v3 import _encode
from pipeline.utils import set_seed
from pipeline.windows_v3 import extract_windows_v3, stable_seed

MODEL = "efficientnet"
FAM = "stft"
H = 5.0
CACHE_R = PROJECT_ROOT / "cache" / "v3_retrain"
OUT_R = PROJECT_ROOT / "pipeline_outputs" / "v3_retrain"
PRED_R = OUT_R / "predictions"
VARIANTS = ("h0rerun", "h5", "ctx")
COHORTS = ("shhs1", "shhs2")
AROUSAL = "arousal-preceded positives vs consolidated negatives"
CTX_AROUSAL = "arousal-preceded positives vs arousal-preceded negatives"
CTX_STRATA = "all windows, within stage and context"


def store_dir(kind: str, cohort: str):
    return CACHE_R / kind / cohort / window_tag(W) / FAM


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
            write_patient_store(store_dir("ctx", cohort), record, [_encode(FAM, emg[x.start_idx:x.end_idx], fs, cfg)
                                                                   for x in wins],
                                [x.label for x in wins], [x.event_type for x in wins], window_sec=W, extra=extra)
        pos = [c for x, c in zip(wins, contexts) if x.label == 1]
        m0 = json.loads((h0_dir(cohort, FAM) / f"{record}.json").read_text())
        pos0 = [ctx(t + W) for t, lab in zip(m0["t_start"], m0["labels"]) if lab == 1]
        out.update(n_pos=len(pos), n_pos_v3=len(pos0),
                   **{f"pos_{c}": pos.count(c) for c in ("arousal", "wake", "consolidated", "other")},
                   **{f"pos_v3_{c}": pos0.count(c) for c in ("arousal", "wake", "consolidated", "other")})
    except Exception as exc:  # logged per record
        out["error"] = f"{exc}\n{traceback.format_exc()}"
    return out


def _log_path(kind: str, cohort: str):
    return CACHE_R / kind / cohort / "build_log.jsonl"


def _done(kind: str, cohort: str) -> set:
    p = _log_path(kind, cohort)
    if not p.exists():
        return set()
    return {r["record"] for r in map(json.loads, p.read_text().splitlines()) if "error" not in r}


def _run_pool(kind: str, cohort: str, fn, records, workers: int) -> None:
    done = _done(kind, cohort)
    todo = [r for r in records if r not in done]
    print(f"build {kind} {cohort}: {len(todo)} records ({len(done)} already built)", flush=True)
    _log_path(kind, cohort).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(_log_path(kind, cohort), "a") as fh, ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fn, r) for r in todo]
        for k, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            if "error" in res:
                print(f"[{k}/{len(todo)}] {res['record']} ERROR {res['error'].splitlines()[0]}", flush=True)
            elif k % 200 == 0 or k == len(todo):
                print(f"[{k}/{len(todo)}] {kind} {res['record']} ({time.time() - t0:.0f}s)", flush=True)


def _build_h5(record: str) -> dict:
    return build_record(record, H, out_root=CACHE_R / "h5", families=(FAM,))


def build(cohort: str, workers: int, limit: int) -> None:
    have = {p.stem for p in h0_dir(cohort, FAM).glob("*.json")}  # the split also lists records without a v3 store
    split = split_of(cohort)
    pick = lambda ids: [r for r in sorted(ids) if r in have][: limit or None]
    _run_pool("h5", cohort, _build_h5, pick(split["train"]) + pick(split["val"]), workers)
    _run_pool("ctx", cohort, build_ctx_record, pick(split["train"]) + pick(split["val"]) + pick(split["test"]), workers)


# --- rows ------------------------------------------------------------------

def _store_rows(kind: str, cohort: str, records) -> list:
    rows = []
    for rec in records:
        p = store_dir(kind, cohort) / f"{rec}.json"
        if not p.exists():
            continue
        m = json.loads(p.read_text())
        rows += [{"patient_id": rec, "label": int(lab), "event_type": et, "npy_path": "",
                  "store_path": str(p.with_suffix(".npy")), "store_index": j}
                 for j, (lab, et) in enumerate(zip(m["labels"], m["event_types"]))]
    return rows


def splits_for(variant: str, cohort: str, limit: int = 0) -> dict:
    from pipeline.evaluate import load_split_rows

    base = load_split_rows(config_for_run(W, cohort, design="v3"), MODEL)
    if limit:
        keep = {k: set(sorted({r["patient_id"] for r in v})[:limit]) for k, v in base.items()}
        base = {k: [r for r in v if r["patient_id"] in keep[k]] for k, v in base.items()}
    recs = {k: sorted({r["patient_id"] for r in v}) for k, v in base.items()}
    if variant == "h0rerun":
        return base
    if variant == "h5":
        return {k: [r for r in base[k] if r["label"] == 0] + _store_rows("h5", cohort, recs[k]) if k != "test" else base[k]
                for k in base}
    return {k: _store_rows("ctx", cohort, recs[k]) for k in base}


# --- train and score --------------------------------------------------------

def train(cohort: str, variant: str, device: str, limit: int) -> None:
    from pipeline.train import train_torch

    cfg = variant_cfg(variant, cohort, device)
    if limit:
        cfg.paths.output_dir = OUT_R / "smoke" / variant / cohort / window_tag(W)
        cfg.train.epochs = 1
    if (cfg.paths.model_dir(MODEL) / "train_log.csv").exists():
        print(f"{cohort} {variant}: already trained", flush=True)
        return
    splits = splits_for(variant, cohort, limit)
    for k, v in splits.items():
        print(f"{cohort} {variant} {k}: {len(v)} windows, {sum(r['label'] for r in v)} positive, "
              f"{len({r['patient_id'] for r in v})} recordings", flush=True)
    set_seed(cfg.split.seed)
    t0 = time.time()
    train_torch(MODEL, cfg, splits={"train": splits["train"], "val": splits["val"], "test": []})
    print(f"{cohort} {variant}: trained in {time.time() - t0:.0f}s", flush=True)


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


def score_all(cohort: str, device: str, limit: int = 0) -> None:
    """Every available model on the v3 onset, v3 5-s and arousal-matched test windows."""
    PRED_R.mkdir(parents=True, exist_ok=True)
    rows0 = test_rows(cohort, MODEL)
    if limit:
        keep = set(sorted({r["patient_id"] for r in rows0})[:limit])
        rows0 = [r for r in rows0 if r["patient_id"] in keep]
    recs = sorted({r["patient_id"] for r in rows0})
    d0 = h0_predictions(cohort, MODEL)
    d0 = d0[d0.record.isin(recs)].reset_index(drop=True)
    d5 = pd.read_parquet(pred_dir(H) / f"{cohort}_{window_tag(W)}_{MODEL}.parquet")
    d5 = d5[d5.record.isin(recs)].reset_index(drop=True)
    rows5 = positive_rows(rows0, MODEL, H)
    ctx_rows = _store_rows("ctx", cohort, recs)
    ctx_meta = _ctx_meta(cohort, recs) if ctx_rows else None
    tag = "_smoke" if limit else ""
    for variant in ("orig",) + VARIANTS:
        cfg = variant_cfg(variant, cohort, device)
        if limit and variant != "orig":
            cfg.paths.output_dir = OUT_R / "smoke" / variant / cohort / window_tag(W)
        if variant != "orig" and not (cfg.paths.model_dir(MODEL) / "train_log.csv").exists():
            continue
        if variant == "orig":
            sets = {}
        else:
            key = {(r["patient_id"], int(r["store_index"])): i for i, r in enumerate(rows0)}
            p0 = score(MODEL, cfg, rows0, device)
            s0 = d0.assign(prob=[p0[key[k]] for k in zip(d0.record, d0.store_index)])
            p5 = score(MODEL, cfg, rows5, device)
            pos5 = d5[d5.label == 1].set_index(["record", "store_index"])
            pos5 = pos5.loc[[(r["patient_id"], int(r["store_index"])) for r in rows5]].reset_index().assign(prob=p5)
            neg5 = d5[d5.label == 0].drop(columns="prob").merge(s0[["record", "store_index", "label", "prob"]],
                                                                 on=["record", "store_index", "label"], validate="one_to_one")
            sets = {"v3": s0, "v3h5": pd.concat([pos5, neg5], ignore_index=True)}
        if ctx_rows:
            sets["ctx"] = ctx_meta.assign(prob=score(MODEL, cfg, ctx_rows, device))
        for name, df in sets.items():
            df.to_parquet(PRED_R / f"{cohort}_{variant}_{name}{tag}.parquet", index=False)
            print(f"scored {cohort} {variant} on {name}: {len(df)} windows", flush=True)


# --- evaluate ---------------------------------------------------------------

def load_pred(cohort: str, variant: str, testset: str, tag: str = "") -> pd.DataFrame | None:
    if variant == "orig" and testset == "v3":
        d = h0_predictions(cohort, MODEL)
    elif variant == "orig" and testset == "v3h5":
        d = pd.read_parquet(pred_dir(H) / f"{cohort}_{window_tag(W)}_{MODEL}.parquet")
    else:
        p = PRED_R / f"{cohort}_{variant}_{testset}{tag}.parquet"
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


def evaluate(tag: str = "") -> None:
    rows, pairs = [], []
    for cohort in COHORTS:
        preds = {(v, t): load_pred(cohort, v, t, tag) for v in ("orig",) + VARIANTS for t in ("v3", "v3h5", "ctx")}
        preds = {k: v for k, v in preds.items() if v is not None}
        if not any(k[0] != "orig" for k in preds):
            print(f"skip {cohort}: no re-trained model scored", flush=True)
            continue
        recs = sorted(set().union(*[set(d.record) for (v, t), d in preds.items() if v != "orig"]))
        preds = {k: d[d.record.isin(recs)].reset_index(drop=True) for k, d in preds.items()}
        uniq = np.unique(clusters(np.array(recs)))
        Wb = st.replicate_weights(len(uniq), B, st.SEED)
        for (variant, testset), d in preds.items():
            for name, (pp, nn, by) in comparisons(d, testset).items():
                if len(pp) < 20 or len(nn) < 20:
                    continue
                if by is None:
                    a = roc_auc_ci(pd.concat([pp, nn]))
                else:
                    yy = np.r_[np.ones(len(pp)), np.zeros(len(nn))]
                    a = st.stratified_auc(yy, np.r_[pp.prob.values, nn.prob.values], _strata(pd.concat([pp, nn]), by),
                                          clusters(np.r_[pp.record.values, nn.record.values]), B=B)
                rows.append({"cohort": cohort, "model": variant, "test_set": testset, "comparison": label(name),
                             "auc": a["est"], "lo": a["lo"], "hi": a["hi"], "n_pos": len(pp), "n_neg": len(nn),
                             "share_pos_after_arousal": float((d[d.label == 1].context == "arousal").mean()),
                             "recordings": d.record.nunique()})
        for variant in VARIANTS:
            for testset in ("v3", "v3h5", "ctx"):
                if (variant, testset) not in preds or ("orig", testset) not in preds:
                    continue
                a, b = preds[("orig", testset)], preds[(variant, testset)]
                ca, cb = comparisons(a, testset), comparisons(b, testset)
                for name in cb:
                    if name in (AROUSAL, "consolidated vs consolidated"):
                        continue
                    (pa, na, by), (pb, nb, _) = ca[name], cb[name]
                    if len(pb) < 20 or len(nb) < 20:
                        continue
                    if by == "stage_context":
                        da = pd.concat([pa, na]).assign(stage=lambda x: _strata(x, by))
                        db = pd.concat([pb, nb]).assign(stage=lambda x: _strata(x, by))
                    else:
                        da, db = pd.concat([pa, na]), pd.concat([pb, nb])
                    c = _change(da, db, by is not None, Wb, uniq)
                    pairs.append({"cohort": cohort, "model": variant, "test_set": testset, "comparison": label(name),
                                  "auc_original": c["auc_h0"], "auc_retrained": c["auc_h"], "change": c["change"],
                                  "lo": c["lo"], "hi": c["hi"], "p": c["p"], "n_pos": c["n_pos_h"], "n_neg": c["n_neg"],
                                  "B": c["B"]})
    dest = OUT_R / ("smoke" if tag else "")
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(dest / "retrain_metrics.csv", index=False)
    pc = pd.DataFrame(pairs)
    if len(pc):
        pc.assign(p_holm=st.holm(pc.p.values)).to_csv(dest / "retrain_paired.csv", index=False)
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
    print(f"wrote {dest / 'retrain_metrics.csv'} and retrain_paired.csv", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="EfficientNet re-trained 5 s before onset and on arousal-matched windows.")
    ap.add_argument("--phase", choices=["build", "train", "score", "eval"], required=True)
    ap.add_argument("--cohort", choices=COHORTS)
    ap.add_argument("--variant", choices=VARIANTS)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--limit", type=int, default=0, help="records per split (dry run; 1 epoch, smoke outputs)")
    args = ap.parse_args()
    if args.phase == "build":
        build(args.cohort, args.workers, args.limit)
    elif args.phase == "train":
        train(args.cohort, args.variant, args.device, args.limit)
    elif args.phase == "score":
        score_all(args.cohort, args.device, args.limit)
    else:
        evaluate("_smoke" if args.limit else "")


if __name__ == "__main__":
    main()
