"""Horizon test for the v3 10-s models: positive windows that end h seconds before onset.

Scored onsets can be a few seconds late, so a window that ends at onset may already hold
the start of the event. This re-scores the saved v3 10-s checkpoints (no retraining) on
the same test patients and the same negative windows, with each test positive moved from
[onset - 10, onset] to [onset - 10 - h, onset - h]. A positive is kept only if the moved
window still passes the v3 rules (pipeline.windows_v3 with horizon_sec=h: >= 15 s
event-free before the window start, window entirely in sleep); the others are dropped,
not replaced. Every record is also re-sampled at horizon 0 and checked against its cached
windows (positions, labels, stages, and the arrays of all three families).

Negatives are the horizon-0 test negatives with their saved predictions
(predictions/v3/*.parquet, written by v3_scores); a sample of them is re-scored on the
scoring device as a check. Positives are scored on the CPU through v3_scores._score, or on
the GPU (--device mps; outputs agree with the CPU to ~1e-5). Evaluation is v3_scores'
(sleep/wake-only studies excluded, context strata, within-stage AUC for the strata),
with the same conventions: 95% percentile CIs from B = 1000 bootstrap replicates that
resample subjects (both visits of a person together), fixed seed. Context is taken at the
window end, as in v3_scores. sensitivity_val_thr / specificity_val_thr are computed at the
validation threshold in report.json on the moved windows; report_roc_auc is copied from
report.json (the checkpoint's own horizon-0 test AUC).

Paired analysis (--phase paired): AUC(h) - AUC(0) with one subject bootstrap shared by both
horizons, on the windows as tested and on matched events only (the positives present at
both horizons; the strictest set fixed at horizon 0), and by event type; Holm-adjusted
p-values over every test in the file.

Sweep (--phase sweep): every horizon in --sweep-horizons on one common set of events (the
positives present at all of them), so the curve is not shaped by which events drop out.

Outputs (h = horizon, e.g. 5)
  cache/v3_horizon{h}/{cohort}/w10s/{family}/{record}.npy|json   moved positives
  cache/v3_horizon{h}/build_log.jsonl                              per-record counts and checks
  predictions/v3_horizon{h}/{dataset}_w10s_{model}.parquet, score_checks.csv
  tables/results/v3_horizon{h}_metrics.csv, _context_auc.csv, _paired_change.csv
  tables/results/v3_horizon_sweep.csv

Usage::

    python -m analysis.v3_horizon --horizon 5 --datasets shhs2 --limit 20 --out <dir>   # dry run
    python -m analysis.v3_horizon --horizon 5 --phase build --workers 6
    python -m analysis.v3_horizon --horizon 5 --phase score --device mps
    python -m analysis.v3_horizon --horizon 5 --phase eval
    python -m analysis.v3_horizon --horizon 5 --phase paired
    python -m analysis.v3_horizon --phase sweep --sweep-horizons 1 2 3 5 10
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import stats as st
from analysis.common import PRED_DIR, SLEEP_CODES, pre_event_context, sleep_wake_only_records
from analysis.v3_scores import (B, DATASETS, MODELS, RES, _rec_context, _score, _store_meta, clusters, roc_auc_ci,
                                within_patient_auc)
from pipeline.cache_io import write_patient_store
from pipeline.config import EMG_FAMILIES, MODEL_SPECS, PROJECT_ROOT, config_for_run, window_tag
from pipeline.evaluate import load_split_rows
from pipeline.io import annotation_for, load_channels, parse_annotations
from pipeline.io.annotations import filter_guard_events, parse_hypnogram
from pipeline.preprocess_v3 import _encode, family_dir
from pipeline.utils import get_logger
from pipeline.windows_v3 import _candidates, _stage_info, extract_windows_v3, stable_seed

LOG = get_logger("analysis.v3_horizon")
W = 10.0
SWEEP = (1.0, 2.0, 3.0, 5.0, 10.0)
ALL = "all windows (v3 test set)"
STRICT = "strictest: consolidated, no event in previous 120 s"
SUMMARY_MODELS = ("efficientnet", "mobilenet", "resnet50", "vgg16", "dcnn_scalogram", "rf_mu")


def tag(h: float) -> str:
    return f"v3_horizon{h:g}"


def cache_dir(h: float) -> Path:
    return PROJECT_ROOT / "cache" / tag(h)


def build_log_path(h: float) -> Path:
    return cache_dir(h) / "build_log.jsonl"


def pred_dir(h: float) -> Path:
    return PRED_DIR / tag(h)


def h0_dir(cohort: str, family: str) -> Path:
    return family_dir(config_for_run(W, cohort, design="v3"), family)


def h_dir(h: float, cohort: str, family: str) -> Path:
    return cache_dir(h) / cohort / window_tag(W) / family


def h0_predictions(ds: str, model: str) -> pd.DataFrame:
    return pd.read_parquet(PRED_DIR / "v3" / f"{ds}_{window_tag(W)}_{model}.parquet")


def test_rows(ds: str, model: str) -> list:
    """The v3 test windows exactly as v3_scores loads them."""
    return load_split_rows(config_for_run(W, ds, design="v3"), model)["test"]


def test_records(datasets) -> list:
    recs = set()
    for ds in datasets:
        by_family = {}
        for model in MODELS:
            fam = MODEL_SPECS[model]["family"]
            if fam not in by_family:
                by_family[fam] = {r["patient_id"] for r in test_rows(ds, model)}
        sets = list(by_family.values())
        if any(s != sets[0] for s in sets):
            LOG.warning("%s: test records differ between families; using the union", ds)
        recs |= set().union(*sets)
    return sorted(recs)


# --- build -----------------------------------------------------------------

def build_record(record: str, h: float, out_root: Path | None = None, families=EMG_FAMILIES) -> dict:
    """Moved positives for one record; checks that horizon 0 reproduces the cache.

    out_root/families write the given families under out_root/<cohort>/<w>/<family> instead
    (analysis.retrain_cnn builds training positives this way, away from the test cache).
    """
    t_begin = time.time()
    cohort = record.split("-")[0]
    cfg = config_for_run(W, cohort, design="v3")
    out = {"record": record, "horizon_sec": h}
    try:
        meta0 = {f: json.loads((h0_dir(cohort, f) / f"{record}.json").read_text()) for f in EMG_FAMILIES}
        m0 = meta0["stft"]
        out["families_same_windows"] = all(meta0[f]["t_start"] == m0["t_start"] and meta0[f]["labels"] == m0["labels"]
                                           for f in EMG_FAMILIES)
        ann = annotation_for(record, cfg)
        events, hyp = parse_annotations(ann), parse_hypnogram(ann)
        emg, fs = load_channels(cfg.paths.edf_dir / f"{record}.edf", ("emg",), cfg)["emg"]

        wins0 = extract_windows_v3(len(emg), fs, events, hyp, cfg, np.random.default_rng(stable_seed(record, W, "v3")))
        same = ([round(x.t_start, 4) for x in wins0] == m0["t_start"] and [x.label for x in wins0] == m0["labels"]
                and [int(x.stage) for x in wins0] == m0["stage"])
        out["h0_windows_identical"] = bool(same)
        if same:
            for fam in families:
                cached = np.load(h0_dir(cohort, fam) / f"{record}.npy", mmap_mode="r")
                d = max(float(np.abs(_encode(fam, emg[x.start_idx:x.end_idx], fs, cfg) - cached[i]).max())
                        for i, x in enumerate(wins0))
                out[f"h0_{fam}_maxabs"] = d

        seed = stable_seed(record, W, "v3", h)
        pos_h, _ = _candidates(len(emg), fs, events, hyp, cfg, np.random.default_rng(seed), h)
        by_start = {x.start_idx: x for x in pos_h}
        shift = int(round(h * fs))
        win_len = int(round(W * fs))
        guard = filter_guard_events(events, cfg, include_unsure=cfg.window.guard_includes_unsure)
        g_s = np.array([e.start for e in guard])
        g_e = np.array([e.end for e in guard])

        kept, drops, type_mismatch = [], {"prev_event": 0, "not_sleep": 0, "other": 0}, 0
        for i, (lab, t, et) in enumerate(zip(m0["labels"], m0["t_start"], m0["event_types"])):
            if lab != 1:
                continue
            s0 = int(round(t * fs))
            x = by_start.get(s0 - shift)
            if x is not None:
                type_mismatch += x.event_type != et
                kept.append((i, x))
                continue
            onset, t0 = (s0 + win_len) / fs, (s0 - shift) / fs
            if np.any((g_s < onset - 0.5 / fs) & (g_e > t0 - cfg.window.min_prev_gap_sec)):
                drops["prev_event"] += 1
            elif not _stage_info(hyp, t0, t0 + W)[1]:
                drops["not_sleep"] += 1
            else:
                drops["other"] += 1

        if kept:
            extra = {
                "design": "v3",
                "horizon_sec": h,
                "seed": int(seed),
                "h0_store_index": [i for i, _ in kept],
                "t_start": [round(x.t_start, 4) for _, x in kept],
                "stage": [int(x.stage) for _, x in kept],
                "prev_gap": [None if not np.isfinite(x.prev_gap) else round(x.prev_gap, 3) for _, x in kept],
            }
            for fam in families:
                arrays = [_encode(fam, emg[x.start_idx:x.end_idx], fs, cfg) for _, x in kept]
                dest = out_root / cohort / window_tag(W) / fam if out_root else h_dir(h, cohort, fam)
                write_patient_store(dest, record, arrays, [1] * len(kept),
                                    [x.event_type for _, x in kept], window_sec=W, extra=extra)
        # n_pos_h5 keeps the column name of the first (5 s) run; it is the count at this horizon.
        out.update(n_pos_h0=int(sum(m0["labels"])), n_neg_h0=int(len(m0["labels"]) - sum(m0["labels"])),
                   n_pos_h5=len(kept), **{f"dropped_{k}": v for k, v in drops.items()},
                   event_type_mismatch=int(type_mismatch), seconds=round(time.time() - t_begin, 2))
    except Exception as exc:  # logged per record
        out["error"] = f"{exc}\n{traceback.format_exc()}"
    return out


def read_build_log(h: float) -> pd.DataFrame:
    path = build_log_path(h)
    if not path.exists():
        return pd.DataFrame(columns=["record"])
    df = pd.DataFrame([json.loads(line) for line in path.read_text().splitlines() if line.strip()])
    if "error" in df:
        df = df[df.error.isna()]
    return df.drop_duplicates("record", keep="last")


def build(records, workers: int, h: float) -> None:
    done = set(read_build_log(h).record)
    todo = [r for r in records if r not in done]
    LOG.info("build horizon %gs: %d records (%d already built)", h, len(todo), len(records) - len(todo))
    cache_dir(h).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(build_log_path(h), "a") as fh, ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(build_record, r, h) for r in todo]
        for k, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            if "error" in res:
                LOG.error("[%d/%d] %s ERROR %s", k, len(todo), res["record"], res["error"].splitlines()[0])
            elif k % 100 == 0 or k == len(todo) or not res["h0_windows_identical"]:
                LOG.info("[%d/%d] h=%gs %s pos %d -> %d, h0 windows identical=%s, max|diff| stft %.1e scal %.1e "
                         "mu %.1e (elapsed %.0fs)", k, len(todo), h, res["record"], res["n_pos_h0"], res["n_pos_h5"],
                         res["h0_windows_identical"], res.get("h0_stft_maxabs", np.nan),
                         res.get("h0_scalogram_maxabs", np.nan), res.get("h0_features_mu_maxabs", np.nan),
                         time.time() - t0)


# --- score -----------------------------------------------------------------

def score(model: str, cfg, rows: list, device: str) -> np.ndarray:
    """v3_scores._score on the CPU, or the same forward pass on another torch device."""
    if device == "cpu" or MODEL_SPECS[model]["trainer"] != "torch":
        return _score(model, cfg, rows)
    import torch

    from pipeline.datasets import SpectrogramDataset, make_dataloader
    from pipeline.losses import FocalLoss
    from pipeline.models import build_torch_model, load_checkpoint
    from pipeline.train import evaluate_split

    cfg = replace(cfg, train=replace(cfg.train, batch_size=256))  # eval mode: batch size does not change outputs
    net = load_checkpoint(build_torch_model(model, cfg), cfg.paths.model_dir(model) / "best_model.pt", device=device)
    _, _, p = evaluate_split(net, make_dataloader(SpectrogramDataset(rows, cfg, augment=False), cfg, shuffle=False),
                             torch.device(device), FocalLoss())
    return np.asarray(p, dtype=np.float32)


def positive_rows(rows0: list, model: str, h: float) -> list:
    """Moved positives of the test records in rows0 (store rows plus the matched horizon-0 index)."""
    fam = MODEL_SPECS[model]["family"]
    pos = []
    for rec in sorted({r["patient_id"] for r in rows0}):
        p = h_dir(h, rec.split("-")[0], fam) / f"{rec}.json"
        if not p.exists():  # no positive survived the shift
            continue
        m = json.loads(p.read_text())
        pos += [{"patient_id": rec, "label": 1, "event_type": et, "npy_path": "", "store_path": str(p.with_suffix(".npy")),
                 "store_index": j, "h0_store_index": i0}
                for j, (i0, et) in enumerate(zip(m["h0_store_index"], m["event_types"]))]
    return pos


def predictions(ds: str, model: str, records: set, pdir: Path, h: float, device: str = "cpu",
                n_check: int = 300) -> pd.DataFrame:
    """Scored moved positives plus the saved horizon-0 negatives; re-scores n_check negatives as a check."""
    dst = pdir / f"{ds}_{window_tag(W)}_{model}.parquet"
    if dst.exists():
        return pd.read_parquet(dst)
    cfg = config_for_run(W, ds, design="v3")
    rows0 = [r for r in test_rows(ds, model) if r["patient_id"] in records]
    h0 = h0_predictions(ds, model)
    neg = h0[(h0.label == 0) & h0.record.isin(records)].reset_index(drop=True)
    want = {(r["patient_id"], int(r["store_index"])) for r in rows0 if int(r["label"]) == 0}
    if set(zip(neg.record, neg.store_index)) != want:
        raise RuntimeError(f"{ds} {model}: saved horizon-0 negatives differ from the test split")

    rows = positive_rows(rows0, model, h)
    t0 = time.time()
    pos = pd.DataFrame({"record": [r["patient_id"] for r in rows], "split": "test",
                        "store_index": [int(r["store_index"]) for r in rows],
                        "event_type": [r["event_type"] for r in rows], "label": 1,
                        "prob": score(model, cfg, rows, device)})
    LOG.info("scored %s %s h=%gs on %s: %d positives in %.0fs", ds, model, h, device, len(rows), time.time() - t0)
    meta = [_store_meta(r["store_path"]) for r in rows]
    pos["t_start"] = [m["t_start"][i] for m, i in zip(meta, pos.store_index)]
    pos["stage"] = [m["stage"][i] for m, i in zip(meta, pos.store_index)]
    pos["prev_gap"] = pd.Series([m["prev_gap"][i] for m, i in zip(meta, pos.store_index)], dtype=float)
    ctx = []
    for rec_id, t in zip(pos.record, pos.t_start):
        ar, hyp = _rec_context(rec_id)
        ctx.append(pre_event_context(float(t) + W, ar, hyp))
    pos["context"] = ctx
    pos["h0_store_index"] = [int(r["h0_store_index"]) for r in rows]
    pos["horizon_sec"] = h
    df = pd.concat([pos, neg.assign(h0_store_index=neg.store_index, horizon_sec=0.0)], ignore_index=True)

    # The same checkpoint on the same device must still give the saved scores for the reused negatives.
    by_key = {(r["patient_id"], int(r["store_index"])): r for r in rows0}
    sample = neg.iloc[np.linspace(0, len(neg) - 1, min(n_check, len(neg))).astype(int)]
    p = score(model, cfg, [by_key[k] for k in zip(sample.record, sample.store_index)], device)
    d = np.abs(p - sample.prob.values)
    check = {"dataset": ds, "model": model, "horizon_sec": h, "device": device, "pos_scored": len(pos),
             "neg_reused": len(neg), "neg_rescored": len(sample), "neg_max_abs_diff": float(d.max()),
             "neg_mean_abs_diff": float(d.mean())}
    LOG.info("check %s %s: %d reused negatives re-scored, max |dprob| %.2e", ds, model, len(sample), d.max())
    pdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([check]).to_csv(pdir / f"{ds}_{window_tag(W)}_{model}_check.csv", index=False)
    df.to_parquet(dst, index=False)
    return df


# --- evaluate (analysis.v3_scores.main, per model) ----------------------------

def isolated(pos: pd.DataFrame) -> pd.Series:
    """No event in the 120 s before the window (prev_gap is missing when no earlier event that night)."""
    return pos.prev_gap.fillna(np.inf) >= 120 + W


def strictest_pairs(pos: pd.DataFrame, neg: pd.DataFrame):
    """Consolidated positives with no event in the previous 120 s against consolidated negatives, as in v3_scores."""
    return pos[(pos.context == "consolidated") & isolated(pos)], neg[neg.context == "consolidated"]


def evaluate(ds: str, model: str, df: pd.DataFrame, sw_only: set, h: float):
    w = W
    df = df[~df.record.isin(sw_only)]
    rep = json.loads((config_for_run(w, ds, design="v3").paths.model_dir(model) / "report.json").read_text())
    r = roc_auc_ci(df)
    y, p, thr = df.label.values.astype(bool), df.prob.values, rep["threshold"]
    metrics = {"dataset": ds, "window": w, "model": model, "patients": df.record.nunique(),
               "windows": len(df), "roc_auc": r["est"], "lo": r["lo"], "hi": r["hi"],
               "within_patient_auc": within_patient_auc(df),
               "sensitivity_val_thr": float(np.mean(p[y] >= thr)), "specificity_val_thr": float(np.mean(p[~y] < thr)),
               "report_roc_auc": rep["roc_auc"], "subjects": len(set(clusters(df.record)))}
    LOG.info("%s %s %s horizon %gs AUC %.3f [%.3f, %.3f]", ds, window_tag(w), model, h, r["est"], r["lo"], r["hi"])
    strata = []
    pos, neg = df[df.label == 1], df[df.label == 0]
    sleep = lambda d: d[d.stage.isin(SLEEP_CODES)]
    comps = {
        "share of positives after an arousal": None,
        ALL: (pos, neg),
        "consolidated vs consolidated": (pos[pos.context == "consolidated"], neg[neg.context == "consolidated"]),
        STRICT: strictest_pairs(pos, neg),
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
        yy = np.r_[np.ones(len(pp)), np.zeros(len(nn))]
        a = st.stratified_auc(yy, np.r_[pp.prob.values, nn.prob.values], np.r_[pp.stage.values, nn.stage.values],
                              clusters(np.r_[pp.record.values, nn.record.values]), B=B)
        strata.append({"dataset": ds, "window": w, "model": model, "comparison": name, "auc": a["est"],
                       "lo": a["lo"], "hi": a["hi"], "n_pos": len(pp), "n_neg": len(nn)})
    return metrics, strata


# --- paired change ---------------------------------------------------------

def _auc_fn(d: pd.DataFrame, uniq: np.ndarray, stratified: bool):
    """AUC of d as a function of per-subject bootstrap weights (plain, or within-stage as st.stratified_auc)."""
    g = np.searchsorted(uniq, clusters(d.record.values))
    y, p = d.label.values.astype(int), d.prob.values.astype(float)
    if not stratified:
        pr = st.prepare(y, p, g)
        return lambda w: st.weighted_auc(pr, w)
    parts = []
    for s in np.unique(d.stage.values):
        m = d.stage.values == s
        if y[m].sum() >= 1 and (1 - y[m]).sum() >= 1:
            parts.append((st.prepare(y[m], p[m], g[m]), g[m], y[m].astype(float)))

    def value(w):
        num = den = 0.0
        for pr, gg, yy in parts:
            wp, wn = float((w[gg] * yy).sum()), float((w[gg] * (1 - yy)).sum())
            if wp > 0 and wn > 0:
                num += st.weighted_auc(pr, w) * wp * wn
                den += wp * wn
        return num / den if den else float("nan")
    return value


def _event_key(d: pd.DataFrame) -> pd.Series:
    """Identity of a positive's event across horizons: record + its horizon-0 store index."""
    idx = d.h0_store_index if "h0_store_index" in d else d.store_index
    return d.record + "#" + idx.astype(int).astype(str)


def _change(d0: pd.DataFrame, dh: pd.DataFrame, stratified: bool, Wb: np.ndarray, uniq: np.ndarray) -> dict:
    """AUC(dh) - AUC(d0) with the shared bootstrap weights Wb over the subjects in uniq."""
    f0, fh = _auc_fn(d0, uniq, stratified), _auc_fn(dh, uniq, stratified)
    ones = np.ones(len(uniq))
    a0, ah = f0(ones), fh(ones)
    db = np.array([fh(w) - f0(w) for w in Wb])
    db = db[np.isfinite(db)]
    return {"auc_h0": a0, "auc_h": ah, "change": ah - a0, "lo": float(np.quantile(db, 0.025)),
            "hi": float(np.quantile(db, 0.975)), "p": float(min(1.0, 2 * min(np.mean(db <= 0), np.mean(db >= 0)))),
            "n_pos_h0": int(d0.label.sum()), "n_pos_h": int(dh.label.sum()), "n_neg": int((d0.label == 0).sum()),
            "B": len(db)}


def _loaded(ds: str, model: str, h: float, sw_only: set):
    d0 = h0_predictions(ds, model)
    dh = pd.read_parquet(pred_dir(h) / f"{ds}_{window_tag(W)}_{model}.parquet")
    return d0[~d0.record.isin(sw_only)], dh[~dh.record.isin(sw_only)]


def paired_change(ds: str, model: str, h: float, sw_only: set) -> list:
    """AUC(h) - AUC(0) with one subject bootstrap shared by both horizons.

    "as tested": each horizon's own test set (E14/E15 definitions). "matched events": only the
    positives present at both horizons, with the strictest set fixed by its horizon-0 definition,
    so the change is the window shift alone and not a change in which events are counted.
    Negatives are identical at both horizons.
    """
    d0, dh = _loaded(ds, model, h, sw_only)
    uniq = np.unique(clusters(np.r_[d0.record.values, dh.record.values]))
    Wb = st.replicate_weights(len(uniq), B, st.SEED)
    sleep = lambda d: d[d.stage.isin(SLEEP_CODES)]
    neg0, negh = d0[d0.label == 0], dh[dh.label == 0]
    pos0, posh = d0[d0.label == 1], dh[dh.label == 1]
    both = set(_event_key(posh)) & set(_event_key(pos0))
    m0, mh = pos0[_event_key(pos0).isin(both)], posh[_event_key(posh).isin(both)]
    strict0 = set(_event_key(strictest_pairs(pos0, neg0)[0]))
    s0 = m0[_event_key(m0).isin(strict0)]
    sh = mh[_event_key(mh).isin(strict0)]
    cons = lambda n: sleep(n[n.context == "consolidated"])

    def strict_as_tested(d):
        pp, nn = strictest_pairs(d[d.label == 1], d[d.label == 0])
        return pd.concat([sleep(pp), sleep(nn)])

    tests = [
        (ALL, "as tested", False, d0, dh),
        (STRICT, "as tested", True, strict_as_tested(d0), strict_as_tested(dh)),
        (ALL, "matched events", False, pd.concat([m0, neg0]), pd.concat([mh, negh])),
        (STRICT, "matched events", True, pd.concat([sleep(s0), cons(neg0)]), pd.concat([sleep(sh), cons(negh)])),
        ("hypopneas only", "matched events", False, pd.concat([m0[m0.event_type == "H"], neg0]),
         pd.concat([mh[mh.event_type == "H"], negh])),
        ("obstructive and mixed apneas only", "matched events", False,
         pd.concat([m0[m0.event_type.isin(["OA", "MA"])], neg0]), pd.concat([mh[mh.event_type.isin(["OA", "MA"])], negh])),
    ]
    out = []
    for name, events, stratified, a, b in tests:
        out.append({"dataset": ds, "model": model, "horizon_sec": h, "comparison": name, "events": events,
                    "auc_type": "within-stage" if stratified else "plain ROC-AUC",
                    **_change(a, b, stratified, Wb, uniq), "subjects": len(uniq)})
    return out


def holm(df: pd.DataFrame) -> pd.DataFrame:
    """Holm-adjusted p over every row (with B = 1000 the smallest attainable p is ~0.002)."""
    return df.assign(p_holm=st.holm(df.p.values))


# --- sweep -----------------------------------------------------------------

def sweep(ds: str, model: str, horizons, sw_only: set) -> list:
    """AUC at horizon 0 and every h in horizons on the positives present at all of them."""
    d0 = h0_predictions(ds, model)
    d0 = d0[~d0.record.isin(sw_only)]
    dhs = {h: _loaded(ds, model, h, sw_only)[1] for h in horizons}
    pos0, neg0 = d0[d0.label == 1], d0[d0.label == 0]
    common = set(_event_key(pos0))
    for d in dhs.values():
        common &= set(_event_key(d[d.label == 1]))
    strict0 = set(_event_key(strictest_pairs(pos0, neg0)[0])) & common
    uniq = np.unique(clusters(d0.record.values))
    Wb = st.replicate_weights(len(uniq), B, st.SEED)
    sleep = lambda d: d[d.stage.isin(SLEEP_CODES)]
    cons = sleep(neg0[neg0.context == "consolidated"])

    def subsets(d, negs):
        p = d[d.label == 1]
        return {ALL: (pd.concat([p[_event_key(p).isin(common)], negs]), False),
                STRICT: (pd.concat([sleep(p[_event_key(p).isin(strict0)]), cons]), True)}

    base = subsets(d0, neg0)
    out = []
    for h in (0.0, *horizons):
        cur = base if h == 0 else subsets(dhs[h], neg0)
        for name, (d, stratified) in cur.items():
            f = _auc_fn(d, uniq, stratified)
            vals = np.array([f(w) for w in Wb])
            ci = st.ci(vals, f(np.ones(len(uniq))))
            row = {"dataset": ds, "model": model, "horizon_sec": h, "comparison": name,
                   "auc_type": "within-stage" if stratified else "plain ROC-AUC", "auc": ci["est"], "lo": ci["lo"],
                   "hi": ci["hi"], "n_pos": int(d.label.sum()), "n_neg": int((d.label == 0).sum()),
                   "subjects": len(uniq)}
            if h > 0:
                c = _change(base[name][0], d, stratified, Wb, uniq)
                row.update(change=c["change"], change_lo=c["lo"], change_hi=c["hi"], p=c["p"])
            out.append(row)
    return out


# --- summary helpers (used by scripts/write_horizon5_summary.py) ------------

def comparison(h: float = 5.0, res_dir: Path = RES) -> pd.DataFrame:
    """Horizon 0 vs horizon h, one row per dataset x model, read from the result CSVs."""
    m0, mh = pd.read_csv(res_dir / "v3_metrics.csv"), pd.read_csv(res_dir / f"{tag(h)}_metrics.csv")
    c0, ch = pd.read_csv(res_dir / "v3_context_auc.csv"), pd.read_csv(res_dir / f"{tag(h)}_context_auc.csv")
    key = ["dataset", "model"]
    cols0 = ["roc_auc", "lo", "hi", "patients", "subjects"]
    out = m0[key + cols0].merge(mh[key + cols0], on=key, suffixes=("_h0", "_h5"))
    for name, t in ((ALL, "all"), (STRICT, "strict")):
        cols = ["auc", "lo", "hi", "n_pos", "n_neg"]
        a = c0[c0.comparison == name][key + cols].rename(columns={c: f"{t}_{c}_h0" for c in cols})
        b = ch[ch.comparison == name][key + cols].rename(columns={c: f"{t}_{c}_h5" for c in cols})
        out = out.merge(a, on=key, how="left").merge(b, on=key, how="left")
    out["d_all"] = out.roc_auc_h5 - out.roc_auc_h0
    out["d_strict"] = out.strict_auc_h5 - out.strict_auc_h0
    pc = pd.read_csv(res_dir / f"{tag(h)}_paired_change.csv")
    for (name, events), t in (((ALL, "as tested"), "all"), ((STRICT, "as tested"), "strict"),
                              ((ALL, "matched events"), "mall"), ((STRICT, "matched events"), "mstrict"),
                              (("hypopneas only", "matched events"), "hyp"),
                              (("obstructive and mixed apneas only", "matched events"), "apn")):
        cols = ["change", "lo", "hi", "p", "p_holm", "n_pos_h"]
        sel = pc[(pc.comparison == name) & (pc.events == events)][key + cols]
        out = out.merge(sel.rename(columns={c: f"pc_{t}_{c}" for c in cols}), on=key, how="left")
        out[f"pc_{t}_excludes_0"] = (out[f"pc_{t}_hi"] < 0) | (out[f"pc_{t}_lo"] > 0)
    order = {m: i for i, m in enumerate(SUMMARY_MODELS)}
    return out.sort_values(["dataset", "model"], key=lambda s: s.map(order) if s.name == "model" else s.map(
        {d: i for i, d in enumerate(DATASETS)})).reset_index(drop=True)


def _ci(est, lo, hi) -> str:
    return f"{est:.3f} [{lo:.3f}-{hi:.3f}]"


def summary_tables(cmp: pd.DataFrame) -> str:
    names = {"shhs1": "SHHS1", "shhs2": "SHHS2", "combined": "Combined (SHHS1 + SHHS2)"}
    parts = []
    for ds in DATASETS:
        d = cmp[cmp.dataset == ds]
        if d.empty:
            continue
        r0 = d.iloc[0]
        parts.append(f"### {names[ds]}\n\n{int(r0.patients_h5)} test recordings from {int(r0.subjects_h5)} people; "
                     f"negatives unchanged (all windows n_neg {int(r0.all_n_neg_h5)}; strictest n_neg "
                     f"{int(r0.strict_n_neg_h5)}).\n")
        parts.append("| Model | All windows, horizon 0 | All windows, horizon 5 | Change [paired 95% CI] | n_pos 0 → 5 "
                     "| Strictest, horizon 0 | Strictest, horizon 5 | Change [paired 95% CI] | n_pos 0 → 5 |")
        parts.append("|---|---|---|---|---|---|---|---|---|")
        for r in d.itertuples():
            parts.append(
                f"| {r.model} | {_ci(r.roc_auc_h0, r.lo_h0, r.hi_h0)} | {_ci(r.roc_auc_h5, r.lo_h5, r.hi_h5)} "
                f"| {r.d_all:+.3f} [{r.pc_all_lo:+.3f} to {r.pc_all_hi:+.3f}] "
                f"| {int(r.all_n_pos_h0)} → {int(r.all_n_pos_h5)} "
                f"| {_ci(r.strict_auc_h0, r.strict_lo_h0, r.strict_hi_h0)} "
                f"| {_ci(r.strict_auc_h5, r.strict_lo_h5, r.strict_hi_h5)} "
                f"| {r.d_strict:+.3f} [{r.pc_strict_lo:+.3f} to {r.pc_strict_hi:+.3f}] "
                f"| {int(r.strict_n_pos_h0)} → {int(r.strict_n_pos_h5)} |")
        parts.append("")
    return "\n".join(parts)


# --- main ------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="v3 10-s models on positives that end h seconds before onset.")
    ap.add_argument("--horizon", type=float, default=5.0)
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument("--models", nargs="*", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--limit", type=int, default=None, help="first N test records (dry run)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None,
                    help="write predictions and tables here instead of the paper_analysis locations (dry run)")
    ap.add_argument("--phase", choices=["all", "build", "score", "eval", "paired", "sweep"], default="all")
    ap.add_argument("--device", default="cpu", help="torch device for scoring positives (cpu or mps)")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads (when scoring in parallel)")
    ap.add_argument("--sweep-horizons", type=float, nargs="*", default=list(SWEEP))
    args = ap.parse_args()
    h = args.horizon
    sw_only = sleep_wake_only_records()
    res_dir = args.out if args.out else RES

    if args.phase == "sweep":
        rows = [r for ds in args.datasets for model in args.models
                for r in sweep(ds, model, args.sweep_horizons, sw_only)]
        df = pd.DataFrame(rows)
        tested = df.p.notna()
        df.loc[tested, "p_holm"] = st.holm(df.loc[tested, "p"].values)
        df.to_csv(res_dir / "v3_horizon_sweep.csv", index=False)
        LOG.info("sweep -> %s", res_dir / "v3_horizon_sweep.csv")
        return
    if args.phase == "paired":
        rows = [r for ds in args.datasets for model in args.models for r in paired_change(ds, model, h, sw_only)]
        holm(pd.DataFrame(rows)).to_csv(res_dir / f"{tag(h)}_paired_change.csv", index=False)
        LOG.info("paired changes -> %s", res_dir / f"{tag(h)}_paired_change.csv")
        return

    records = [r for r in test_records(args.datasets) if r not in sw_only]
    if args.limit:
        records = records[:args.limit]
    LOG.info("%d test records (%s), sleep/wake-only excluded, horizon %gs", len(records), ", ".join(args.datasets), h)
    t0 = time.time()
    if args.phase in ("all", "build"):
        build(records, args.workers, h)
        LOG.info("build finished in %.0fs", time.time() - t0)
    if args.phase == "build":
        return

    built = read_build_log(h)
    built = built[built.record.isin(records)]
    missing = sorted(set(records) - set(built.record))
    if missing:
        LOG.error("%d records failed to build and are left out: %s", len(missing), missing[:10])
    keep = set(built.record)
    pdir = args.out / "predictions" if args.out else pred_dir(h)
    if args.threads:
        import torch

        torch.set_num_threads(args.threads)
    t1 = time.time()
    if args.phase in ("all", "score"):
        for ds in args.datasets:
            for model in args.models:
                predictions(ds, model, keep, pdir, h, args.device)
        LOG.info("scoring finished in %.0fs", time.time() - t1)
    if args.phase == "score":
        return

    metrics, strata = [], []
    for ds in args.datasets:
        for model in args.models:
            path = pdir / f"{ds}_{window_tag(W)}_{model}.parquet"
            if not path.exists():
                raise RuntimeError(f"missing {path}; run --phase score first")
            m, s = evaluate(ds, model, pd.read_parquet(path), sw_only, h)
            metrics.append(m)
            strata += s
    LOG.info("evaluation finished in %.0fs", time.time() - t1)
    res_dir.mkdir(parents=True, exist_ok=True)
    checks = [pd.read_csv(pdir / f"{ds}_{window_tag(W)}_{model}_check.csv") for ds in args.datasets for model in args.models]
    pd.concat(checks).to_csv(pdir / "score_checks.csv", index=False)
    pd.DataFrame(metrics).to_csv(res_dir / f"{tag(h)}_metrics.csv", index=False)
    pd.DataFrame(strata).to_csv(res_dir / f"{tag(h)}_context_auc.csv", index=False)
    LOG.info("horizon tables -> %s", res_dir)


if __name__ == "__main__":
    main()
