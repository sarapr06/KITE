"""Score the stage-labelled evaluation negatives with the existing (v2) models.

``analysis.patient_pass`` writes, for every test-set recording and window
length, new reproducibly-seeded negative windows under ``cache/v2/eval_stage``:

* ``protocol``: the pipeline's own negative sampler (any stage, <=20/patient)
  with a crc32 seed -- used to check that the re-evaluation reproduces the
  original AUC;
* ``stage``: up to 8 single-stage windows per stage (W, N1, N2, N3, REM),
  >=120 s from any event -- used for stage-matched comparisons.

Positives are the cached ones (already scored by ``analysis.infer_cached``),
so a stage-matched AUC compares the same positive windows against negatives
of a known stage. The DCNN is not included (scalograms were not regenerated).

Usage::

    python -m analysis.infer_eval_stage --device mps
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from analysis.common import EVAL_CACHE, PRED_DIR, WINDOWS
from analysis.infer_cached import SklearnJob, TorchJob
from pipeline.config import config_for_run, window_tag
from pipeline.utils import get_logger, set_seed, subject_key

LOG = get_logger("analysis.infer_eval_stage")

FLUSH = 2048
FAMILY_MODELS = {
    "stft": ["efficientnet", "mobilenet", "vgg16", "resnet50"],
    "features_mu": ["rf_mu"],
}


def test_records(dataset: str) -> list:
    split = json.load(open(config_for_run(10.0, dataset).paths.split_path))["test"]
    if dataset != "combined":
        return sorted(split)
    return sorted(f"{c}-{s}" for s in split for c in ("shhs1", "shhs2"))


def run(window: float, family: str, device, datasets=("shhs1", "shhs2", "combined")) -> None:
    jobs = {}
    for ds in datasets:
        for m in FAMILY_MODELS[family]:
            out = PRED_DIR / "eval_stage" / f"{ds}_{window_tag(window)}_{m}.parquet"
            if out.exists():
                continue
            jobs[(ds, m)] = (TorchJob(ds, window, m, device) if family == "stft"
                             else SklearnJob(ds, window, m))
    if not jobs:
        return
    need = defaultdict(list)   # record -> datasets that test it
    for ds in {d for d, _ in jobs}:
        for rec in test_records(ds):
            need[rec].append(ds)
    results = defaultdict(list)
    buf_x, buf_meta = [], []   # records are scored in blocks of >= FLUSH windows (few padded batches)

    def flush() -> None:
        if not buf_x:
            return
        X = np.concatenate(buf_x)
        bounds = np.cumsum([0] + [len(x) for x in buf_x])
        for (ds, m), job in jobs.items():
            idx = [k for k, (_, dss) in enumerate(buf_meta) if ds in dss]
            if not idx:
                continue
            sel = np.concatenate([np.arange(bounds[k], bounds[k + 1]) for k in idx])
            prob = job.predict(X[sel])
            off = 0
            for k in idx:
                n = bounds[k + 1] - bounds[k]
                df = buf_meta[k][0].copy()
                df["prob"] = prob[off:off + n]
                results[(ds, m)].append(df)
                off += n
        buf_x.clear()
        buf_meta.clear()

    t0 = time.time()
    for i, (rec, dss) in enumerate(sorted(need.items()), 1):
        cohort = rec.split("-")[0]
        d = EVAL_CACHE / cohort / window_tag(window) / family
        npy, js = d / f"{rec}.npy", d / f"{rec}.json"
        if not npy.exists():
            continue
        meta = json.loads(js.read_text())
        x = np.load(npy).astype(np.float32)
        base = pd.DataFrame({
            "record": rec, "neg_set": meta["neg_set"], "stage": meta["stage"],
            "purity": meta["purity"], "t_start": meta["t_start"], "label": 0,
        })
        buf_x.append(x)
        buf_meta.append((base, dss))
        if sum(len(b) for b in buf_x) >= FLUSH:
            flush()
        if i % 200 == 0:
            LOG.info("  %s %s %d/%d (%.0fs)", window_tag(window), family, i, len(need), time.time() - t0)
    flush()
    for (ds, m), parts in results.items():
        out = PRED_DIR / "eval_stage" / f"{ds}_{window_tag(window)}_{m}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(parts, ignore_index=True).to_parquet(out, index=False)
        LOG.info("wrote %s", out.name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    ap.add_argument("--windows", type=float, nargs="*", default=[10.0, 20.0, 5.0, 15.0, 60.0])
    args = ap.parse_args()
    set_seed(42)
    dev = torch.device(args.device if args.device != "mps" or torch.backends.mps.is_available() else "cpu")
    for w in args.windows:
        for fam in ("stft", "features_mu"):
            for ds in ("shhs1", "shhs2", "combined"):   # one dataset's models resident at a time
                run(w, fam, dev, datasets=(ds,))


if __name__ == "__main__":
    main()
