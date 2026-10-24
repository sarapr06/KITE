"""Re-score every saved checkpoint on its cached validation and test windows.

The original ``pipeline.evaluate`` kept no per-window predictions and picked
the operating threshold on the test labels. This writes one parquet of
per-window probabilities per (dataset, window, model) -- test patients plus a
fixed 40 % sample of validation patients -- so thresholds can be chosen on
validation and every statistic is computed on test patients only.

Each patient store is read once per window length and fed to every model that
needs it (all CNNs share the STFT store; SHHS1/SHHS2/combined share records).
Models stay resident on the device: moving modules between CPU and MPS on
every batch leaked ~12 GB on the 8 GB M1. Results are checkpointed every 400
recordings so an interrupted run resumes instead of restarting.

Usage::

    PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4 \\
        python -m analysis.infer_cached --device mps
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from analysis.common import PRED_DIR
from pipeline.cache_io import load_window
from pipeline.config import EMG_ONLY_MODELS, MODEL_SPECS, config_for_run, window_tag
from pipeline.models.torch_models import build_torch_model, load_checkpoint
from pipeline.train import manifest_for_model
from pipeline.utils import get_logger, set_seed, subject_key

LOG = get_logger("analysis.infer_cached")

VAL_FRACTION = 0.40   # validation patients scored for threshold selection
SEED = 42
BATCH = 128           # MPS memory is wired RAM on the 8 GB M1
FLUSH = 1024          # windows per model call
CHECKPOINT_EVERY = 400


def _val_subset(ids: List[str], frac: float, seed: int = SEED) -> set:
    ids = sorted(set(ids))
    rng = np.random.default_rng(seed)
    k = max(1, int(round(frac * len(ids))))
    return set(rng.choice(ids, size=k, replace=False).tolist())


def models_for(dataset: str, window: float) -> List[str]:
    names = [m for m in EMG_ONLY_MODELS if m != "svm_mu"]
    if dataset == "shhs2":
        names.append("svm_mu")
    out = []
    for m in names:
        d = config_for_run(window, dataset).paths.output_dir / m
        if (d / "best_model.pt").exists() or (d / "best_model.joblib").exists():
            out.append(m)
    return out


def _manifest_frame(model: str, dataset: str, window: float) -> pd.DataFrame:
    """Test rows + a fixed validation sample, as compact columns (not 2.6M dicts)."""
    cohorts = ("shhs1", "shhs2") if dataset == "combined" else (dataset,)
    parts = []
    for c in cohorts:
        path = manifest_for_model(model, config_for_run(window, c))
        parts.append(pd.read_csv(path, usecols=["patient_id", "label", "npy_path", "store_path", "store_index"],
                                 dtype={"patient_id": "category", "npy_path": str, "store_path": "category"},
                                 keep_default_na=False))
    df = pd.concat(parts, ignore_index=True)
    split = json.loads(config_for_run(window, dataset).paths.split_path.read_text())
    key = df.patient_id.astype(str).map(subject_key) if dataset == "combined" else df.patient_id.astype(str)
    lut = {pid: name for name, ids in split.items() for pid in ids}
    which = key.map(lut)
    keep_val = _val_subset(split["val"], VAL_FRACTION)
    sel = (which == "test") | ((which == "val") & key.isin(keep_val))
    out = df[sel].copy()
    out["split"] = which[sel].values
    out["legacy"] = out.store_path.astype(str) == ""
    out["pos_index"] = np.where(out.legacy, out.npy_path.str.extract(r"_(\d+)\.npy$")[0].fillna("-1").astype(int),
                                pd.to_numeric(out.store_index, errors="coerce").fillna(-1).astype(int))
    return out


def _load_record(g: pd.DataFrame) -> np.ndarray:
    if not g.legacy.iloc[0]:
        arr = np.load(str(g.store_path.iloc[0]), mmap_mode="r")
        out = np.asarray(arr[g.pos_index.values], dtype=np.float32)
        del arr
        return out
    return np.stack([np.load(p).astype(np.float32) for p in g.npy_path.values])


def _to_images(x: np.ndarray, size: Tuple[int, int]) -> torch.Tensor:
    """Batch version of SpectrogramDataset.__getitem__ (no augmentation)."""
    x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
    t = torch.from_numpy(x).unsqueeze(1)
    t = F.interpolate(t, size=size, mode="bilinear", align_corners=False)
    return t.repeat(1, 3, 1, 1)


class TorchJob:
    def __init__(self, dataset: str, window: float, model: str, device, image_size: int = 64, out_tag: str = ""):
        cfg = config_for_run(window, dataset)
        cfg.image.pretrained = False
        cfg.image.image_size = (image_size, image_size)
        out_dir = cfg.paths.output_dir
        if out_tag:
            out_dir = Path(str(out_dir) + f"_{out_tag}")
        self.net = load_checkpoint(build_torch_model(model, cfg), out_dir / model / "best_model.pt", device=str(device))
        self.size = (image_size, image_size)
        self.device = device

    @torch.no_grad()
    def predict(self, x: np.ndarray) -> np.ndarray:
        out = []
        for i in range(0, len(x), BATCH):
            chunk = x[i:i + BATCH]
            n = len(chunk)
            if n < BATCH:
                # MPS compiles and caches one graph per input shape; padding every
                # batch to BATCH keeps a single shape (odd tail sizes grew memory to >6 GB).
                chunk = np.concatenate([chunk, np.zeros((BATCH - n,) + chunk.shape[1:], chunk.dtype)])
            t = _to_images(chunk, self.size).to(self.device)
            logits = self.net(t).view(-1).float().clamp(-50, 50)
            out.append(torch.sigmoid(logits).cpu().numpy()[:n])
            del t, logits
        return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)


class SklearnJob:
    def __init__(self, dataset: str, window: float, model: str, out_tag: str = ""):
        out_dir = config_for_run(window, dataset).paths.output_dir
        if out_tag:
            out_dir = Path(str(out_dir) + f"_{out_tag}")
        self.model = joblib.load(out_dir / model / "best_model.joblib")

    def predict(self, x: np.ndarray) -> np.ndarray:
        X = x.reshape(len(x), -1)
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)[:, 1].astype(np.float32)
        s = self.model.decision_function(X)
        return (1.0 / (1.0 + np.exp(-s))).astype(np.float32)


def _out_path(dataset: str, window: float, model: str, tag: str = "") -> Path:
    suffix = f"_{tag}" if tag else ""
    return PRED_DIR / "v2" / f"{dataset}_{window_tag(window)}{suffix}_{model}.parquet"


class Sink:
    """Accumulates (record, split, store_index, is_legacy, label, prob) per job; checkpoints to parts."""

    def __init__(self, path: Path):
        self.path = path
        self.parts_dir = path.with_suffix(".parts")
        self.cols: Dict[str, list] = defaultdict(list)

    def add(self, meta: Dict[str, np.ndarray], prob: np.ndarray) -> None:
        for k, v in meta.items():
            self.cols[k].append(v)
        self.cols["prob"].append(prob)

    def checkpoint(self) -> None:
        if not self.cols:
            return
        self.parts_dir.mkdir(parents=True, exist_ok=True)
        n = len(list(self.parts_dir.glob("part*.parquet")))
        df = pd.DataFrame({k: np.concatenate(v) for k, v in self.cols.items()})
        df.to_parquet(self.parts_dir / f"part{n:04d}.parquet", index=False)
        self.cols = defaultdict(list)

    def finalize(self) -> int:
        self.checkpoint()
        parts = sorted(self.parts_dir.glob("part*.parquet")) if self.parts_dir.exists() else []
        if not parts:
            return 0
        df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
        df.to_parquet(self.path, index=False)
        for p in parts:
            p.unlink()
        (self.parts_dir / "done.json").unlink(missing_ok=True)
        self.parts_dir.rmdir()
        return len(df)


def run_family(window: float, family: str, device, datasets=("shhs1", "shhs2", "combined"),
               out_tag: str = "", image_size: int = 64, only_models=None) -> None:
    jobs, sinks, rows_by_ds = {}, {}, {}
    for ds in datasets:
        cand = (only_models or []) if out_tag else models_for(ds, window)
        for m in cand:
            if MODEL_SPECS[m]["family"] != family or (only_models and m not in only_models):
                continue
            path = _out_path(ds, window, m, out_tag)
            if path.exists():
                LOG.info("skip %s %s %s (done)", ds, window_tag(window), m)
                continue
            jobs[(ds, m)] = (TorchJob(ds, window, m, device, image_size, out_tag)
                             if MODEL_SPECS[m]["trainer"] == "torch" else SklearnJob(ds, window, m, out_tag))
            sinks[(ds, m)] = Sink(path)
        if any(k[0] == ds for k in jobs):
            any_model = next(m for (d, m) in jobs if d == ds)
            rows_by_ds[ds] = _manifest_frame(any_model, ds, window)
    if not jobs:
        return
    # Records already scored in an interrupted run. Every job of this family and
    # window advances together, so one record list (kept with the first sink) suffices.
    done_file = next(iter(sinks.values())).parts_dir / "done.json"
    done = set(json.loads(done_file.read_text())) if done_file.exists() else set()
    # record -> {dataset: rows}; the same windows serve every dataset that tests the record
    groups = {ds: dict(tuple(f.groupby(f.patient_id.astype(str), sort=False))) for ds, f in rows_by_ds.items()}
    need = defaultdict(list)
    for ds, gd in groups.items():
        for rec in gd:
            need[rec].append(ds)
    todo = sorted(r for r in need if r not in done)
    LOG.info("%s %s: %d records (%d already done), jobs=%s", window_tag(window), family, len(need),
             len(need) - len(todo), sorted(f"{d}:{m}" for d, m in jobs))

    buf: Dict[str, List] = defaultdict(list)
    buf_n: Dict[str, int] = defaultdict(int)

    def flush(ds: str) -> None:
        if not buf[ds]:
            return
        x = np.concatenate([b[0] for b in buf[ds]])
        meta = {k: np.concatenate([b[1][k] for b in buf[ds]]) for k in buf[ds][0][1]}
        for (d, m), job in jobs.items():
            if d == ds:
                sinks[(d, m)].add(meta, job.predict(x))
        if device.type == "mps":
            torch.mps.empty_cache()
        buf[ds].clear()
        buf_n[ds] = 0

    def checkpoint(records_done: List[str]) -> None:
        for ds in list(buf):
            flush(ds)
        for s in sinks.values():
            s.checkpoint()
            s.parts_dir.mkdir(parents=True, exist_ok=True)
        done.update(records_done)
        done_file.write_text(json.dumps(sorted(done)))

    t0 = time.time()
    batch_records: List[str] = []
    for i, rec in enumerate(todo, 1):
        for ds in need[rec]:
            g = groups[ds][rec].sort_values(["legacy", "label", "pos_index"], ascending=[True, False, True])
            try:
                x = _load_record(g)
            except Exception as exc:  # logged and skipped
                LOG.warning("load failed %s: %s", rec, exc)
                continue
            meta = {"record": np.array([rec] * len(g), dtype=object), "split": g.split.values.astype(object),
                    "store_index": g.pos_index.values.astype(np.int32), "is_legacy": g.legacy.values,
                    "label": g.label.values.astype(np.int8)}
            buf[ds].append((x, meta))
            buf_n[ds] += len(g)
            if buf_n[ds] >= FLUSH:
                flush(ds)
        batch_records.append(rec)
        if i % CHECKPOINT_EVERY == 0:
            checkpoint(batch_records)
            batch_records = []
            LOG.info("  %d/%d records (%.0fs)", i, len(todo), time.time() - t0)
    checkpoint(batch_records)
    for s in sinks.values():
        n = s.finalize()
        LOG.info("wrote %s (%d rows, %.0fs)", s.path.name, n, time.time() - t0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    ap.add_argument("--windows", type=float, nargs="*", default=[10.0, 20.0, 5.0, 15.0, 60.0])
    ap.add_argument("--families", nargs="*", default=["stft", "scalogram", "features_mu"])
    ap.add_argument("--datasets", nargs="*", default=["shhs1", "shhs2", "combined"])
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--skip-ft", action="store_true")
    args = ap.parse_args()
    set_seed(SEED)
    dev = torch.device(args.device if args.device != "mps" or torch.backends.mps.is_available() else "cpu")
    for w in args.windows:
        for fam in args.families:
            for ds in args.datasets:      # one dataset's models resident at a time (8 GB RAM)
                run_family(w, fam, dev, datasets=(ds,), only_models=args.models)
                gc.collect()
    if not args.skip_ft:
        # SHHS2 10 s fine-tuned models (pipeline_outputs/w10s_ft, 128 px images)
        run_family(10.0, "stft", dev, datasets=("shhs2",), out_tag="ft", image_size=128,
                   only_models=["efficientnet", "mobilenet", "vgg16", "resnet50"])
        run_family(10.0, "scalogram", dev, datasets=("shhs2",), out_tag="ft", image_size=128,
                   only_models=["dcnn_scalogram"])
        run_family(10.0, "features_mu", dev, datasets=("shhs2",), out_tag="ft", only_models=["rf_mu", "svm_mu"])


if __name__ == "__main__":
    main()
