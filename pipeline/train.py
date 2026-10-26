"""Train any registered model.

Usage (from project root)::

    python -m pipeline.train --model mobilenet
    python -m pipeline.train --model rf_mu --epochs 1
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import torch

from pipeline.config import CONFIG, MODEL_SPECS, Config, config_for_run, config_for_window
from pipeline.datasets import FeatureDataset, SequenceDataset, SpectrogramDataset, make_dataloader
from pipeline.losses import FocalLoss, compute_sampler_weights, focal_alpha_from_labels
from pipeline.metrics import ranking_metrics, threshold_metrics
from pipeline.models import build_model, build_torch_model
from pipeline.utils import get_logger, read_manifest, set_seed, split_patients, subject_key

LOG = get_logger("pipeline.train")


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "mps" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def manifest_for_model(model_name: str, cfg: Config) -> Path:
    family = MODEL_SPECS[model_name]["family"]
    return {
        "stft": cfg.paths.stft_manifest,
        "scalogram": cfg.paths.scalogram_manifest,
        "features_mu": cfg.paths.features_mu_manifest,
        "features_wavelet": cfg.paths.features_wavelet_manifest,
        "features_eeg_emg": cfg.paths.features_eeg_emg_manifest,
        "sequences": cfg.paths.sequences_manifest,
    }[family]


def load_rows(model_name: str, cfg: Config) -> List[dict]:
    """Load the model's manifest, pooling SHHS1+SHHS2 caches for combined runs."""
    if getattr(cfg, "dataset", "shhs2") == "combined":
        rows: List[dict] = []
        for ds in ("shhs1", "shhs2"):
            sub = config_for_run(cfg.window.window_sec, ds, design=getattr(cfg.window, "design", "v2"))
            path = manifest_for_model(model_name, sub)
            if not path.exists():
                raise RuntimeError(
                    f"Combined run needs {path}. Preprocess {ds} at "
                    f"{cfg.window.window_sec:g}s first."
                )
            rows.extend(read_manifest(path))
        return rows
    path = manifest_for_model(model_name, cfg)
    if not path.exists():
        raise RuntimeError(f"Empty/missing manifest for {model_name}: {path}")
    return read_manifest(path)


def build_or_load_splits(rows: List[dict], cfg: Config) -> Dict[str, List[dict]]:
    """Reuse shared split.json when present so all models share patients.

    Combined runs split on visit-agnostic subject ids so Visit 1 and Visit 2
    of the same person cannot leak across train/test.
    """
    combined = getattr(cfg, "dataset", "shhs2") == "combined"
    keys = [subject_key(r["patient_id"]) if combined else r["patient_id"] for r in rows]
    present = set(keys)

    split_ids = None
    if cfg.paths.split_path.exists():
        with open(cfg.paths.split_path) as f:
            split_ids = json.load(f)
        listed = {i for ids in split_ids.values() for i in ids}
        if not (listed & present):
            LOG.warning(
                "split.json at %s has no overlap with current patients; rebuilding.",
                cfg.paths.split_path,
            )
            split_ids = None

    if split_ids is None:
        split_ids = split_patients(
            keys,
            cfg.split.train_frac,
            cfg.split.val_frac,
            cfg.split.test_frac,
            seed=cfg.split.seed,
        )
        cfg.paths.split_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cfg.paths.split_path, "w") as f:
            json.dump(split_ids, f, indent=2)

    key_to_split = {pid: name for name, ids in split_ids.items() for pid in ids}
    splits: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    for r, key in zip(rows, keys):
        name = key_to_split.get(key)
        if name:
            splits[name].append(r)
    for name in ("train", "val", "test"):
        n = len(splits[name])
        n_pos = sum(r["label"] == 1 for r in splits[name])
        LOG.info("%s: %d windows (%d pos)", name, n, n_pos)
    if not splits["train"]:
        raise RuntimeError(
            f"Train split is empty after applying {cfg.paths.split_path}. "
            "Rebuild the split or check dataset patient ids."
        )
    return splits


@torch.no_grad()
def evaluate_split(model, loader, device, criterion) -> Tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    losses, ys, ps = [], [], []
    use_non_blocking = device.type == "cuda"
    for x, y in loader:
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
        x = x.to(device, non_blocking=use_non_blocking)
        y = y.to(device, non_blocking=use_non_blocking)
        logits = model(x).view(-1)
        loss = criterion(logits, y)
        if torch.isfinite(loss):
            losses.append(float(loss.detach().cpu()))
        probs = torch.sigmoid(logits.float().clamp(-50.0, 50.0)).detach().cpu().numpy()
        ps.append(np.nan_to_num(probs, nan=0.5))
        ys.append(y.detach().cpu().numpy())
    return (
        float(np.mean(losses)) if losses else 0.0,
        np.concatenate(ys) if ys else np.array([]),
        np.concatenate(ps) if ps else np.array([]),
    )


def _save_resume_state(
    path: Path,
    *,
    model_name: str,
    model,
    optimizer,
    scheduler,
    epoch: int,
    best_metric: float,
    epochs_no_improve: int,
    log_rows: List[dict],
) -> None:
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "model_name": model_name,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "epoch": epoch,
            "best_metric": float(best_metric),
            "epochs_no_improve": int(epochs_no_improve),
            "log_rows": log_rows,
        },
        tmp,
    )
    tmp.replace(path)


def _torch_param_groups(model, cfg: Config):
    """Higher LR on the classification head for ImageNet-initialized backbones."""
    head_prefixes = ("classifier", "fc", "head")
    head, body = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        top = name.split(".")[0]
        (head if top in head_prefixes else body).append(param)
    lr = cfg.train.lr
    wd = cfg.train.weight_decay
    if not head or not body:
        return [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr}]
    return [
        {"params": body, "lr": lr, "weight_decay": wd},
        {"params": head, "lr": lr * cfg.train.head_lr_mult, "weight_decay": wd},
    ]


def _make_torch_dataset(model_name: str, rows: List[dict], cfg: Config, augment: bool):
    family = MODEL_SPECS[model_name]["family"]
    if family in ("stft", "scalogram"):
        return SpectrogramDataset(rows, cfg, augment=augment)
    if family == "sequences":
        return SequenceDataset(rows, cfg)
    raise ValueError(f"No torch dataset for family {family}")


def train_torch(model_name: str, cfg: Config, splits: Dict[str, List[dict]] | None = None) -> None:
    """Train from the manifest, or from given train/val rows (analysis re-training runs)."""
    device = resolve_device(cfg.train.device)
    LOG.info("Training %s on %s", model_name, device)
    if splits is None:
        rows = load_rows(model_name, cfg)
        if not rows:
            raise RuntimeError(f"Empty manifest for {model_name}. Run preprocess first.")
        splits = build_or_load_splits(rows, cfg)
    out_dir = cfg.paths.model_dir(model_name)

    train_ds = _make_torch_dataset(model_name, splits["train"], cfg, augment=True)
    val_ds = _make_torch_dataset(model_name, splits["val"], cfg, augment=False)

    sampler = None
    if cfg.train.use_weighted_sampler:
        weights = compute_sampler_weights([r["label"] for r in splits["train"]])
        sampler = torch.utils.data.WeightedRandomSampler(
            weights, num_samples=len(weights), replacement=True
        )
    train_loader = make_dataloader(train_ds, cfg, shuffle=(sampler is None), sampler=sampler)
    val_loader = make_dataloader(val_ds, cfg, shuffle=False)

    model = build_torch_model(model_name, cfg).to(device)
    labels = [r["label"] for r in splits["train"]]
    if cfg.train.use_weighted_sampler:
        # Batches are already rebalanced, so keep focal class weights even.
        focal_alpha = 0.5
    else:
        focal_alpha = focal_alpha_from_labels(labels)
    LOG.info("focal_alpha=%.3f (train prevalence=%.3f)", focal_alpha, sum(labels) / max(len(labels), 1))
    criterion = FocalLoss(alpha=focal_alpha, gamma=cfg.train.focal_gamma)
    optimizer = torch.optim.Adam(_torch_param_groups(model, cfg), weight_decay=cfg.train.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=cfg.train.lr_scheduler_factor,
        patience=cfg.train.lr_scheduler_patience,
    )

    best_metric = -np.inf
    epochs_no_improve = 0
    log_rows: List[dict] = []
    ckpt_path = out_dir / "best_model.pt"
    resume_path = out_dir / "last_epoch.pt"

    start_epoch = 1
    if cfg.train.resume and resume_path.exists():
        state = torch.load(resume_path, map_location=device, weights_only=False)
        if state.get("model_name") == model_name:
            model.load_state_dict(state["model_state"])
            optimizer.load_state_dict(state["optimizer_state"])
            scheduler.load_state_dict(state["scheduler_state"])
            best_metric = float(state.get("best_metric", -np.inf))
            epochs_no_improve = int(state.get("epochs_no_improve", 0))
            log_rows = list(state.get("log_rows", []))
            start_epoch = int(state["epoch"]) + 1
            LOG.info("Resuming %s from epoch %d (best %.4f)", model_name, start_epoch, best_metric)
        else:
            LOG.warning("Ignoring checkpoint for %s (belongs to %s)", model_name, state.get("model_name"))

    if start_epoch > cfg.train.epochs:
        LOG.info("%s already trained for %d epochs; nothing to do", model_name, cfg.train.epochs)

    # MPS + pin_memory/non_blocking can produce NaNs; keep transfers simple.
    use_non_blocking = device.type == "cuda"

    for epoch in range(start_epoch, cfg.train.epochs + 1):
        model.train()
        train_losses = []
        for x, y in train_loader:
            x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
            x = x.to(device, non_blocking=use_non_blocking)
            y = y.to(device, non_blocking=use_non_blocking)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x).view(-1)
            loss = criterion(logits, y)
            if not torch.isfinite(loss):
                LOG.warning("Skipping non-finite loss batch (logits finite=%s)",
                            bool(torch.isfinite(logits).all().item()))
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        train_loss = float(np.mean(train_losses)) if train_losses else 0.0
        val_loss, y_true, y_prob = evaluate_split(model, val_loader, device, criterion)
        rank = ranking_metrics(y_true, y_prob)
        thr = threshold_metrics(y_true, y_prob, threshold=0.5)
        scheduler.step(rank["pr_auc"])

        LOG.info(
            "Epoch %02d | train %.4f | val %.4f | PR-AUC %.4f | sens@0.5 %.3f",
            epoch,
            train_loss,
            val_loss,
            rank["pr_auc"],
            thr["sensitivity"],
        )
        log_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "pr_auc": rank["pr_auc"],
                "roc_auc": rank["roc_auc"],
                "sensitivity": thr["sensitivity"],
                "f2": thr["f2"],
            }
        )

        current = rank[cfg.train.early_stopping_metric]
        stop_early = False
        if current > best_metric:
            best_metric = current
            epochs_no_improve = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "val_pr_auc": current,
                    "model_name": model_name,
                },
                ckpt_path,
            )
            LOG.info("  -> checkpoint saved (%.4f)", current)
        else:
            epochs_no_improve += 1
            stop_early = epochs_no_improve >= cfg.train.early_stopping_patience

        # Written every epoch (unlike best_model.pt) so an interrupted run
        # restarts from the next epoch rather than from scratch.
        _save_resume_state(
            resume_path,
            model_name=model_name,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_metric=best_metric,
            epochs_no_improve=epochs_no_improve,
            log_rows=log_rows,
        )

        if stop_early:
            LOG.info("Early stopping at epoch %d", epoch)
            break

    with open(out_dir / "train_log.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "train_loss", "val_loss", "pr_auc", "roc_auc", "sensitivity", "f2"],
        )
        writer.writeheader()
        writer.writerows(log_rows)

    resume_path.unlink(missing_ok=True)
    LOG.info("Done %s. Best val PR-AUC=%.4f", model_name, best_metric)


def train_sklearn(model_name: str, cfg: Config, splits: Dict[str, List[dict]] | None = None) -> None:
    """Fit from the manifest, or from given train/val rows (analysis re-training runs)."""
    LOG.info("Training sklearn model %s", model_name)
    if splits is None:
        rows = load_rows(model_name, cfg)
        if not rows:
            raise RuntimeError(f"Empty manifest for {model_name}. Run preprocess first.")
        splits = build_or_load_splits(rows, cfg)
    out_dir = cfg.paths.model_dir(model_name)

    X_train, y_train = FeatureDataset.load_xy(splits["train"])
    X_val, y_val = FeatureDataset.load_xy(splits["val"])

    model = build_model(model_name, cfg)
    model.fit(X_train, y_train)

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_val)[:, 1]
    else:
        y_prob = model.decision_function(X_val)
        y_prob = 1.0 / (1.0 + np.exp(-y_prob))

    rank = ranking_metrics(y_val, y_prob)
    thr = threshold_metrics(y_val, y_prob, threshold=0.5)
    LOG.info(
        "Val PR-AUC %.4f | ROC-AUC %.4f | sens@0.5 %.3f | acc %.3f",
        rank["pr_auc"],
        rank["roc_auc"],
        thr["sensitivity"],
        thr["accuracy"],
    )

    joblib.dump(model, out_dir / "best_model.joblib")
    with open(out_dir / "train_log.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["pr_auc", "roc_auc", "sensitivity", "specificity", "accuracy", "f2"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "pr_auc": rank["pr_auc"],
                "roc_auc": rank["roc_auc"],
                "sensitivity": thr["sensitivity"],
                "specificity": thr["specificity"],
                "accuracy": thr["accuracy"],
                "f2": thr["f2"],
            }
        )
    LOG.info("Saved %s", out_dir / "best_model.joblib")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a registered pre-apnea model.")
    parser.add_argument("--model", required=True, choices=sorted(MODEL_SPECS.keys()))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", type=str, default=None, choices=["cuda", "cpu", "mps"])
    parser.add_argument(
        "--window-sec",
        type=float,
        default=None,
        help="Pre-apnea window length in seconds (default: config 60).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="shhs2",
        choices=["shhs1", "shhs2", "combined"],
        help="SHHS1, SHHS2, or pooled combined (subject-level split).",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore any last_epoch.pt and train from epoch 1.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help="Square spectrogram/scalogram size (default: 64). 128 is a cheap CNN upgrade.",
    )
    parser.add_argument(
        "--output-tag",
        type=str,
        default=None,
        help="Write checkpoints under pipeline_outputs/<window>_<tag>/ instead of overwriting the baseline.",
    )
    parser.add_argument(
        "--design",
        type=str,
        default="v2",
        choices=["v2", "v3"],
        help="Window sampling design: v2 (original) or v3 (stage-matched, corrected).",
    )
    args = parser.parse_args()

    cfg = config_for_run(args.window_sec, args.dataset, design=args.design)
    cfg.train.resume = not args.fresh
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if args.lr is not None:
        cfg.train.lr = args.lr
    if args.device is not None:
        cfg.train.device = args.device
    if args.image_size is not None:
        cfg.image.image_size = (args.image_size, args.image_size)
    if args.output_tag:
        cfg.paths.output_dir = Path(str(cfg.paths.output_dir) + f"_{args.output_tag}")
        cfg.paths.output_dir.mkdir(parents=True, exist_ok=True)

    cfg.paths.ensure_dirs()
    set_seed(cfg.split.seed)
    LOG.info(
        "dataset=%s | window_sec=%.1f | outputs=%s",
        cfg.dataset,
        cfg.window.window_sec,
        cfg.paths.output_dir,
    )

    trainer = MODEL_SPECS[args.model]["trainer"]
    if trainer == "torch":
        train_torch(args.model, cfg)
    else:
        train_sklearn(args.model, cfg)


if __name__ == "__main__":
    main()
