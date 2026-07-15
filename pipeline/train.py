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

from pipeline.config import CONFIG, MODEL_SPECS, Config
from pipeline.datasets import FeatureDataset, SequenceDataset, SpectrogramDataset, make_dataloader
from pipeline.losses import FocalLoss, compute_sampler_weights
from pipeline.metrics import ranking_metrics, threshold_metrics
from pipeline.models import build_model, build_torch_model
from pipeline.utils import get_logger, read_manifest, set_seed, split_patients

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


def build_or_load_splits(rows: List[dict], cfg: Config) -> Dict[str, List[dict]]:
    """Reuse shared split.json when present so all models share patients."""
    patient_ids = [r["patient_id"] for r in rows]
    if cfg.paths.split_path.exists():
        with open(cfg.paths.split_path) as f:
            split_ids = json.load(f)
    else:
        split_ids = split_patients(
            patient_ids,
            cfg.split.train_frac,
            cfg.split.val_frac,
            cfg.split.test_frac,
            seed=cfg.split.seed,
        )
        cfg.paths.output_dir.mkdir(parents=True, exist_ok=True)
        with open(cfg.paths.split_path, "w") as f:
            json.dump(split_ids, f, indent=2)

    id_to_split = {pid: name for name, ids in split_ids.items() for pid in ids}
    splits: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    for r in rows:
        name = id_to_split.get(r["patient_id"])
        if name:
            splits[name].append(r)
    for name in ("train", "val", "test"):
        n = len(splits[name])
        n_pos = sum(r["label"] == 1 for r in splits[name])
        LOG.info("%s: %d windows (%d pos)", name, n, n_pos)
    return splits


@torch.no_grad()
def evaluate_split(model, loader, device, criterion) -> Tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    losses, ys, ps = [], [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x).view(-1)
        loss = criterion(logits, y)
        losses.append(loss.item())
        ps.append(torch.sigmoid(logits).cpu().numpy())
        ys.append(y.cpu().numpy())
    return (
        float(np.mean(losses)) if losses else 0.0,
        np.concatenate(ys) if ys else np.array([]),
        np.concatenate(ps) if ps else np.array([]),
    )


def _make_torch_dataset(model_name: str, rows: List[dict], cfg: Config, augment: bool):
    family = MODEL_SPECS[model_name]["family"]
    if family in ("stft", "scalogram"):
        return SpectrogramDataset(rows, cfg, augment=augment)
    if family == "sequences":
        return SequenceDataset(rows, cfg)
    raise ValueError(f"No torch dataset for family {family}")


def train_torch(model_name: str, cfg: Config) -> None:
    device = resolve_device(cfg.train.device)
    LOG.info("Training %s on %s", model_name, device)
    rows = read_manifest(manifest_for_model(model_name, cfg))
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
    criterion = FocalLoss(alpha=cfg.train.focal_alpha, gamma=cfg.train.focal_gamma)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
    )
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

    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        train_losses = []
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(x).view(-1)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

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
            if epochs_no_improve >= cfg.train.early_stopping_patience:
                LOG.info("Early stopping at epoch %d", epoch)
                break

    with open(out_dir / "train_log.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "train_loss", "val_loss", "pr_auc", "roc_auc", "sensitivity", "f2"],
        )
        writer.writeheader()
        writer.writerows(log_rows)
    LOG.info("Done %s. Best val PR-AUC=%.4f", model_name, best_metric)


def train_sklearn(model_name: str, cfg: Config) -> None:
    LOG.info("Training sklearn model %s", model_name)
    rows = read_manifest(manifest_for_model(model_name, cfg))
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
    args = parser.parse_args()

    cfg = CONFIG
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if args.lr is not None:
        cfg.train.lr = args.lr
    if args.device is not None:
        cfg.train.device = args.device

    cfg.paths.ensure_dirs()
    set_seed(cfg.split.seed)

    trainer = MODEL_SPECS[args.model]["trainer"]
    if trainer == "torch":
        train_torch(args.model, cfg)
    else:
        train_sklearn(args.model, cfg)


if __name__ == "__main__":
    main()
