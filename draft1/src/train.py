"""Stage 2: train MobileNetV2 on cached spectrograms.

Patient-level split -> weighted sampling -> Focal Loss -> early stopping on
validation PR-AUC. Saves the best checkpoint and the exact split so evaluate.py
scores the identical held-out test patients.

Usage::

    python train.py
    python train.py --epochs 30 --batch-size 128
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from config import CONFIG, Config
from data_loader import EMGSpectrogramDataset, make_dataloader
from losses import FocalLoss, compute_sampler_weights
from metrics import ranking_metrics, threshold_metrics
from model import build_model
from utils import get_logger, read_manifest, set_seed, split_patients

LOG = get_logger("train")


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_splits(cfg: Config) -> Dict[str, List[dict]]:
    """Split manifest rows into train/val/test by patient id."""
    rows = read_manifest(cfg.paths.manifest_path)
    if not rows:
        raise RuntimeError("Manifest is empty. Run preprocess.py first.")

    patient_ids = [r["patient_id"] for r in rows]
    split_ids = split_patients(
        patient_ids,
        cfg.split.train_frac,
        cfg.split.val_frac,
        cfg.split.test_frac,
        seed=cfg.split.seed,
    )
    id_to_split = {}
    for name, ids in split_ids.items():
        for pid in ids:
            id_to_split[pid] = name

    splits: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    for r in rows:
        splits[id_to_split[r["patient_id"]]].append(r)

    # Persist the split for reproducible evaluation.
    split_path = cfg.paths.output_dir / "split.json"
    cfg.paths.output_dir.mkdir(parents=True, exist_ok=True)
    with open(split_path, "w") as f:
        json.dump(split_ids, f, indent=2)

    for name in ("train", "val", "test"):
        n = len(splits[name])
        n_pos = sum(r["label"] == 1 for r in splits[name])
        LOG.info("%s: %d windows (%d pos, %d neg) across %d patients",
                 name, n, n_pos, n - n_pos, len(split_ids[name]))
    return splits


@torch.no_grad()
def evaluate_split(model, loader, device, criterion) -> Tuple[float, np.ndarray, np.ndarray]:
    """Run the model over a loader; return (avg_loss, y_true, y_prob)."""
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


def train(cfg: Config, args) -> None:
    set_seed(cfg.split.seed)
    device = resolve_device(cfg.train.device)
    LOG.info("Using device: %s", device)

    splits = build_splits(cfg)

    train_ds = EMGSpectrogramDataset(splits["train"], cfg, augment=True)
    val_ds = EMGSpectrogramDataset(splits["val"], cfg, augment=False)

    # Weighted sampler to counteract class imbalance in each minibatch.
    sampler = None
    if cfg.train.use_weighted_sampler:
        weights = compute_sampler_weights([r["label"] for r in splits["train"]])
        sampler = torch.utils.data.WeightedRandomSampler(
            weights, num_samples=len(weights), replacement=True
        )

    train_loader = make_dataloader(train_ds, cfg, shuffle=(sampler is None), sampler=sampler)
    val_loader = make_dataloader(val_ds, cfg, shuffle=False)

    model = build_model(cfg).to(device)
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
            "Epoch %02d | train_loss %.4f | val_loss %.4f | PR-AUC %.4f | "
            "ROC-AUC %.4f | sens@0.5 %.3f | F2@0.5 %.3f",
            epoch, train_loss, val_loss, rank["pr_auc"], rank["roc_auc"],
            thr["sensitivity"], thr["f2"],
        )
        log_rows.append({
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
            "pr_auc": rank["pr_auc"], "roc_auc": rank["roc_auc"],
            "sensitivity": thr["sensitivity"], "f2": thr["f2"],
        })

        current = rank[cfg.train.early_stopping_metric]
        if current > best_metric:
            best_metric = current
            epochs_no_improve = 0
            torch.save(
                {"model_state": model.state_dict(), "epoch": epoch,
                 "val_pr_auc": current, "config_in_channels": cfg.model.in_channels},
                cfg.paths.checkpoint_path,
            )
            LOG.info("  -> new best %s=%.4f, checkpoint saved.",
                     cfg.train.early_stopping_metric, current)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.train.early_stopping_patience:
                LOG.info("Early stopping at epoch %d (no PR-AUC gain for %d epochs).",
                         epoch, epochs_no_improve)
                break

    # Persist the training log.
    with open(cfg.paths.log_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["epoch", "train_loss", "val_loss", "pr_auc",
                           "roc_auc", "sensitivity", "f2"])
        writer.writeheader()
        writer.writerows(log_rows)
    LOG.info("Training done. Best val PR-AUC=%.4f. Log -> %s", best_metric, cfg.paths.log_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the pre-apnea EMG detector.")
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
    train(cfg, args)


if __name__ == "__main__":
    main()
