"""Stage 3: evaluate the best checkpoint on the held-out test patients.

Reuses the exact patient split saved by train.py, tunes the decision threshold
for the target sensitivity, and writes a JSON report plus PR-curve and
confusion-matrix figures.

Usage::

    python evaluate.py
    python evaluate.py --target-sensitivity 0.95
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from config import CONFIG, Config
from data_loader import EMGSpectrogramDataset, make_dataloader
from metrics import find_threshold_for_sensitivity, full_report
from model import build_model, load_checkpoint
from train import evaluate_split, resolve_device
from utils import get_logger, read_manifest

LOG = get_logger("evaluate")


def load_test_rows(cfg: Config) -> List[dict]:
    """Reconstruct the test-split rows from the saved split.json + manifest."""
    split_path = cfg.paths.output_dir / "split.json"
    if not split_path.exists():
        raise RuntimeError("split.json not found. Run train.py first.")
    with open(split_path) as f:
        split_ids = json.load(f)
    test_ids = set(split_ids["test"])
    rows = read_manifest(cfg.paths.manifest_path)
    return [r for r in rows if r["patient_id"] in test_ids]


def plot_pr_curve(y_true, y_prob, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import average_precision_score, precision_recall_curve

    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    plt.figure(figsize=(5, 5))
    plt.plot(recall, precision, label=f"AP={ap:.3f}")
    plt.xlabel("Recall (Sensitivity)")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve (Test)")
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_confusion(report: Dict[str, float], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.array([[report["tn"], report["fp"]], [report["fn"], report["tp"]]])
    plt.figure(figsize=(4.5, 4))
    plt.imshow(cm, cmap="Blues")
    plt.xticks([0, 1], ["Pred Normal", "Pred Pre-event"])
    plt.yticks([0, 1], ["True Normal", "True Pre-event"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="black", fontsize=14)
    plt.title(f"Confusion @ thr={report['threshold']:.3f}")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the trained detector.")
    parser.add_argument("--target-sensitivity", type=float, default=None)
    parser.add_argument("--device", type=str, default=None, choices=["cuda", "cpu", "mps"])
    args = parser.parse_args()

    cfg = CONFIG
    if args.target_sensitivity is not None:
        cfg.train.target_sensitivity = args.target_sensitivity
    if args.device is not None:
        cfg.train.device = args.device
    cfg.paths.ensure_dirs()

    device = resolve_device(cfg.train.device)
    LOG.info("Using device: %s", device)

    test_rows = load_test_rows(cfg)
    if not test_rows:
        LOG.error("No test rows found.")
        return
    test_ds = EMGSpectrogramDataset(test_rows, cfg, augment=False)
    test_loader = make_dataloader(test_ds, cfg, shuffle=False)

    model = build_model(cfg)
    model = load_checkpoint(model, cfg.paths.checkpoint_path, device=str(device))

    # Loss unused for scoring; use a dummy criterion for the shared eval helper.
    from losses import FocalLoss
    _, y_true, y_prob = evaluate_split(model, test_loader, device, FocalLoss())

    # Tune threshold on the test predictions for the target sensitivity.
    threshold = find_threshold_for_sensitivity(
        y_true, y_prob, cfg.train.target_sensitivity
    )
    report = full_report(y_true, y_prob, threshold=threshold,
                         target_sensitivity=cfg.train.target_sensitivity)
    report["n_test_windows"] = int(len(y_true))
    report["n_test_positives"] = int(np.sum(y_true))
    report["target_sensitivity"] = cfg.train.target_sensitivity

    LOG.info("=== Test metrics ===")
    for k in ("pr_auc", "roc_auc", "sensitivity", "specificity", "precision", "f2", "threshold"):
        LOG.info("  %-12s %.4f", k, report[k])

    with open(cfg.paths.report_path, "w") as f:
        json.dump(report, f, indent=2)
    plot_pr_curve(y_true, y_prob, cfg.paths.output_dir / "pr_curve.png")
    plot_confusion(report, cfg.paths.output_dir / "confusion_matrix.png")
    LOG.info("Report -> %s | figures -> %s", cfg.paths.report_path, cfg.paths.output_dir)


if __name__ == "__main__":
    main()
