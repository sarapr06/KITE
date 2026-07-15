"""Evaluate a trained model on the shared held-out test patients.

Usage::

    python -m pipeline.evaluate --model mobilenet
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import torch

from pipeline.config import CONFIG, MODEL_SPECS, Config
from pipeline.datasets import FeatureDataset, SequenceDataset, SpectrogramDataset, make_dataloader
from pipeline.losses import FocalLoss
from pipeline.metrics import find_threshold_for_sensitivity, full_report
from pipeline.models import build_torch_model, load_checkpoint
from pipeline.train import evaluate_split, manifest_for_model, resolve_device
from pipeline.utils import get_logger, read_manifest

LOG = get_logger("pipeline.evaluate")


def load_test_rows(cfg: Config, manifest_path: Path) -> List[dict]:
    if not cfg.paths.split_path.exists():
        raise RuntimeError("split.json not found. Run train.py first.")
    with open(cfg.paths.split_path) as f:
        split_ids = json.load(f)
    test_ids = set(split_ids["test"])
    rows = read_manifest(manifest_path)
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
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=14)
    plt.title(f"Confusion @ thr={report['threshold']:.3f}")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def evaluate_torch(model_name: str, cfg: Config) -> Dict[str, float]:
    device = resolve_device(cfg.train.device)
    out_dir = cfg.paths.model_dir(model_name)
    test_rows = load_test_rows(cfg, manifest_for_model(model_name, cfg))
    family = MODEL_SPECS[model_name]["family"]
    if family in ("stft", "scalogram"):
        ds = SpectrogramDataset(test_rows, cfg, augment=False)
    else:
        ds = SequenceDataset(test_rows, cfg)
    loader = make_dataloader(ds, cfg, shuffle=False)

    model = build_torch_model(model_name, cfg)
    model = load_checkpoint(model, out_dir / "best_model.pt", device=str(device))
    _, y_true, y_prob = evaluate_split(model, loader, device, FocalLoss())
    return _finalize_report(y_true, y_prob, cfg, out_dir, model_name)


def evaluate_sklearn(model_name: str, cfg: Config) -> Dict[str, float]:
    out_dir = cfg.paths.model_dir(model_name)
    test_rows = load_test_rows(cfg, manifest_for_model(model_name, cfg))
    X, y_true = FeatureDataset.load_xy(test_rows)
    model = joblib.load(out_dir / "best_model.joblib")
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X)[:, 1]
    else:
        scores = model.decision_function(X)
        y_prob = 1.0 / (1.0 + np.exp(-scores))
    return _finalize_report(y_true, y_prob, cfg, out_dir, model_name)


def _finalize_report(y_true, y_prob, cfg, out_dir, model_name) -> Dict[str, float]:
    threshold = find_threshold_for_sensitivity(y_true, y_prob, cfg.train.target_sensitivity)
    report = full_report(
        y_true, y_prob, threshold=threshold, target_sensitivity=cfg.train.target_sensitivity
    )
    report["n_test_windows"] = int(len(y_true))
    report["n_test_positives"] = int(np.sum(y_true))
    report["target_sensitivity"] = cfg.train.target_sensitivity
    report["model"] = model_name
    spec = MODEL_SPECS[model_name]
    report["rank"] = spec["rank"]
    report["signal"] = spec["signal"]
    report["ref"] = spec["ref"]

    LOG.info("=== Test metrics (%s) ===", model_name)
    for k in ("pr_auc", "roc_auc", "sensitivity", "specificity", "accuracy", "f2", "threshold"):
        LOG.info("  %-12s %.4f", k, report[k])

    with open(out_dir / "report.json", "w") as f:
        json.dump(report, f, indent=2)
    plot_pr_curve(y_true, y_prob, out_dir / "pr_curve.png")
    plot_confusion(report, out_dir / "confusion_matrix.png")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained model.")
    parser.add_argument("--model", required=True, choices=sorted(MODEL_SPECS.keys()))
    parser.add_argument("--target-sensitivity", type=float, default=None)
    parser.add_argument("--device", type=str, default=None, choices=["cuda", "cpu", "mps"])
    args = parser.parse_args()

    cfg = CONFIG
    if args.target_sensitivity is not None:
        cfg.train.target_sensitivity = args.target_sensitivity
    if args.device is not None:
        cfg.train.device = args.device
    cfg.paths.ensure_dirs()

    if MODEL_SPECS[args.model]["trainer"] == "torch":
        evaluate_torch(args.model, cfg)
    else:
        evaluate_sklearn(args.model, cfg)


if __name__ == "__main__":
    main()
