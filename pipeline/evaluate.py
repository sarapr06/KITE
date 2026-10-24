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

from pipeline.config import CONFIG, MODEL_SPECS, Config, config_for_run
from pipeline.datasets import FeatureDataset, SequenceDataset, SpectrogramDataset, make_dataloader
from pipeline.losses import FocalLoss
from pipeline.metrics import (
    find_threshold_for_sensitivity,
    full_report,
    threshold_metrics,
    youden_threshold,
)
from pipeline.models import build_torch_model, load_checkpoint
from pipeline.train import build_or_load_splits, evaluate_split, load_rows, resolve_device
from pipeline.utils import get_logger

LOG = get_logger("pipeline.evaluate")


def load_split_rows(cfg: Config, model_name: str) -> Dict[str, List[dict]]:
    if not cfg.paths.split_path.exists():
        raise RuntimeError("split.json not found. Run train.py first.")
    rows = load_rows(model_name, cfg)
    return build_or_load_splits(rows, cfg)


def load_test_rows(cfg: Config, model_name: str) -> List[dict]:
    return load_split_rows(cfg, model_name)["test"]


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


def evaluate_torch(model_name: str, cfg: Config, threshold_source: str = "val") -> Dict[str, float]:
    device = resolve_device(cfg.train.device)
    out_dir = cfg.paths.model_dir(model_name)
    splits = load_split_rows(cfg, model_name)
    family = MODEL_SPECS[model_name]["family"]

    model = build_torch_model(model_name, cfg)
    model = load_checkpoint(model, out_dir / "best_model.pt", device=str(device))

    def _predict(rows):
        if family in ("stft", "scalogram"):
            ds = SpectrogramDataset(rows, cfg, augment=False)
        else:
            ds = SequenceDataset(rows, cfg)
        _, y, p = evaluate_split(model, make_dataloader(ds, cfg, shuffle=False), device, FocalLoss())
        return y, p

    y_true, y_prob = _predict(splits["test"])
    y_val, p_val = _predict(splits["val"]) if threshold_source == "val" else (None, None)
    save_predictions(out_dir, splits, y_true, y_prob, y_val, p_val)
    return _finalize_report(y_true, y_prob, cfg, out_dir, model_name, y_val, p_val, threshold_source)


def evaluate_sklearn(model_name: str, cfg: Config, threshold_source: str = "val") -> Dict[str, float]:
    out_dir = cfg.paths.model_dir(model_name)
    splits = load_split_rows(cfg, model_name)
    model = joblib.load(out_dir / "best_model.joblib")

    def _predict(rows):
        X, y = FeatureDataset.load_xy(rows)
        if hasattr(model, "predict_proba"):
            return y, model.predict_proba(X)[:, 1]
        return y, 1.0 / (1.0 + np.exp(-model.decision_function(X)))

    y_true, y_prob = _predict(splits["test"])
    y_val, p_val = _predict(splits["val"]) if threshold_source == "val" else (None, None)
    save_predictions(out_dir, splits, y_true, y_prob, y_val, p_val)
    return _finalize_report(y_true, y_prob, cfg, out_dir, model_name, y_val, p_val, threshold_source)


def save_predictions(out_dir: Path, splits, y_test, p_test, y_val=None, p_val=None) -> Path:
    """Per-window predictions (patient, store position, label, probability) for patient-level CIs and strata."""
    import pandas as pd

    parts = []
    for name, y, prob in (("test", y_test, p_test), ("val", y_val, p_val)):
        if y is None:
            continue
        rows = splits[name]
        parts.append(pd.DataFrame({
            "record": [r["patient_id"] for r in rows], "split": name,
            "store_index": [int(r.get("store_index", -1) or -1) for r in rows],
            "event_type": [r.get("event_type", "") for r in rows],
            "label": np.asarray(y).astype(int), "prob": np.asarray(prob, dtype=np.float32),
        }))
    path = out_dir / "predictions.parquet"
    pd.concat(parts, ignore_index=True).to_parquet(path, index=False)
    return path


def _finalize_report(
    y_true, y_prob, cfg, out_dir, model_name, y_val=None, p_val=None, threshold_source="val"
) -> Dict[str, float]:
    # The operating point must be fixed before looking at test labels. The
    # original code tuned it on the test set (sensitivity was exactly 0.900 in
    # every report); "test" is kept only to reproduce those numbers.
    if threshold_source == "val":
        if y_val is None:
            raise ValueError("threshold_source='val' needs validation predictions")
        threshold = find_threshold_for_sensitivity(y_val, p_val, cfg.train.target_sensitivity)
    elif threshold_source == "test":
        LOG.warning("Threshold tuned on TEST labels: sensitivity/specificity are optimistic.")
        threshold = find_threshold_for_sensitivity(y_true, y_prob, cfg.train.target_sensitivity)
    else:
        raise ValueError(f"Unknown threshold_source '{threshold_source}'")
    report = full_report(
        y_true, y_prob, threshold=threshold, target_sensitivity=cfg.train.target_sensitivity
    )
    report["threshold_source"] = threshold_source
    if y_val is not None:
        youden = youden_threshold(y_val, p_val)
        report["youden_threshold_val"] = youden
        report["at_youden"] = threshold_metrics(y_true, y_prob, youden)
    report["n_test_windows"] = int(len(y_true))
    report["n_test_positives"] = int(np.sum(y_true))
    report["target_sensitivity"] = cfg.train.target_sensitivity
    report["model"] = model_name
    report["window_sec"] = float(cfg.window.window_sec)
    report["dataset"] = getattr(cfg, "dataset", "shhs2")
    spec = MODEL_SPECS[model_name]
    report["rank"] = spec["rank"]
    report["signal"] = spec["signal"]
    report["ref"] = spec["ref"]

    LOG.info("=== Test metrics (%s) ===", model_name)
    for k in (
        "pr_auc",
        "prevalence",
        "pr_auc_norm",
        "roc_auc",
        "sensitivity",
        "specificity",
        "accuracy",
        "f2",
        "threshold",
    ):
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
    )
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument(
        "--output-tag",
        type=str,
        default=None,
        help="Read checkpoints from pipeline_outputs/<window>_<tag>/.",
    )
    parser.add_argument(
        "--threshold-source",
        choices=["val", "test"],
        default="val",
        help="Where the operating threshold is chosen. 'test' reproduces the original "
        "(optimistic) reports and should not be used for publication.",
    )
    parser.add_argument("--design", choices=["v2", "v3"], default="v2")
    args = parser.parse_args()

    cfg = config_for_run(args.window_sec, args.dataset, design=args.design)
    if args.target_sensitivity is not None:
        cfg.train.target_sensitivity = args.target_sensitivity
    if args.device is not None:
        cfg.train.device = args.device
    if args.image_size is not None:
        cfg.image.image_size = (args.image_size, args.image_size)
    if args.output_tag:
        cfg.paths.output_dir = Path(str(cfg.paths.output_dir) + f"_{args.output_tag}")
    cfg.paths.ensure_dirs()
    LOG.info("window_sec=%.1f | outputs=%s", cfg.window.window_sec, cfg.paths.output_dir)

    if MODEL_SPECS[args.model]["trainer"] == "torch":
        evaluate_torch(args.model, cfg, args.threshold_source)
    else:
        evaluate_sklearn(args.model, cfg, args.threshold_source)


if __name__ == "__main__":
    main()
