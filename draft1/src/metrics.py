"""Evaluation metrics tuned for rare-event detection.

The task prioritizes catching pre-events (high sensitivity), so accuracy is
deliberately excluded from the headline metrics. PR-AUC drives model selection;
F2 and sensitivity summarize operating-point quality.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


def _safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def fbeta(precision: float, recall: float, beta: float = 2.0) -> float:
    """F-beta score; beta=2 weights recall higher than precision."""
    b2 = beta * beta
    denom = b2 * precision + recall
    return _safe_div((1 + b2) * precision * recall, denom)


def threshold_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> Dict[str, float]:
    """Compute confusion-based metrics at a fixed probability threshold."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = _safe_div(tp, tp + fn)  # recall
    specificity = _safe_div(tn, tn + fp)
    precision = _safe_div(tp, tp + fp)
    accuracy = _safe_div(tp + tn, tp + tn + fp + fn)

    return {
        "threshold": float(threshold),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f2": fbeta(precision, sensitivity, beta=2.0),
        "f1": fbeta(precision, sensitivity, beta=1.0),
        "accuracy": accuracy,
    }


def ranking_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Threshold-independent ranking metrics: PR-AUC and ROC-AUC."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob)
    out = {"pr_auc": 0.0, "roc_auc": 0.0}
    if len(np.unique(y_true)) < 2:
        return out  # undefined with a single class present
    out["pr_auc"] = float(average_precision_score(y_true, y_prob))
    out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    return out


def find_threshold_for_sensitivity(
    y_true: np.ndarray, y_prob: np.ndarray, target_sensitivity: float = 0.90
) -> float:
    """Return the highest threshold that still achieves >= target sensitivity.

    Picking the highest such threshold maximizes precision/specificity while
    guaranteeing the required recall.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob)
    if len(np.unique(y_true)) < 2:
        return 0.5

    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    # precision/recall have length n+1; thresholds has length n and aligns with
    # recall[:-1]. Find thresholds meeting the recall target.
    best_thr = 0.0
    found = False
    for thr, rec in zip(thresholds, recall[:-1]):
        if rec >= target_sensitivity:
            best_thr = max(best_thr, float(thr))
            found = True
    return best_thr if found else 0.0


def full_report(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: Optional[float] = None,
    target_sensitivity: float = 0.90,
) -> Dict[str, float]:
    """Bundle ranking + threshold metrics into a single report dict."""
    report: Dict[str, float] = {}
    report.update(ranking_metrics(y_true, y_prob))
    if threshold is None:
        threshold = find_threshold_for_sensitivity(y_true, y_prob, target_sensitivity)
    report.update(threshold_metrics(y_true, y_prob, threshold))
    return report
