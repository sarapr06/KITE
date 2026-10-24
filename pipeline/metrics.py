"""Evaluation metrics for rare-event / pre-apnea detection."""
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
    b2 = beta * beta
    denom = b2 * precision + recall
    return _safe_div((1 + b2) * precision * recall, denom)


def threshold_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    precision = _safe_div(tp, tp + fp)
    npv = _safe_div(tn, tn + fn)
    n = tp + tn + fp + fn
    accuracy = _safe_div(tp + tn, n)
    # Prevalence-robust summaries: accuracy alone is misleading when the test
    # set is 57-89% positive (always-positive scores the prevalence).
    balanced_accuracy = 0.5 * (sensitivity + specificity)
    mcc_den = np.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = _safe_div(float(tp) * tn - float(fp) * fn, mcc_den)
    p_obs = accuracy
    p_exp = _safe_div(float(tp + fp) * (tp + fn) + float(tn + fn) * (tn + fp), float(n) * n)
    kappa = _safe_div(p_obs - p_exp, 1.0 - p_exp)
    lr_pos = _safe_div(sensitivity, 1.0 - specificity) if specificity < 1.0 else float("inf")
    lr_neg = _safe_div(1.0 - sensitivity, specificity)
    dor = _safe_div(lr_pos, lr_neg) if lr_neg > 0 else float("inf")
    return {
        "threshold": float(threshold),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "npv": npv,
        "f2": fbeta(precision, sensitivity, beta=2.0),
        "f1": fbeta(precision, sensitivity, beta=1.0),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "mcc": mcc,
        "kappa": kappa,
        "lr_pos": lr_pos,
        "lr_neg": lr_neg,
        "dor": dor,
    }


def youden_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Threshold maximising sensitivity + specificity - 1 (choose on validation)."""
    from sklearn.metrics import roc_curve

    y_true = np.asarray(y_true).astype(int)
    if len(np.unique(y_true)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y_true, np.asarray(y_prob))
    k = int(np.argmax(tpr - fpr))
    return float(min(thr[k], 1.0))


def ranking_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    out = {
        "pr_auc": 0.0,
        "roc_auc": 0.0,
        "prevalence": 0.0,
        "pr_auc_norm": 0.0,
        "pr_auc_lift": 0.0,
    }
    mask = np.isfinite(y_true) & np.isfinite(y_prob)
    y_true = y_true[mask].astype(int)
    y_prob = y_prob[mask]
    if y_true.size == 0 or len(np.unique(y_true)) < 2:
        return out

    pr_auc = float(average_precision_score(y_true, y_prob))
    prevalence = float(y_true.mean())
    out["pr_auc"] = pr_auc
    out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    out["prevalence"] = prevalence
    # A chance classifier scores PR-AUC == prevalence, which differs sharply
    # between window lengths (57% at 60 s vs 85% at 5 s). Rescaling so chance
    # maps to 0 and perfect maps to 1 is what makes windows comparable.
    out["pr_auc_norm"] = _safe_div(pr_auc - prevalence, 1.0 - prevalence)
    out["pr_auc_lift"] = _safe_div(pr_auc, prevalence)
    return out


def find_threshold_for_sensitivity(
    y_true: np.ndarray, y_prob: np.ndarray, target_sensitivity: float = 0.90
) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob)
    if len(np.unique(y_true)) < 2:
        return 0.5
    _, recall, thresholds = precision_recall_curve(y_true, y_prob)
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
    report: Dict[str, float] = {}
    report.update(ranking_metrics(y_true, y_prob))
    if threshold is None:
        threshold = find_threshold_for_sensitivity(y_true, y_prob, target_sensitivity)
    report.update(threshold_metrics(y_true, y_prob, threshold))
    return report
