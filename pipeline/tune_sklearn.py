"""Validation-set hyperparameter search for sklearn models.

Fits on the patient-level train split, scores PR-AUC on val, writes the winner
under ``output_dir / model /`` without touching the held-out test set.
"""
from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from pipeline.config import CONFIG, Config
from pipeline.datasets import FeatureDataset
from pipeline.metrics import ranking_metrics, threshold_metrics
from pipeline.utils import get_logger

LOG = get_logger("pipeline.tune_sklearn")

GRIDS: Dict[str, List[Dict[str, Any]]] = {
    "mlp": [
        {"hidden_layer_sizes": h, "alpha": a, "learning_rate_init": lr}
        for h, a, lr in itertools.product(
            [(128, 64), (256, 128), (256, 128, 64)],
            [1e-4, 1e-3],
            [1e-3, 3e-4],
        )
    ],
    "rf_mu": [
        {"n_estimators": n, "max_depth": d, "min_samples_leaf": leaf, "max_features": mf}
        for n, d, leaf, mf in itertools.product(
            [400],
            [20, None],
            [1, 5],
            ["sqrt", 0.3],
        )
    ],
    "rf_eeg_emg": [
        {"n_estimators": n, "max_depth": d, "min_samples_leaf": leaf, "max_features": mf}
        for n, d, leaf, mf in itertools.product(
            [400],
            [20, None],
            [1, 5],
            ["sqrt", 0.3],
        )
    ],
    # Full RBF SVM is quadratic in n (~230k). LinearSVC on a scaled grid is the
    # tractable fine-tune; C is the only real knob.
    "svm_mu": [{"C": c} for c in (0.1, 0.3, 1.0, 3.0, 10.0)],
}


def _build_candidate(name: str, params: Dict[str, Any], cfg: Config):
    rs = cfg.classical.random_state
    if name == "mlp":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        max_iter=400,
                        early_stopping=True,
                        random_state=rs,
                        **params,
                    ),
                ),
            ]
        )
    if name in ("rf_mu", "rf_eeg_emg"):
        return RandomForestClassifier(
            class_weight="balanced",
            random_state=rs,
            n_jobs=-1,
            **params,
        )
    if name == "svm_mu":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "svm",
                    LinearSVC(
                        class_weight="balanced",
                        random_state=rs,
                        max_iter=4000,
                        dual="auto",
                        **params,
                    ),
                ),
            ]
        )
    raise KeyError(name)


def _predict_proba(model, X) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    scores = model.decision_function(X)
    return 1.0 / (1.0 + np.exp(-scores))


def tune_model(
    name: str,
    splits: Dict[str, List[dict]],
    cfg: Config,
    out_dir: Path,
) -> Dict[str, Any]:
    X_train, y_train = FeatureDataset.load_xy(splits["train"])
    X_val, y_val = FeatureDataset.load_xy(splits["val"])
    grid = GRIDS[name]
    LOG.info("%s: %d candidates | train=%d val=%d", name, len(grid), len(y_train), len(y_val))

    best_score = -np.inf
    best_params: Dict[str, Any] = {}
    best_model = None
    rows: List[Dict[str, Any]] = []

    for i, params in enumerate(grid, 1):
        model = _build_candidate(name, params, cfg)
        model.fit(X_train, y_train)
        y_prob = _predict_proba(model, X_val)
        rank = ranking_metrics(y_val, y_prob)
        score = rank["pr_auc"]
        rows.append({"candidate": i, "pr_auc": score, **{k: str(v) for k, v in params.items()}})
        LOG.info("[%d/%d] PR-AUC=%.4f  %s", i, len(grid), score, params)
        if score > best_score:
            best_score = score
            best_params = params
            best_model = model

    assert best_model is not None
    y_prob = _predict_proba(best_model, X_val)
    thr = threshold_metrics(y_val, y_prob, threshold=0.5)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, out_dir / "best_model.joblib")
    with open(out_dir / "tune_log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "model": name,
        "best_params": {k: (None if v is None else v) for k, v in best_params.items()},
        "val_pr_auc": float(best_score),
        "val_sensitivity@0.5": float(thr["sensitivity"]),
        "val_accuracy@0.5": float(thr["accuracy"]),
    }
    with open(out_dir / "tune_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    LOG.info("Winner %s val PR-AUC=%.4f params=%s", name, best_score, best_params)
    return summary
