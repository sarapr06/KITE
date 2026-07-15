"""Sklearn classical models: RF / SVM / MLP."""
from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from pipeline.config import CONFIG, Config


def build_rf_mu(cfg: Config = CONFIG) -> Any:
    """Rank 6 — Random Forest on MU-proxy SEMG features."""
    return RandomForestClassifier(
        n_estimators=cfg.classical.rf_n_estimators,
        max_depth=cfg.classical.rf_max_depth,
        class_weight="balanced",
        random_state=cfg.classical.random_state,
        n_jobs=-1,
    )


def build_svm_mu(cfg: Config = CONFIG) -> Any:
    """Rank 7 — RBF / coarse-Gaussian SVM on MU-proxy features."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "svm",
                SVC(
                    C=cfg.classical.svm_c,
                    gamma=cfg.classical.svm_gamma,
                    kernel="rbf",
                    probability=True,
                    class_weight="balanced",
                    random_state=cfg.classical.random_state,
                ),
            ),
        ]
    )


def build_mlp(cfg: Config = CONFIG) -> Any:
    """Rank 3 — MLP on wavelet multimodal features."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=cfg.classical.mlp_hidden,
                    max_iter=cfg.classical.mlp_max_iter,
                    random_state=cfg.classical.random_state,
                    early_stopping=True,
                ),
            ),
        ]
    )


def build_rf_eeg_emg(cfg: Config = CONFIG) -> Any:
    """Rank 10 — Random Forest on EEG+EMG handcrafted features."""
    return RandomForestClassifier(
        n_estimators=cfg.classical.rf_n_estimators,
        max_depth=cfg.classical.rf_max_depth,
        class_weight="balanced",
        random_state=cfg.classical.random_state,
        n_jobs=-1,
    )


SKLEARN_BUILDERS = {
    "rf_mu": build_rf_mu,
    "svm_mu": build_svm_mu,
    "mlp": build_mlp,
    "rf_eeg_emg": build_rf_eeg_emg,
}


def build_sklearn_model(name: str, cfg: Config = CONFIG) -> Any:
    if name not in SKLEARN_BUILDERS:
        raise KeyError(f"Unknown sklearn model '{name}'. Choose from {list(SKLEARN_BUILDERS)}")
    return SKLEARN_BUILDERS[name](cfg)
