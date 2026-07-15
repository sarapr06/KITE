"""Central configuration for the multi-model SHHS2 pre-apnea pipeline.

Pre-apnea framing (60 s before onset) is shared across all models. Paper-style
representations and architectures are adapted to SHHS2 channels (chin EMG, ECG, EEG).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_DATA_ROOT = Path(os.environ.get("KITE_DATA_ROOT", PROJECT_ROOT / "data"))
_CACHE_ROOT = Path(os.environ.get("KITE_CACHE_ROOT", PROJECT_ROOT / "cache" / "v2"))
_OUTPUT_ROOT = Path(os.environ.get("KITE_OUTPUT_ROOT", PROJECT_ROOT / "pipeline_outputs"))


@dataclass
class Paths:
    project_root: Path = PROJECT_ROOT
    data_dir: Path = _DATA_ROOT
    edf_dir: Path = _DATA_ROOT / "edf"
    annot_dir: Path = _DATA_ROOT / "annotations"

    cache_dir: Path = _CACHE_ROOT
    stft_dir: Path = _CACHE_ROOT / "stft"
    scalogram_dir: Path = _CACHE_ROOT / "scalogram"
    features_mu_dir: Path = _CACHE_ROOT / "features_mu"
    features_wavelet_dir: Path = _CACHE_ROOT / "features_wavelet"
    features_eeg_emg_dir: Path = _CACHE_ROOT / "features_eeg_emg"
    sequences_dir: Path = _CACHE_ROOT / "sequences_ecg_emg"

    stft_manifest: Path = _CACHE_ROOT / "stft_manifest.csv"
    scalogram_manifest: Path = _CACHE_ROOT / "scalogram_manifest.csv"
    features_mu_manifest: Path = _CACHE_ROOT / "features_mu_manifest.csv"
    features_wavelet_manifest: Path = _CACHE_ROOT / "features_wavelet_manifest.csv"
    features_eeg_emg_manifest: Path = _CACHE_ROOT / "features_eeg_emg_manifest.csv"
    sequences_manifest: Path = _CACHE_ROOT / "sequences_manifest.csv"

    output_dir: Path = _OUTPUT_ROOT
    split_path: Path = _OUTPUT_ROOT / "split.json"
    comparison_path: Path = _OUTPUT_ROOT / "comparison.csv"

    def ensure_dirs(self) -> None:
        for d in (
            self.data_dir,
            self.edf_dir,
            self.annot_dir,
            self.cache_dir,
            self.stft_dir,
            self.scalogram_dir,
            self.features_mu_dir,
            self.features_wavelet_dir,
            self.features_eeg_emg_dir,
            self.sequences_dir,
            self.output_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    def model_dir(self, model_name: str) -> Path:
        p = self.output_dir / model_name
        p.mkdir(parents=True, exist_ok=True)
        return p


@dataclass
class SignalConfig:
    emg_channel_candidates: List[str] = field(
        default_factory=lambda: ["EMG", "Chin", "EMG1", "EMG2", "L Chin", "R Chin", "Chin1"]
    )
    ecg_channel_candidates: List[str] = field(
        default_factory=lambda: ["ECG", "EKG", "ECG1", "ECG2"]
    )
    eeg_channel_candidates: List[str] = field(
        default_factory=lambda: ["EEG", "C3", "C4", "EEG(sec)", "EEG2"]
    )

    # Chin EMG (Moradhasel-style band around motor activity; Nyquist-capped).
    emg_target_fs: float = 128.0
    emg_bp_low: float = 10.0
    emg_bp_high: float = 100.0
    emg_bp_order: int = 4

    # ECG / EEG for multimodal models (ICITEE CNN-LSTM / KBEI MLP style).
    ecg_target_fs: float = 128.0
    ecg_bp_low: float = 0.5
    ecg_bp_high: float = 40.0
    eeg_target_fs: float = 128.0
    eeg_bp_low: float = 0.5
    eeg_bp_high: float = 45.0

    notch_freq: float = 60.0
    notch_q: float = 30.0
    bp_order: int = 4


@dataclass
class WindowConfig:
    window_sec: float = 60.0
    pre_event_gap_sec: float = 0.0
    negative_guard_sec: float = 120.0
    max_negatives_per_patient: int = 20
    apnea_keywords: Tuple[str, ...] = ("apnea",)
    hypopnea_keywords: Tuple[str, ...] = ("hypopnea",)


@dataclass
class STFTConfig:
    """STFT spectrograms (EfficientNet / MobileNet / VGG / ResNet family)."""

    nperseg: int = 128
    noverlap: int = 96
    nfft: int = 128
    top_db: float = 80.0


@dataclass
class CWTConfig:
    """CWT scalograms for DCNN (EMBC 2024 style)."""

    wavelet: str = "morl"
    n_scales: int = 64
    f_min: float = 1.0
    f_max: float = 60.0
    top_db: float = 80.0
    image_size: Tuple[int, int] = (64, 64)


@dataclass
class SplitConfig:
    train_frac: float = 0.70
    val_frac: float = 0.15
    test_frac: float = 0.15
    seed: int = 42


@dataclass
class ImageModelConfig:
    pretrained: bool = True
    in_channels: int = 3
    image_size: Tuple[int, int] = (64, 64)
    dropout: float = 0.2


@dataclass
class CNNLSTMConfig:
    cnn_channels: Tuple[int, ...] = (32, 64, 128)
    lstm_hidden: int = 64
    lstm_layers: int = 1
    dropout: float = 0.3
    # Downsample sequences for tractable training (keep every k-th sample).
    subsample: int = 4


@dataclass
class ClassicalConfig:
    rf_n_estimators: int = 200
    rf_max_depth: int = 20
    svm_c: float = 1.0
    svm_gamma: str = "scale"
    mlp_hidden: Tuple[int, ...] = (128, 64)
    mlp_max_iter: int = 200
    random_state: int = 42


@dataclass
class TrainConfig:
    batch_size: int = 32
    num_workers: int = 0
    epochs: int = 50
    lr: float = 1e-4
    weight_decay: float = 1e-4
    focal_alpha: float = 0.75
    focal_gamma: float = 2.0
    use_weighted_sampler: bool = True
    early_stopping_patience: int = 8
    early_stopping_metric: str = "pr_auc"
    lr_scheduler_patience: int = 4
    lr_scheduler_factor: float = 0.5
    target_sensitivity: float = 0.90
    device: str = "cuda"


# Model registry metadata: which representation + trainer each name uses.
MODEL_SPECS: Dict[str, Dict[str, str]] = {
    "efficientnet": {
        "rank": "1",
        "family": "stft",
        "trainer": "torch",
        "signal": "Chin EMG",
        "ref": "https://doi.org/10.1016/j.bspc.2022.104215",
        "notes": "Spectrogram + EfficientNet-B0 transfer learning (pre-apnea on SHHS2).",
    },
    "mobilenet": {
        "rank": "2",
        "family": "stft",
        "trainer": "torch",
        "signal": "Chin EMG",
        "ref": "https://doi.org/10.1016/j.bspc.2022.104215",
        "notes": "Spectrogram + MobileNetV2 (ported from draft1).",
    },
    "mlp": {
        "rank": "3",
        "family": "features_wavelet",
        "trainer": "sklearn",
        "signal": "EMG+ECG+EEG",
        "ref": "Karimi Moridani et al., 5th KBEI Conf., 2019",
        "notes": "Wavelet nonlinear features -> MLP; adapted to SHHS2 pre-apnea.",
    },
    "vgg16": {
        "rank": "4",
        "family": "stft",
        "trainer": "torch",
        "signal": "Chin EMG",
        "ref": "https://doi.org/10.1016/j.bspc.2022.104215",
        "notes": "Spectrogram + VGG-16 transfer learning.",
    },
    "resnet50": {
        "rank": "5",
        "family": "stft",
        "trainer": "torch",
        "signal": "Chin EMG",
        "ref": "Moradhasel et al., J Sleep Sci 2021; 6(1-2): 32-40",
        "notes": "Spectrogram + ResNet-50 transfer learning.",
    },
    "rf_mu": {
        "rank": "6",
        "family": "features_mu",
        "trainer": "sklearn",
        "signal": "Chin EMG",
        "ref": "https://doi.org/10.1016/j.engappai.2024.109534",
        "notes": "MU-proxy SEMG features (not HD-EMG decomposition) -> Random Forest.",
    },
    "svm_mu": {
        "rank": "7",
        "family": "features_mu",
        "trainer": "sklearn",
        "signal": "Chin EMG",
        "ref": "https://doi.org/10.1016/j.engappai.2024.109534",
        "notes": "MU-proxy SEMG features -> RBF SVM (coarse-Gaussian style).",
    },
    "cnn_lstm": {
        "rank": "8",
        "family": "sequences",
        "trainer": "torch",
        "signal": "ECG+EMG",
        "ref": "https://doi.org/10.1109/ICITEE66631.2025.11338465",
        "notes": "60 s pre-apnea ECG+EMG sequences (paper used 30 s event slices).",
    },
    "dcnn_scalogram": {
        "rank": "9",
        "family": "scalogram",
        "trainer": "torch",
        "signal": "Chin EMG",
        "ref": "https://doi.org/10.1109/EMBC53108.2024.10781604",
        "notes": "CWT scalogram + DCNN.",
    },
    "rf_eeg_emg": {
        "rank": "10",
        "family": "features_eeg_emg",
        "trainer": "sklearn",
        "signal": "EEG+EMG",
        "ref": "https://doi.org/10.1101/2024.10.24.24316077",
        "notes": "Handcrafted EEG+EMG features -> Random Forest.",
    },
}


@dataclass
class Config:
    paths: Paths = field(default_factory=Paths)
    signal: SignalConfig = field(default_factory=SignalConfig)
    window: WindowConfig = field(default_factory=WindowConfig)
    stft: STFTConfig = field(default_factory=STFTConfig)
    cwt: CWTConfig = field(default_factory=CWTConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    image: ImageModelConfig = field(default_factory=ImageModelConfig)
    cnn_lstm: CNNLSTMConfig = field(default_factory=CNNLSTMConfig)
    classical: ClassicalConfig = field(default_factory=ClassicalConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


CONFIG = Config()
