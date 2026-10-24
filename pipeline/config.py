"""Central configuration for the multi-model SHHS2 pre-apnea pipeline.

Pre-apnea framing (default 60 s before onset; also supports 5 s / 10 s sweeps).
Paper-style representations and architectures are adapted to SHHS2 channels
(chin EMG, ECG, EEG).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_DATA_ROOT = Path(os.environ.get("KITE_DATA_ROOT", PROJECT_ROOT / "data"))
_CACHE_ROOT = Path(os.environ.get("KITE_CACHE_ROOT", PROJECT_ROOT / "cache" / "v2"))
_OUTPUT_ROOT = Path(os.environ.get("KITE_OUTPUT_ROOT", PROJECT_ROOT / "pipeline_outputs"))

# Window lengths used for the pre-apnea horizon sweep.
WINDOW_SWEEP_SEC: Tuple[float, ...] = (5.0, 10.0, 15.0, 20.0, 60.0)

# Chin-EMG-only bake-off (drop EMG+ECG / EEG+EMG / ECG+EMG models).
EMG_ONLY_MODELS: Tuple[str, ...] = (
    "efficientnet",
    "mobilenet",
    "vgg16",
    "resnet50",
    "rf_mu",
    "svm_mu",
    "dcnn_scalogram",
)
EMG_FAMILIES: Tuple[str, ...] = ("stft", "scalogram", "features_mu")
DATASETS: Tuple[str, ...] = ("shhs1", "shhs2", "combined")

SHHS1_EDF_DIR = _DATA_ROOT / "nsrr" / "shhs" / "polysomnography" / "edfs" / "shhs1"
SHHS1_ANNOT_DIR = (
    _DATA_ROOT / "nsrr" / "shhs" / "polysomnography" / "annotations-events-nsrr" / "shhs1"
)


def window_tag(window_sec: float) -> str:
    """Filesystem-safe tag, e.g. 5.0 -> 'w5s'."""
    return f"w{int(round(float(window_sec)))}s"


def _paths_for_cache_root(cache_root: Path, output_root: Path) -> "Paths":
    """Build a Paths object rooted at the given cache/output directories."""
    return Paths(
        project_root=PROJECT_ROOT,
        data_dir=_DATA_ROOT,
        edf_dir=_DATA_ROOT / "edf",
        annot_dir=_DATA_ROOT / "annotations",
        cache_dir=cache_root,
        stft_dir=cache_root / "stft",
        scalogram_dir=cache_root / "scalogram",
        features_mu_dir=cache_root / "features_mu",
        features_wavelet_dir=cache_root / "features_wavelet",
        features_eeg_emg_dir=cache_root / "features_eeg_emg",
        sequences_dir=cache_root / "sequences_ecg_emg",
        stft_manifest=cache_root / "stft_manifest.csv",
        scalogram_manifest=cache_root / "scalogram_manifest.csv",
        features_mu_manifest=cache_root / "features_mu_manifest.csv",
        features_wavelet_manifest=cache_root / "features_wavelet_manifest.csv",
        features_eeg_emg_manifest=cache_root / "features_eeg_emg_manifest.csv",
        sequences_manifest=cache_root / "sequences_manifest.csv",
        output_dir=output_root,
        # Patient split is shared across window lengths for fair comparison.
        split_path=_OUTPUT_ROOT / "split.json",
        comparison_path=output_root / "comparison.csv",
    )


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
        default_factory=lambda: [
            "EMG",
            "Chin",
            "EMG1",
            "EMG2",
            "L Chin",
            "R Chin",
            "Chin1",
            "LChin",
            "RChin",
        ]
    )
    ecg_channel_candidates: List[str] = field(
        default_factory=lambda: ["ECG", "EKG", "ECG1", "ECG2"]
    )
    eeg_channel_candidates: List[str] = field(
        default_factory=lambda: ["EEG", "C3", "C4", "EEG(sec)", "EEG2"]
    )

    # Chin EMG (Moradhasel-style band around motor activity; Nyquist-capped).
    # NOTE: apply_filters caps the upper edge at 0.45*fs, so at 128 Hz the
    # effective pass band is 10-57.6 Hz (plus the 60 Hz notch). Report it as
    # such; 100 Hz is kept only so existing caches stay bit-identical.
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

    # Sampling design. "v2" is the original sampling every reported result
    # used. "v3" fixes the confounds found in the October 2026 review (see
    # pipeline/windows_v3.py): sleep-only, stage-matched, patient-balanced
    # windows with an event-free buffer before each positive window.
    design: str = "v2"
    # v3 only ------------------------------------------------------------
    # Obstructive apnea, mixed apnea, hypopnea; central apneas stay in the
    # guard but are not positives (no upper-airway mechanism).
    positive_kinds: Tuple[str, ...] = ("OA", "MA", "H")
    # Event-free time required between the previous event's end and the
    # window start, so the window is not post-event recovery breathing.
    min_prev_gap_sec: float = 15.0
    # Windows must lie entirely in scored sleep (N1/N2/N3/REM).
    require_sleep: bool = True
    # 1:1 positive:negative pairs within each sleep stage of each patient.
    stage_match: bool = True
    # Matched pairs kept per patient (limits dominance of severe OSA).
    max_pairs_per_patient: int = 40
    # "Unsure" respiratory events also block windows.
    guard_includes_unsure: bool = True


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
    resume: bool = True
    # Head is trained at ``lr * head_lr_mult``; backbone stays at ``lr``.
    head_lr_mult: float = 10.0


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
    dataset: str = "shhs2"


CONFIG = Config()


def config_for_window(window_sec: float, base: Config | None = None) -> Config:
    """Return a Config scoped to a pre-apnea window length.

    - 60 s reuses the existing legacy layout under ``cache/v2`` and
      ``pipeline_outputs`` (already trained).
    - 5 s / 10 s write under ``cache/v2/w5s`` / ``pipeline_outputs/w5s`` etc.
    - Patient ``split.json`` is always shared at ``pipeline_outputs/split.json``.
    """
    cfg = replace(base or CONFIG)
    window_sec = float(window_sec)
    cfg.window = replace(cfg.window, window_sec=window_sec)

    tag = window_tag(window_sec)
    legacy_60 = (
        abs(window_sec - 60.0) < 1e-6
        and (_CACHE_ROOT / "stft").exists()
        and not (_CACHE_ROOT / tag / "stft").exists()
    )
    if legacy_60:
        cache_root = _CACHE_ROOT
        output_root = _OUTPUT_ROOT
    else:
        cache_root = _CACHE_ROOT / tag
        output_root = _OUTPUT_ROOT / tag

    cfg.paths = _paths_for_cache_root(cache_root, output_root)
    cfg.dataset = "shhs2"
    return cfg


def _split_path_for(dataset: str) -> Path:
    """Patient split shared by every window length and by both designs."""
    return {
        "shhs2": _OUTPUT_ROOT / "split.json",
        "shhs1": _OUTPUT_ROOT / "shhs1" / "split.json",
        "combined": _OUTPUT_ROOT / "combined" / "split.json",
    }[dataset]


def _config_v3(window_sec: float, dataset: str, base: Config | None) -> Config:
    """Corrected-sampling layout: cache/v3/<dataset>/wXs, pipeline_outputs/v3/<dataset>/wXs."""
    cfg = replace(base or CONFIG)
    cfg.window = replace(cfg.window, window_sec=window_sec, design="v3")
    tag = window_tag(window_sec)
    paths = _paths_for_cache_root(
        _CACHE_ROOT.parent / "v3" / dataset / tag, _OUTPUT_ROOT / "v3" / dataset / tag
    )
    if dataset == "shhs1":
        paths.edf_dir = SHHS1_EDF_DIR
        paths.annot_dir = SHHS1_ANNOT_DIR
        paths.data_dir = _DATA_ROOT / "nsrr" / "shhs"
    paths.split_path = _split_path_for(dataset)
    cfg.paths = paths
    cfg.dataset = dataset
    return cfg


def config_for_run(
    window_sec: float | None = None,
    dataset: str = "shhs2",
    base: Config | None = None,
    design: str = "v2",
) -> Config:
    """Config scoped to a window length and SHHS visit / pooled run.

    SHHS2 keeps the existing cache/output layout (including legacy 60 s).
    SHHS1 writes under ``cache/v2/shhs1/wXs`` and ``pipeline_outputs/shhs1/wXs``.
    Combined trains on both visits' caches with a subject-level split so the
    same person cannot be in train as Visit 1 and test as Visit 2.

    ``design="v3"`` selects the corrected sampling (see pipeline/windows_v3.py)
    under ``cache/v3`` and ``pipeline_outputs/v3`` with the same patient splits.
    """
    dataset = (dataset or "shhs2").strip().lower()
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset '{dataset}'. Expected one of {DATASETS}.")
    if design == "v3":
        return _config_v3(60.0 if window_sec is None else float(window_sec), dataset, base)
    if design != "v2":
        raise ValueError(f"Unknown design '{design}'. Expected 'v2' or 'v3'.")
    if dataset == "shhs2":
        return (
            config_for_window(window_sec, base)
            if window_sec is not None
            else replace(base or CONFIG, dataset="shhs2")
        )

    window_sec = 60.0 if window_sec is None else float(window_sec)
    cfg = replace(base or CONFIG)
    cfg.window = replace(cfg.window, window_sec=window_sec)
    tag = window_tag(window_sec)
    if dataset == "shhs1":
        paths = _paths_for_cache_root(_CACHE_ROOT / "shhs1" / tag, _OUTPUT_ROOT / "shhs1" / tag)
        paths.edf_dir = SHHS1_EDF_DIR
        paths.annot_dir = SHHS1_ANNOT_DIR
        paths.data_dir = _DATA_ROOT / "nsrr" / "shhs"
        paths.split_path = _OUTPUT_ROOT / "shhs1" / "split.json"
    else:
        paths = _paths_for_cache_root(
            _CACHE_ROOT / "combined" / tag, _OUTPUT_ROOT / "combined" / tag
        )
        paths.split_path = _OUTPUT_ROOT / "combined" / "split.json"
    cfg.paths = paths
    cfg.dataset = dataset
    return cfg


def dataset_label(dataset: str) -> str:
    return {
        "shhs1": "SHHS1 (Visit 1 baseline PSG)",
        "shhs2": "SHHS2 (Visit 2 follow-up PSG)",
        "combined": "SHHS1+SHHS2 pooled (subject-level split)",
    }.get(dataset, dataset)


def parse_window_list(values: Sequence[float] | None) -> List[float]:
    """Normalize a list of window seconds (default = full sweep)."""
    if not values:
        return list(WINDOW_SWEEP_SEC)
    return [float(v) for v in values]

