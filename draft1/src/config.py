"""Central configuration for the SHHS2 pre-apnea/hypopnea EMG detector.

All hyperparameters, filesystem paths, and signal-processing constants live
here so the rest of the codebase never hard-codes magic numbers.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

# draft1/src -> draft1 -> kite (project root with data/, outputs/, archives).
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Optional env overrides let us move heavy I/O off a slow/flaky USB onto a
# fast internal disk without touching code:
#   KITE_DATA_ROOT   -> parent of edf/ and annotations/
#   KITE_CACHE_ROOT  -> parent of spectrograms/ and manifest.csv
#   KITE_OUTPUT_ROOT -> training artifacts (checkpoints, logs, reports)
_DATA_ROOT = Path(os.environ.get("KITE_DATA_ROOT", PROJECT_ROOT / "data"))
_CACHE_ROOT = Path(os.environ.get("KITE_CACHE_ROOT", PROJECT_ROOT / "cache"))
_OUTPUT_ROOT = Path(os.environ.get("KITE_OUTPUT_ROOT", PROJECT_ROOT / "outputs"))


@dataclass
class Paths:
    """Filesystem layout for raw archives, extracted data, and caches."""

    project_root: Path = PROJECT_ROOT

    # Raw archives as downloaded from OneDrive (live in the project root).
    dataset_zip: Path = PROJECT_ROOT / "SHHS2_Dataset.zip"
    annotation_zip: Path = PROJECT_ROOT / "SHHS2_Annotation.zip"

    # Extracted data (override parent with KITE_DATA_ROOT).
    data_dir: Path = _DATA_ROOT
    edf_dir: Path = _DATA_ROOT / "edf"
    annot_dir: Path = _DATA_ROOT / "annotations"

    # Cached spectrograms + manifest produced by preprocess.py.
    cache_dir: Path = _CACHE_ROOT
    spectrogram_dir: Path = _CACHE_ROOT / "spectrograms"
    manifest_path: Path = _CACHE_ROOT / "manifest.csv"

    # Training artifacts.
    output_dir: Path = _OUTPUT_ROOT
    checkpoint_path: Path = _OUTPUT_ROOT / "best_model.pt"
    log_path: Path = _OUTPUT_ROOT / "train_log.csv"
    report_path: Path = _OUTPUT_ROOT / "report.json"

    def ensure_dirs(self) -> None:
        """Create every writable directory the pipeline needs."""
        for d in (
            self.data_dir,
            self.edf_dir,
            self.annot_dir,
            self.cache_dir,
            self.spectrogram_dir,
            self.output_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


@dataclass
class SignalConfig:
    """Chin-EMG extraction and filtering parameters."""

    # Candidate channel labels for the chin EMG across SHHS EDF exports.
    # Matching is case-insensitive and substring-based (see data_loader).
    emg_channel_candidates: List[str] = field(
        default_factory=lambda: ["EMG", "Chin", "EMG1", "EMG2", "L Chin", "R Chin"]
    )

    # Target sampling rate (Hz). The raw signal is resampled to this so every
    # window has an identical shape. SHHS2 chin EMG is sampled at 128 Hz
    # (Nyquist 64 Hz), so we keep 128 to avoid needless resampling.
    target_fs: float = 128.0

    # Bandpass filter (Hz). The high cutoff is capped adaptively at run time to
    # min(bp_high, 0.45 * fs) because Nyquist may be below 100 Hz.
    bp_low: float = 10.0
    bp_high: float = 100.0
    bp_order: int = 4

    # Powerline notch (Hz). SHHS is a US study -> 60 Hz.
    notch_freq: float = 60.0
    notch_q: float = 30.0


@dataclass
class WindowConfig:
    """Windowing rules for positive (pre-event) and negative (normal) samples."""

    # Length of every extracted window (seconds).
    window_sec: float = 60.0

    # Positive windows end exactly at the event onset (60 s immediately
    # preceding). A small guard prevents leaking the event itself.
    pre_event_gap_sec: float = 0.0

    # Negative windows must have NO respiratory event within +/- this many
    # seconds of the window (2 minutes per spec).
    negative_guard_sec: float = 120.0

    # Max negative windows sampled per patient (keeps the dataset balanced-ish
    # before class weighting). Set to None for unlimited.
    max_negatives_per_patient: int = 20

    # Respiratory event concepts (lower-cased substring match) that define the
    # positive class.
    apnea_keywords: Tuple[str, ...] = ("apnea",)
    hypopnea_keywords: Tuple[str, ...] = ("hypopnea",)


@dataclass
class STFTConfig:
    """Short-Time Fourier Transform settings for spectrogram generation."""

    nperseg: int = 128
    noverlap: int = 96  # 75% overlap
    nfft: int = 128
    # Clip log-power spectrogram to this dynamic range (dB) before normalizing.
    top_db: float = 80.0


@dataclass
class SplitConfig:
    """Patient-level train/val/test split."""

    train_frac: float = 0.70
    val_frac: float = 0.15
    test_frac: float = 0.15
    seed: int = 42


@dataclass
class ModelConfig:
    """MobileNetV2 architecture options."""

    pretrained: bool = True
    # 3 = duplicate spectrogram across RGB channels to reuse ImageNet weights.
    # 1 = single-channel input (first conv weights averaged).
    in_channels: int = 3
    # Resize spectrograms to this (H, W) before feeding the CNN. 64 keeps CPU
    # training tractable; MobileNetV2 handles non-224 inputs fine. Bump to
    # 128/224 on a GPU machine for higher fidelity.
    image_size: Tuple[int, int] = (64, 64)
    dropout: float = 0.2


@dataclass
class TrainConfig:
    """Optimization and training-loop hyperparameters."""

    batch_size: int = 32
    # 0 = load in the main process (cheap .npy reads; avoids macOS DataLoader
    # worker-spawn overhead that starves CPU-bound training). Raise on Linux/GPU.
    num_workers: int = 0
    epochs: int = 50
    lr: float = 1e-4
    weight_decay: float = 1e-4

    # Focal loss parameters.
    focal_alpha: float = 0.75  # weight on the positive (rare) class
    focal_gamma: float = 2.0

    # Balance minibatches with a WeightedRandomSampler.
    use_weighted_sampler: bool = True

    # Early stopping is driven by validation PR-AUC (NOT loss).
    early_stopping_patience: int = 8
    early_stopping_metric: str = "pr_auc"

    # LR scheduler (ReduceLROnPlateau on val PR-AUC).
    lr_scheduler_patience: int = 4
    lr_scheduler_factor: float = 0.5

    # Target sensitivity used when tuning the decision threshold at eval time.
    target_sensitivity: float = 0.90

    device: str = "cuda"  # falls back to cpu automatically in code


@dataclass
class Config:
    """Top-level bundle passed around the codebase."""

    paths: Paths = field(default_factory=Paths)
    signal: SignalConfig = field(default_factory=SignalConfig)
    window: WindowConfig = field(default_factory=WindowConfig)
    stft: STFTConfig = field(default_factory=STFTConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


# A ready-to-import default instance.
CONFIG = Config()
