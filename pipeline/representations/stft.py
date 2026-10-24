"""STFT spectrograms (EfficientNet / MobileNet / VGG / ResNet family).

Paper family: Moradhasel et al. BSPC 2022 (DOI 10.1016/j.bspc.2022.104215).
Adapted to SHHS2 pre-apnea 60 s windows.
"""
from __future__ import annotations

from typing import List

import numpy as np

from pipeline.cache_io import load_window
from pipeline.config import CONFIG, Config


def signal_to_spectrogram(window: np.ndarray, fs: float, cfg: Config = CONFIG) -> np.ndarray:
    from scipy.signal import stft

    nperseg = min(cfg.stft.nperseg, len(window))
    noverlap = min(cfg.stft.noverlap, nperseg - 1)
    _, _, zxx = stft(
        window,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=cfg.stft.nfft,
        boundary=None,
        padded=False,
    )
    mag = np.abs(zxx)
    log_spec = 20.0 * np.log10(mag + 1e-10)
    log_spec = np.maximum(log_spec, log_spec.max() - cfg.stft.top_db)
    spec_min, spec_max = log_spec.min(), log_spec.max()
    if spec_max - spec_min < 1e-8:
        norm = np.zeros_like(log_spec)
    else:
        norm = (log_spec - spec_min) / (spec_max - spec_min)
    return norm.astype(np.float32)


class SpectrogramDataset:
    """Torch Dataset over cached STFT / scalogram .npy images."""

    def __init__(self, rows: List[dict], cfg: Config = CONFIG, augment: bool = False):
        self.rows = rows
        self.cfg = cfg
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        import torch
        import torch.nn.functional as F

        row = self.rows[idx]
        spec = load_window(row).astype(np.float32)
        spec = np.nan_to_num(spec, nan=0.0, posinf=1.0, neginf=0.0)
        label = int(row["label"])
        tensor = torch.from_numpy(spec).unsqueeze(0).unsqueeze(0)
        h, w = self.cfg.image.image_size
        tensor = F.interpolate(tensor, size=(h, w), mode="bilinear", align_corners=False)
        tensor = tensor.squeeze(0)
        if self.cfg.image.in_channels == 3:
            tensor = tensor.repeat(3, 1, 1)
        if self.augment:
            tensor = _spec_augment(tensor)
        return tensor, torch.tensor(label, dtype=torch.float32)


def _spec_augment(tensor):
    import torch

    _, h, w = tensor.shape
    out = tensor.clone()
    if torch.rand(1).item() < 0.5:
        f = int(torch.randint(0, max(1, h // 8), (1,)).item())
        f0 = int(torch.randint(0, max(1, h - f), (1,)).item())
        out[:, f0 : f0 + f, :] = 0.0
    if torch.rand(1).item() < 0.5:
        t = int(torch.randint(0, max(1, w // 8), (1,)).item())
        t0 = int(torch.randint(0, max(1, w - t), (1,)).item())
        out[:, :, t0 : t0 + t] = 0.0
    return out
