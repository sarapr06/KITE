"""Datasets and dataloaders for torch trainers."""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from pipeline.config import CONFIG, Config
from pipeline.representations.stft import SpectrogramDataset


class SequenceDataset:
    """Dataset over cached ECG+EMG sequence .npy files shaped (2, T)."""

    def __init__(self, rows: List[dict], cfg: Config = CONFIG):
        self.rows = rows
        self.cfg = cfg
        # Pad/truncate to a fixed length based on first sample or config expectation.
        self.target_len: Optional[int] = None
        if rows:
            sample = np.load(rows[0]["npy_path"])
            self.target_len = int(sample.shape[-1])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        import torch

        row = self.rows[idx]
        arr = np.load(row["npy_path"]).astype(np.float32)  # (2, T)
        t = arr.shape[-1]
        if self.target_len is not None and t != self.target_len:
            if t > self.target_len:
                arr = arr[:, : self.target_len]
            else:
                pad = np.zeros((arr.shape[0], self.target_len - t), dtype=np.float32)
                arr = np.concatenate([arr, pad], axis=1)
        x = torch.from_numpy(arr)
        y = torch.tensor(int(row["label"]), dtype=torch.float32)
        return x, y


class FeatureDataset:
    """Thin helper: load feature vectors from manifest into X, y arrays."""

    @staticmethod
    def load_xy(rows: List[dict]):
        xs, ys = [], []
        for r in rows:
            xs.append(np.load(r["npy_path"]).astype(np.float32).ravel())
            ys.append(int(r["label"]))
        return np.stack(xs, axis=0), np.asarray(ys, dtype=np.int64)


def make_dataloader(dataset, cfg: Config = CONFIG, shuffle: bool = False, sampler=None):
    from torch.utils.data import DataLoader

    return DataLoader(
        dataset,
        batch_size=cfg.train.batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=cfg.train.num_workers,
        pin_memory=True,
        drop_last=False,
    )


__all__ = ["SpectrogramDataset", "SequenceDataset", "FeatureDataset", "make_dataloader"]
