"""Loss helpers for imbalanced pre-event detection."""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = logits.view(-1).float()
        targets = targets.view(-1).float()
        # Clamp logits for MPS stability (avoids sigmoid/BCE overflow → NaNs).
        logits = logits.clamp(-50.0, 50.0)
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits)
        p_t = (p * targets + (1 - p) * (1 - targets)).clamp(1e-6, 1.0 - 1e-6)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal = alpha_t * (1 - p_t).pow(self.gamma) * bce
        if self.reduction == "mean":
            return focal.mean()
        if self.reduction == "sum":
            return focal.sum()
        return focal


def compute_sampler_weights(labels: List[int]) -> torch.Tensor:
    labels_t = torch.tensor(labels, dtype=torch.long)
    class_counts = torch.bincount(labels_t, minlength=2).float()
    class_counts = torch.clamp(class_counts, min=1.0)
    class_weights = 1.0 / class_counts
    return class_weights[labels_t]


def focal_alpha_from_labels(labels: List[int]) -> float:
    """Weight for the positive class in FocalLoss.

    ``alpha_t = alpha * y + (1-alpha) * (1-y)``, so alpha > 0.5 upweights
    positives. The first SHHS2 run used 0.75, which is right for rare events
    but backwards for 5 s / 10 s windows (~83% positive). Inverse-frequency
    weighting sets alpha to the negative rate.
    """
    n = max(len(labels), 1)
    n_pos = sum(int(y) == 1 for y in labels)
    return float(1.0 - (n_pos / n))
