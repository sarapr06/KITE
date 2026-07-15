"""Loss functions for the imbalanced pre-event detection task.

Focal Loss down-weights easy negatives and focuses learning on the rare
pre-apnea/hypopnea windows, which is critical when positives are scarce.
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Binary focal loss operating on raw logits (single-logit output).

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        alpha: weight for the positive class in [0, 1]. The negative class is
            weighted ``1 - alpha``.
        gamma: focusing parameter; higher = more focus on hard examples.
        reduction: 'mean' | 'sum' | 'none'.
    """

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = logits.view(-1)
        targets = targets.view(-1).float()

        # Per-element BCE without reduction.
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits)
        p_t = p * targets + (1 - p) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal = alpha_t * (1 - p_t).pow(self.gamma) * bce

        if self.reduction == "mean":
            return focal.mean()
        if self.reduction == "sum":
            return focal.sum()
        return focal


def compute_pos_weight(labels: List[int]) -> float:
    """Return ``num_negatives / num_positives`` for BCEWithLogits pos_weight."""
    n_pos = sum(1 for l in labels if l == 1)
    n_neg = sum(1 for l in labels if l == 0)
    if n_pos == 0:
        return 1.0
    return n_neg / n_pos


def compute_sampler_weights(labels: List[int]) -> torch.Tensor:
    """Per-sample weights (inverse class frequency) for WeightedRandomSampler."""
    labels_t = torch.tensor(labels, dtype=torch.long)
    class_counts = torch.bincount(labels_t, minlength=2).float()
    class_counts = torch.clamp(class_counts, min=1.0)
    class_weights = 1.0 / class_counts
    return class_weights[labels_t]
