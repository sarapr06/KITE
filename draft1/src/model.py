"""MobileNetV2 classifier for pre-apnea/hypopnea spectrograms.

Lightweight by design (wearable deployment target). The model outputs a single
logit for binary classification and is trained with Focal/BCE loss, so probabilities
come from ``sigmoid`` at inference time.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

from config import CONFIG, Config


def _adapt_first_conv(net: nn.Module, in_channels: int) -> None:
    """Replace MobileNetV2's first conv to accept ``in_channels`` inputs.

    For 1-channel input we average the pretrained RGB kernels so the ImageNet
    features are preserved. For 3-channel input we leave it untouched.
    """
    if in_channels == 3:
        return
    first_conv = net.features[0][0]  # Conv2dNormActivation -> Conv2d
    new_conv = nn.Conv2d(
        in_channels,
        first_conv.out_channels,
        kernel_size=first_conv.kernel_size,
        stride=first_conv.stride,
        padding=first_conv.padding,
        bias=first_conv.bias is not None,
    )
    with torch.no_grad():
        weight = first_conv.weight  # (out, 3, k, k)
        if in_channels == 1:
            new_conv.weight.copy_(weight.mean(dim=1, keepdim=True))
        else:
            # Tile/average to arbitrary channel counts.
            reps = (in_channels + 2) // 3
            tiled = weight.repeat(1, reps, 1, 1)[:, :in_channels]
            new_conv.weight.copy_(tiled * (3.0 / in_channels))
    net.features[0][0] = new_conv


def build_model(cfg: Config = CONFIG) -> nn.Module:
    """Construct a MobileNetV2 with a single-logit binary head."""
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if cfg.model.pretrained else None
    net = models.mobilenet_v2(weights=weights)

    _adapt_first_conv(net, cfg.model.in_channels)

    in_features = net.classifier[-1].in_features
    net.classifier = nn.Sequential(
        nn.Dropout(p=cfg.model.dropout),
        nn.Linear(in_features, 1),  # single logit -> BCE/Focal
    )
    return net


def load_checkpoint(model: nn.Module, ckpt_path, device: str = "cpu") -> nn.Module:
    """Load model weights from a checkpoint saved by train.py."""
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state["model_state"] if "model_state" in state else state)
    model.to(device)
    model.eval()
    return model


if __name__ == "__main__":
    # Sanity check: forward a dummy batch.
    m = build_model()
    c = CONFIG.model.in_channels
    h, w = CONFIG.model.image_size
    x = torch.randn(2, c, h, w)
    y = m(x)
    n_params = sum(p.numel() for p in m.parameters()) / 1e6
    print(f"Output shape: {tuple(y.shape)} | params: {n_params:.2f}M")
