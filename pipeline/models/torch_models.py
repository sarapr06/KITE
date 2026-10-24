"""Torch image classifiers for chin-EMG spectrograms / scalograms."""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

from pipeline.config import CONFIG, Config


def _adapt_first_conv(conv: nn.Conv2d, in_channels: int) -> nn.Conv2d:
    if in_channels == 3:
        return conv
    new_conv = nn.Conv2d(
        in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        bias=conv.bias is not None,
    )
    with torch.no_grad():
        weight = conv.weight
        if in_channels == 1:
            new_conv.weight.copy_(weight.mean(dim=1, keepdim=True))
        else:
            reps = (in_channels + 2) // 3
            tiled = weight.repeat(1, reps, 1, 1)[:, :in_channels]
            new_conv.weight.copy_(tiled * (3.0 / in_channels))
    return new_conv


def _binary_head(in_features: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, 1))


def build_mobilenet(cfg: Config = CONFIG) -> nn.Module:
    """Rank 2 — MobileNetV2 (BSPC 2022)."""
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if cfg.image.pretrained else None
    net = models.mobilenet_v2(weights=weights)
    net.features[0][0] = _adapt_first_conv(net.features[0][0], cfg.image.in_channels)
    net.classifier = _binary_head(net.classifier[-1].in_features, cfg.image.dropout)
    return net


def build_efficientnet(cfg: Config = CONFIG) -> nn.Module:
    """Rank 1 — EfficientNet-B0 (BSPC 2022)."""
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if cfg.image.pretrained else None
    net = models.efficientnet_b0(weights=weights)
    net.features[0][0] = _adapt_first_conv(net.features[0][0], cfg.image.in_channels)
    net.classifier = _binary_head(net.classifier[-1].in_features, cfg.image.dropout)
    return net


def build_vgg16(cfg: Config = CONFIG) -> nn.Module:
    """Rank 4 — VGG-16 (BSPC 2022).

    Uses AdaptiveAvgPool2d(1,1) instead of the default (7,7) so small
    spectrogram inputs (e.g. 64x64) work on MPS, which requires adaptive-pool
    output sizes to divide the feature-map size.
    """
    weights = models.VGG16_Weights.IMAGENET1K_V1 if cfg.image.pretrained else None
    net = models.vgg16(weights=weights)
    net.features[0] = _adapt_first_conv(net.features[0], cfg.image.in_channels)
    net.avgpool = nn.AdaptiveAvgPool2d((1, 1))
    net.classifier = nn.Sequential(
        nn.Flatten(),
        nn.Dropout(p=cfg.image.dropout),
        nn.Linear(512, 1),
    )
    return net


def build_resnet50(cfg: Config = CONFIG) -> nn.Module:
    """Rank 5 — ResNet-50 (J Sleep Sci 2021)."""
    weights = models.ResNet50_Weights.IMAGENET1K_V1 if cfg.image.pretrained else None
    net = models.resnet50(weights=weights)
    net.conv1 = _adapt_first_conv(net.conv1, cfg.image.in_channels)
    net.fc = nn.Linear(net.fc.in_features, 1)
    return net


class DCNNScalogram(nn.Module):
    """Rank 9 — small DCNN for CWT scalograms (EMBC 2024 style)."""

    def __init__(self, in_channels: int = 3, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_dcnn_scalogram(cfg: Config = CONFIG) -> nn.Module:
    return DCNNScalogram(in_channels=cfg.image.in_channels, dropout=cfg.image.dropout)


class CNNLSTM(nn.Module):
    """Rank 8 — CNN-LSTM on ECG+EMG sequences (ICITEE style)."""

    def __init__(
        self,
        in_channels: int = 2,
        cnn_channels=(32, 64, 128),
        lstm_hidden: int = 64,
        lstm_layers: int = 1,
        dropout: float = 0.3,
    ):
        super().__init__()
        layers = []
        prev = in_channels
        for ch in cnn_channels:
            layers.extend(
                [
                    nn.Conv1d(prev, ch, kernel_size=5, padding=2),
                    nn.BatchNorm1d(ch),
                    nn.ReLU(inplace=True),
                    nn.MaxPool1d(2),
                ]
            )
            prev = ch
        self.cnn = nn.Sequential(*layers)
        self.lstm = nn.LSTM(
            input_size=prev,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        h = self.cnn(x)
        h = h.transpose(1, 2)  # (B, T', C)
        out, _ = self.lstm(h)
        return self.head(out[:, -1, :])


def build_cnn_lstm(cfg: Config = CONFIG) -> nn.Module:
    return CNNLSTM(
        in_channels=2,
        cnn_channels=cfg.cnn_lstm.cnn_channels,
        lstm_hidden=cfg.cnn_lstm.lstm_hidden,
        lstm_layers=cfg.cnn_lstm.lstm_layers,
        dropout=cfg.cnn_lstm.dropout,
    )


TORCH_BUILDERS = {
    "efficientnet": build_efficientnet,
    "mobilenet": build_mobilenet,
    "vgg16": build_vgg16,
    "resnet50": build_resnet50,
    "dcnn_scalogram": build_dcnn_scalogram,
    "cnn_lstm": build_cnn_lstm,
}


def build_torch_model(name: str, cfg: Config = CONFIG) -> nn.Module:
    if name not in TORCH_BUILDERS:
        raise KeyError(f"Unknown torch model '{name}'. Choose from {list(TORCH_BUILDERS)}")
    return TORCH_BUILDERS[name](cfg)


def load_checkpoint(model: nn.Module, ckpt_path, device: str = "cpu") -> nn.Module:
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state["model_state"] if "model_state" in state else state)
    model.to(device)
    model.eval()
    return model
