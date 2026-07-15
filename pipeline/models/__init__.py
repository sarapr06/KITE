"""Model registry for all top-10 architectures (lazy torch import)."""
from __future__ import annotations

from typing import Optional

from pipeline.config import MODEL_SPECS, Config

ALL_MODELS = sorted(MODEL_SPECS.keys(), key=lambda n: int(MODEL_SPECS[n]["rank"]))


def build_model(name: str, cfg: Optional[Config] = None):
    from pipeline.config import CONFIG

    cfg = cfg or CONFIG
    spec = MODEL_SPECS[name]
    if spec["trainer"] == "torch":
        from pipeline.models.torch_models import build_torch_model

        return build_torch_model(name, cfg)
    from pipeline.models.sklearn_models import build_sklearn_model

    return build_sklearn_model(name, cfg)


def build_torch_model(name: str, cfg: Optional[Config] = None):
    from pipeline.config import CONFIG
    from pipeline.models.torch_models import build_torch_model as _build

    return _build(name, cfg or CONFIG)


def build_sklearn_model(name: str, cfg: Optional[Config] = None):
    from pipeline.config import CONFIG
    from pipeline.models.sklearn_models import build_sklearn_model as _build

    return _build(name, cfg or CONFIG)


def load_checkpoint(model, ckpt_path, device: str = "cpu"):
    from pipeline.models.torch_models import load_checkpoint as _load

    return _load(model, ckpt_path, device)


__all__ = [
    "ALL_MODELS",
    "MODEL_SPECS",
    "build_model",
    "build_torch_model",
    "build_sklearn_model",
    "load_checkpoint",
]
