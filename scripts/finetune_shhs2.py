#!/usr/bin/env python3
"""SHHS2 fine-tune pass at the winning 10 s window.

Writes to pipeline_outputs/w10s_ft/ so the original baseline is preserved.

Sklearn models: validation-set grid search (MLP, both RFs, LinearSVC).
Torch models: longer training, prevalence-aware focal loss, 10x head LR,
optional 128 px spectrograms (no cache rebuild — bilinear upsample).

Usage::

    python -u scripts/finetune_shhs2.py --phase sklearn
    python -u scripts/finetune_shhs2.py --phase torch --device mps --epochs 20
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.config import MODEL_SPECS, config_for_window  # noqa: E402
from pipeline.train import build_or_load_splits, manifest_for_model  # noqa: E402
from pipeline.tune_sklearn import GRIDS, tune_model  # noqa: E402
from pipeline.utils import get_logger, read_manifest, set_seed  # noqa: E402

LOG = get_logger("scripts.finetune_shhs2")

SKLEARN_MODELS = [n for n, s in MODEL_SPECS.items() if s["trainer"] == "sklearn"]
TORCH_MODELS = [n for n, s in MODEL_SPECS.items() if s["trainer"] == "torch"]


def _cfg(window: float, tag: str):
    cfg = config_for_window(window)
    cfg.paths.output_dir = Path(str(cfg.paths.output_dir) + f"_{tag}")
    cfg.paths.output_dir.mkdir(parents=True, exist_ok=True)
    return cfg


def phase_sklearn(window: float, tag: str, models: list[str]) -> None:
    cfg = _cfg(window, tag)
    set_seed(cfg.split.seed)
    for name in models:
        if name not in GRIDS:
            LOG.warning("skip %s (no grid)", name)
            continue
        report = cfg.paths.model_dir(name) / "report.json"
        if report.exists():
            LOG.info("skip %s (report exists)", name)
            continue
        rows = read_manifest(manifest_for_model(name, config_for_window(window)))
        splits = build_or_load_splits(rows, cfg)
        tune_model(name, splits, cfg, cfg.paths.model_dir(name))
        subprocess.run(
            [
                sys.executable, "-u", "-m", "pipeline.evaluate",
                "--model", name, "--window-sec", str(window),
                "--output-tag", tag, "--target-sensitivity", "0.90",
            ],
            cwd=str(ROOT),
            check=True,
        )


def phase_torch(
    window: float,
    tag: str,
    models: list[str],
    *,
    device: str,
    epochs: int,
    batch_size: int,
    lr: float,
    image_size: int,
) -> None:
    for name in models:
        report = _cfg(window, tag).paths.model_dir(name) / "report.json"
        if report.exists():
            LOG.info("skip %s (report exists)", name)
            continue
        train_cmd = [
            sys.executable, "-u", "-m", "pipeline.train",
            "--model", name, "--window-sec", str(window),
            "--output-tag", tag,
            "--epochs", str(epochs),
            "--batch-size", str(batch_size),
            "--lr", str(lr),
            "--device", device,
            "--image-size", str(image_size),
        ]
        LOG.info(">>> %s", " ".join(train_cmd))
        subprocess.run(train_cmd, cwd=str(ROOT), check=True)
        eval_cmd = [
            sys.executable, "-u", "-m", "pipeline.evaluate",
            "--model", name, "--window-sec", str(window),
            "--output-tag", tag, "--device", device,
            "--image-size", str(image_size),
            "--target-sensitivity", "0.90",
        ]
        subprocess.run(eval_cmd, cwd=str(ROOT), check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["sklearn", "torch", "all"], default="sklearn")
    parser.add_argument("--window-sec", type=float, default=10.0)
    parser.add_argument("--tag", default="ft")
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--image-size", type=int, default=128)
    args = parser.parse_args()

    sklearn_models = [m for m in (args.models or SKLEARN_MODELS) if m in SKLEARN_MODELS]
    torch_models = [m for m in (args.models or TORCH_MODELS) if m in TORCH_MODELS]

    if args.phase in ("sklearn", "all"):
        phase_sklearn(args.window_sec, args.tag, sklearn_models)
    if args.phase in ("torch", "all"):
        phase_torch(
            args.window_sec,
            args.tag,
            torch_models,
            device=args.device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            image_size=args.image_size,
        )
    print("FINETUNE PHASE DONE", flush=True)


if __name__ == "__main__":
    main()
