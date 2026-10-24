#!/usr/bin/env python3
"""Run full KITE pipeline: preprocess all families → train/eval all models → compare.

Usage (from project root)::

    python -u scripts/run_all_models.py --device mps
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.config import MODEL_SPECS, WINDOW_SWEEP_SEC  # noqa: E402
from pipeline.models import ALL_MODELS  # noqa: E402

FAMILIES = [
    "stft",
    "scalogram",
    "features_mu",
    "features_wavelet",
    "features_eeg_emg",
    "sequences",
]


def run(cmd: list[str]) -> None:
    print("\n>>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--skip-preprocess", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--models", nargs="*", default=None, help="Subset of model names")
    parser.add_argument("--limit", type=int, default=None, help="Patient limit for preprocess")
    parser.add_argument(
        "--window-sec",
        type=float,
        default=60.0,
        help="Pre-apnea window length (default 60). Prefer scripts/run_window_sweep.py for 5/10/60.",
    )
    args = parser.parse_args()

    models = args.models or ALL_MODELS
    w = float(args.window_sec)

    if not args.skip_preprocess:
        for fam in FAMILIES:
            cmd = [
                sys.executable, "-u", "-m", "pipeline.preprocess",
                "--family", fam, "--resume", "--workers", "1",
                "--window-sec", str(w),
            ]
            if args.limit:
                cmd += ["--limit", str(args.limit)]
            run(cmd)

    if not args.skip_train:
        from pipeline.config import config_for_window

        cfg = config_for_window(w)
        for name in models:
            report = cfg.paths.output_dir / name / "report.json"
            if report.exists():
                print(f"\n=== skip {name} (report.json exists) ===", flush=True)
                continue

            trainer = MODEL_SPECS[name]["trainer"]
            print(f"\n=== train {name} ({trainer}) @ {w:g}s ===", flush=True)
            train_cmd = [
                sys.executable, "-u", "-m", "pipeline.train",
                "--model", name, "--window-sec", str(w),
            ]
            if trainer == "torch":
                train_cmd += [
                    "--epochs", str(args.epochs),
                    "--batch-size", str(args.batch_size),
                    "--lr", str(args.lr),
                    "--device", args.device,
                ]
            run(train_cmd)

            print(f"\n=== evaluate {name} ===", flush=True)
            eval_cmd = [
                sys.executable, "-u", "-m", "pipeline.evaluate",
                "--model", name, "--window-sec", str(w),
                "--target-sensitivity", "0.90",
            ]
            if trainer == "torch":
                eval_cmd += ["--device", args.device]
            run(eval_cmd)

    print("\n=== compare ===", flush=True)
    run([sys.executable, "-u", "-m", "pipeline.compare", "--window-sec", str(w)])
    print("\nALL DONE", flush=True)


if __name__ == "__main__":
    main()
