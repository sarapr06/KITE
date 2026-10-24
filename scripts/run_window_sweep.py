#!/usr/bin/env python3
"""Run the full KITE pipeline across pre-apnea window lengths (5 / 10 / 60 s).

Reuses the already-completed 60 s results. Builds caches + trains/evals for
5 s and 10 s, then writes a cross-window comparison table.

Because the 60 s cache is already complete, build only the short windows and
still compare against all three::

    python -u scripts/run_window_sweep.py --windows 5 10 --compare-windows 5 10 60
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.config import MODEL_SPECS, WINDOW_SWEEP_SEC, config_for_window, window_tag  # noqa: E402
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
    parser.add_argument(
        "--windows",
        type=float,
        nargs="*",
        default=list(WINDOW_SWEEP_SEC),
        help="Window lengths in seconds (default: 5 10 60).",
    )
    parser.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--skip-preprocess", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--compare-windows",
        type=float,
        nargs="*",
        default=list(WINDOW_SWEEP_SEC),
        help="Windows to include in the final cross-window table, which may be "
        "broader than the windows being (re)built in this run.",
    )
    args = parser.parse_args()

    models = args.models or ALL_MODELS
    windows = [float(w) for w in args.windows]

    for w in windows:
        cfg = config_for_window(w)
        tag = window_tag(w)
        print(f"\n{'=' * 72}\n=== WINDOW {w:g}s ({tag}) cache={cfg.paths.cache_dir} ===\n{'=' * 72}", flush=True)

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
            for name in models:
                report = cfg.paths.output_dir / name / "report.json"
                if report.exists():
                    print(f"\n=== skip {name} @ {w:g}s (report exists) ===", flush=True)
                    continue

                trainer = MODEL_SPECS[name]["trainer"]
                print(f"\n=== train {name} @ {w:g}s ({trainer}) ===", flush=True)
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

                print(f"\n=== evaluate {name} @ {w:g}s ===", flush=True)
                eval_cmd = [
                    sys.executable, "-u", "-m", "pipeline.evaluate",
                    "--model", name, "--window-sec", str(w),
                    "--target-sensitivity", "0.90",
                ]
                if trainer == "torch":
                    eval_cmd += ["--device", args.device]
                run(eval_cmd)

        print(f"\n=== compare @ {w:g}s ===", flush=True)
        run([sys.executable, "-u", "-m", "pipeline.compare", "--window-sec", str(w)])

    compare = [float(w) for w in args.compare_windows] or windows
    print("\n=== cross-window comparison ===", flush=True)
    run([
        sys.executable, "-u", "-m", "pipeline.compare_windows",
        "--windows", *[str(w) for w in compare],
    ])
    print("\nWINDOW SWEEP DONE", flush=True)


if __name__ == "__main__":
    main()
