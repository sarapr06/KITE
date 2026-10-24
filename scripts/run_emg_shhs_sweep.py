#!/usr/bin/env python3
"""Chin-EMG-only bake-off on SHHS1, SHHS2, and pooled SHHS.

Windows: 5 / 10 / 15 / 20 / 60 s.
Models: EfficientNet, MobileNet, VGG-16, ResNet-50, DCNN, RF-MU, SVM-MU.

SHHS2 5/10/60 s reports are reused. Combined trains on both visit caches with a
subject-level split (same person cannot be train in Visit 1 and test in Visit 2).

Usage::

    python -u scripts/run_emg_shhs_sweep.py --device mps
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.compare import DISPLAY_NAMES  # noqa: E402
from pipeline.compare_windows import adjusted_pr_auc, chance_baseline  # noqa: E402
from pipeline.config import (  # noqa: E402
    EMG_FAMILIES,
    EMG_ONLY_MODELS,
    MODEL_SPECS,
    WINDOW_SWEEP_SEC,
    config_for_run,
    dataset_label,
)

SUMMARY_DIR = ROOT / "pipeline_outputs" / "emg_chin"


def run(cmd: list[str]) -> None:
    print("\n>>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def summarize() -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset",
        "window_sec",
        "architecture",
        "sensitivity",
        "specificity",
        "accuracy",
        "pr_auc",
        "pr_auc_norm",
        "roc_auc",
        "f2",
        "threshold",
        "n_test_windows",
        "n_test_positives",
        "prevalence",
    ]
    rows = []
    for ds in ("shhs1", "shhs2", "combined"):
        for w in WINDOW_SWEEP_SEC:
            cfg = config_for_run(w, ds)
            for name in EMG_ONLY_MODELS:
                path = cfg.paths.output_dir / name / "report.json"
                if not path.exists():
                    continue
                rep = json.loads(path.read_text())
                rows.append(
                    {
                        "dataset": ds,
                        "window_sec": int(w),
                        "architecture": DISPLAY_NAMES.get(name, name),
                        "sensitivity": rep.get("sensitivity"),
                        "specificity": rep.get("specificity"),
                        "accuracy": rep.get("accuracy"),
                        "pr_auc": rep.get("pr_auc"),
                        "pr_auc_norm": adjusted_pr_auc(rep),
                        "roc_auc": rep.get("roc_auc"),
                        "f2": rep.get("f2"),
                        "threshold": rep.get("threshold"),
                        "n_test_windows": rep.get("n_test_windows"),
                        "n_test_positives": rep.get("n_test_positives"),
                        "prevalence": chance_baseline(rep),
                    }
                )
    out = SUMMARY_DIR / "all_results.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows -> {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument(
        "--windows",
        type=float,
        nargs="*",
        default=list(WINDOW_SWEEP_SEC),
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=["shhs2", "shhs1", "combined"],
        choices=["shhs1", "shhs2", "combined"],
    )
    args = parser.parse_args()
    windows = [float(w) for w in args.windows]
    py = sys.executable

    for w in windows:
        print(f"\n{'=' * 72}\n=== WINDOW {w:g}s ===\n{'=' * 72}", flush=True)

        for ds in args.datasets:
            if ds == "combined":
                continue
            print(f"\n--- preprocess {ds} @ {w:g}s ---", flush=True)
            for fam in EMG_FAMILIES:
                run(
                    [
                        py, "-u", "-m", "pipeline.preprocess",
                        "--family", fam, "--resume", "--workers", "1",
                        "--window-sec", str(w), "--dataset", ds,
                    ]
                )

        for ds in args.datasets:
            cfg = config_for_run(w, ds)
            for name in EMG_ONLY_MODELS:
                report = cfg.paths.output_dir / name / "report.json"
                if report.exists():
                    print(f"skip {ds}/{name} @ {w:g}s (report exists)", flush=True)
                    continue
                # RBF SVM is O(n²) and already burned ~2 days on SHHS1 5s with
                # no checkpoint. Skip it on the large visits so the sweep moves.
                if name == "svm_mu" and ds != "shhs2":
                    print(
                        f"skip {ds}/{name} @ {w:g}s "
                        "(RBF SVM does not scale to SHHS1-sized manifests)",
                        flush=True,
                    )
                    continue
                trainer = MODEL_SPECS[name]["trainer"]
                print(f"\n=== train {ds}/{name} @ {w:g}s ===", flush=True)
                train_cmd = [
                    py, "-u", "-m", "pipeline.train",
                    "--model", name, "--window-sec", str(w), "--dataset", ds,
                ]
                if trainer == "torch":
                    train_cmd += [
                        "--epochs", str(args.epochs),
                        "--batch-size", str(args.batch_size),
                        "--lr", str(args.lr),
                        "--device", args.device,
                    ]
                run(train_cmd)
                print(f"=== evaluate {ds}/{name} @ {w:g}s ===", flush=True)
                eval_cmd = [
                    py, "-u", "-m", "pipeline.evaluate",
                    "--model", name, "--window-sec", str(w), "--dataset", ds,
                    "--target-sensitivity", "0.90",
                ]
                if trainer == "torch":
                    eval_cmd += ["--device", args.device]
                run(eval_cmd)

            run(
                [
                    py, "-u", "-m", "pipeline.compare",
                    "--window-sec", str(w), "--dataset", ds, "--emg-only",
                ]
            )

        summarize()

    for ds in args.datasets:
        out_dir = SUMMARY_DIR / ds
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            run(
                [
                    py, "-u", "-m", "pipeline.compare_windows",
                    "--windows", *[str(w) for w in windows],
                    "--dataset", ds, "--emg-only",
                    "--out-dir", str(out_dir),
                ]
            )
        except subprocess.CalledProcessError:
            print(f"compare_windows skipped for {ds} (incomplete reports)", flush=True)

    summarize()
    print("\nEMG SHHS SWEEP DONE", flush=True)
    print(f"Per-dataset tables under {SUMMARY_DIR}", flush=True)
    print("Labels:", {d: dataset_label(d) for d in args.datasets}, flush=True)


if __name__ == "__main__":
    main()
