#!/usr/bin/env python3
"""Retrain and evaluate the chin-EMG models on the corrected (v3) windows.

Same architectures, hyper-parameters and patient splits as the v2 sweep
(scripts/run_emg_shhs_sweep.py: 5 epochs, batch 64, lr 5e-5), so differences
from the v2 results reflect the sampling design, not tuning. Evaluation picks
the operating threshold on validation patients (pipeline.evaluate default).

Order: most informative first, so partial runs are still useful.

Usage::

    python -u scripts/run_v3_sweep.py --device mps
    python -u scripts/run_v3_sweep.py --windows 10 --datasets shhs2 --models efficientnet rf_mu
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.config import MODEL_SPECS, config_for_run  # noqa: E402

# Tier 1 (best v2 CNN + the feature baseline) runs on every dataset before tier 2 starts, so
# an interrupted sweep still has comparable models on all three datasets. VGG-16 is the slowest.
TIERS = (["efficientnet", "rf_mu"], ["mobilenet", "resnet50", "dcnn_scalogram", "vgg16"])
PRIORITY_MODELS = [m for t in TIERS for m in t]


def run(cmd):
    print("\n>>>", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=str(ROOT)).returncode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    ap.add_argument("--windows", type=float, nargs="*", default=[10.0, 20.0, 60.0, 5.0, 15.0])
    ap.add_argument("--datasets", nargs="*", default=["shhs2", "shhs1", "combined"])
    ap.add_argument("--models", nargs="*", default=PRIORITY_MODELS)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--skip-manifests", action="store_true")
    args = ap.parse_args()
    py = sys.executable
    if not args.skip_manifests:
        for c in ("shhs1", "shhs2"):
            run([py, "-u", "-m", "pipeline.preprocess_v3", "--dataset", c, "--manifest-only",
                 "--windows", *[str(w) for w in args.windows]])
    jobs = [(w, ds, m) for w in args.windows for tier in TIERS for ds in args.datasets
            for m in tier if m in args.models]
    for w, ds, m in jobs:
        fam = MODEL_SPECS[m]["family"]
        cfg = config_for_run(w, ds, design="v3")
        man = {"stft": cfg.paths.stft_manifest, "scalogram": cfg.paths.scalogram_manifest,
               "features_mu": cfg.paths.features_mu_manifest}[fam]
        if ds != "combined" and (not man.exists() or man.stat().st_size < 200):
            print(f"skip {m} {ds} {w:g}s: no v3 {fam} cache", flush=True)
            continue
        rep = cfg.paths.output_dir / m / "report.json"
        if rep.exists():
            continue
        tr = [py, "-u", "-m", "pipeline.train", "--model", m, "--window-sec", str(w), "--dataset", ds,
              "--design", "v3", "--fresh"]
        if MODEL_SPECS[m]["trainer"] == "torch":
            tr += ["--epochs", str(args.epochs), "--batch-size", str(args.batch_size), "--lr", str(args.lr),
                   "--device", args.device]
        if run(tr) != 0:
            continue
        ev = [py, "-u", "-m", "pipeline.evaluate", "--model", m, "--window-sec", str(w), "--dataset", ds,
              "--design", "v3", "--threshold-source", "val"]
        if MODEL_SPECS[m]["trainer"] == "torch":
            ev += ["--device", args.device]
        run(ev)


if __name__ == "__main__":
    main()
