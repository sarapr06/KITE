"""Aggregate per-model report.json files into a research-style ranking table.

Writes two CSVs by default:
  - comparison.csv           (machine-friendly keys)
  - comparison_readable.csv  (presentation table for sharing)

Usage::

    python -m pipeline.compare
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

from pipeline.config import CONFIG, EMG_ONLY_MODELS, MODEL_SPECS, config_for_run, dataset_label
from pipeline.utils import get_logger

LOG = get_logger("pipeline.compare")

ALL_MODELS = sorted(MODEL_SPECS.keys(), key=lambda n: int(MODEL_SPECS[n]["rank"]))

# Presentation names aligned with the KITE literature ranking table.
DISPLAY_NAMES = {
    "efficientnet": "EfficientNet",
    "mobilenet": "MobileNet",
    "mlp": "MLP (multi-signal)",
    "vgg16": "VGG-16",
    "resnet50": "ResNet-50",
    "rf_mu": "Random Forest (MU-proxy)",
    "svm_mu": "SVM (coarse Gaussian)",
    "cnn_lstm": "CNN-LSTM",
    "dcnn_scalogram": "DCNN (scalogram)",
    "rf_eeg_emg": "Random Forest (EEG+EMG)",
}

REPRESENTATION = {
    "efficientnet": "Chin-EMG STFT spectrogram",
    "mobilenet": "Chin-EMG STFT spectrogram",
    "mlp": "Wavelet features (EMG+ECG+EEG)",
    "vgg16": "Chin-EMG STFT spectrogram",
    "resnet50": "Chin-EMG STFT spectrogram",
    "rf_mu": "Chin-EMG SEMG / MU-proxy features",
    "svm_mu": "Chin-EMG SEMG / MU-proxy features",
    "cnn_lstm": "ECG+EMG raw sequences (60 s)",
    "dcnn_scalogram": "Chin-EMG CWT scalogram",
    "rf_eeg_emg": "Handcrafted EEG+EMG features",
}

PAPER_SHORT = {
    "efficientnet": "Moradhasel et al., Biomed Signal Process Control 2022",
    "mobilenet": "Moradhasel et al., Biomed Signal Process Control 2022",
    "mlp": "Karimi Moridani et al., KBEI 2019",
    "vgg16": "Moradhasel et al., Biomed Signal Process Control 2022",
    "resnet50": "Moradhasel et al., J Sleep Sci 2021",
    "rf_mu": "Rehman et al., Eng Appl Artif Intell 2024",
    "svm_mu": "Rehman et al., Eng Appl Artif Intell 2024",
    "cnn_lstm": "ICITEE CNN-LSTM (ECG+EMG), 2025",
    "dcnn_scalogram": "Rehman et al., EMBC 2024",
    "rf_eeg_emg": "bioRxiv 2024.10.24.24316077",
}

# Compact export used by the pipeline itself.
COLUMNS = [
    "Rank",
    "Architecture",
    "Sensitivity",
    "Specificity",
    "Accuracy",
    "PR_AUC",
    "F2",
    "Signal Used",
    "Dataset",
    "N_test_windows",
    "Ref",
    "Notes",
]

# Presentation table for sharing with collaborators.
READABLE_COLUMNS = [
    "Performance Rank",
    "Literature Rank",
    "Architecture",
    "Sensitivity",
    "Specificity",
    "Accuracy",
    "PR-AUC",
    "ROC-AUC",
    "F2",
    "Decision Threshold",
    "Signal Used",
    "Input Representation",
    "Test Windows (N)",
    "Positive Windows (N)",
    "Dataset / Task",
    "Source Paper",
    "DOI / Citation",
    "Notes for Interpretation",
]


def _fmt_pct(x, digits: int = 1) -> str:
    try:
        return f"{100.0 * float(x):.{digits}f}%"
    except (TypeError, ValueError):
        return "—"


def _fmt_float(x, digits: int = 3) -> str:
    try:
        return f"{float(x):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def _load_report(output_dir: Path, name: str) -> Optional[dict]:
    path = output_dir / name / "report.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def collect_rows(output_dir: Path, models=None, cfg=None) -> List[Dict[str, str]]:
    names = list(models) if models is not None else ALL_MODELS
    ds_name = dataset_label(getattr(cfg, "dataset", "shhs2")) if cfg is not None else "SHHS2 (pre-apnea)"
    w = int(round(cfg.window.window_sec)) if cfg is not None else 60
    task = f"{ds_name} | {w} s pre-apnea"
    rows: List[Dict[str, str]] = []
    for name in names:
        spec = MODEL_SPECS[name]
        rep = _load_report(output_dir, name)
        if rep is None:
            rows.append(
                {
                    "Rank": spec["rank"],
                    "Architecture": name,
                    "Sensitivity": "—",
                    "Specificity": "—",
                    "Accuracy": "—",
                    "PR_AUC": "—",
                    "F2": "—",
                    "Signal Used": spec["signal"],
                    "Dataset": task,
                    "N_test_windows": "—",
                    "Ref": spec["ref"],
                    "Notes": "not evaluated yet; " + spec["notes"],
                }
            )
            continue
        rows.append(
            {
                "Rank": spec["rank"],
                "Architecture": name,
                "Sensitivity": _fmt_pct(rep.get("sensitivity")),
                "Specificity": _fmt_pct(rep.get("specificity")),
                "Accuracy": _fmt_pct(rep.get("accuracy")),
                "PR_AUC": _fmt_float(rep.get("pr_auc")),
                "F2": _fmt_float(rep.get("f2")),
                "Signal Used": spec["signal"],
                "Dataset": task,
                "N_test_windows": str(rep.get("n_test_windows", "—")),
                "Ref": spec["ref"],
                "Notes": spec["notes"],
            }
        )
    rows.sort(key=lambda r: int(r["Rank"]))
    return rows


def collect_readable_rows(output_dir: Path, models=None, cfg=None) -> List[Dict[str, str]]:
    """Build a presentation table ranked by test PR-AUC (primary metric)."""
    names = list(models) if models is not None else ALL_MODELS
    ds_name = dataset_label(getattr(cfg, "dataset", "shhs2")) if cfg is not None else "SHHS2"
    w = int(round(cfg.window.window_sec)) if cfg is not None else 60
    task = (
        f"{ds_name} | {w} s windows immediately before apnea/hypopnea onset "
        f"vs normal sleep (threshold tuned for ≥90% sensitivity)"
    )
    rows: List[Dict[str, str]] = []
    scored = []
    for name in names:
        spec = MODEL_SPECS[name]
        rep = _load_report(output_dir, name)
        scored.append((name, spec, rep))

    def sort_key(item):
        name, spec, rep = item
        if rep is None:
            return (1, int(spec["rank"]), 0.0)
        return (0, -float(rep.get("pr_auc", 0.0)), int(spec["rank"]))

    scored.sort(key=sort_key)

    perf_rank = 0
    for name, spec, rep in scored:
        if rep is None:
            rows.append(
                {
                    "Performance Rank": "—",
                    "Literature Rank": spec["rank"],
                    "Architecture": DISPLAY_NAMES.get(name, name),
                    "Sensitivity": "—",
                    "Specificity": "—",
                    "Accuracy": "—",
                    "PR-AUC": "—",
                    "ROC-AUC": "—",
                    "F2": "—",
                    "Decision Threshold": "—",
                    "Signal Used": spec["signal"],
                    "Input Representation": REPRESENTATION.get(name, "—"),
                    "Test Windows (N)": "—",
                    "Positive Windows (N)": "—",
                    "Dataset / Task": task,
                    "Source Paper": PAPER_SHORT.get(name, ""),
                    "DOI / Citation": spec["ref"],
                    "Notes for Interpretation": "Not evaluated yet. " + spec["notes"],
                }
            )
            continue

        perf_rank += 1
        rows.append(
            {
                "Performance Rank": str(perf_rank),
                "Literature Rank": spec["rank"],
                "Architecture": DISPLAY_NAMES.get(name, name),
                "Sensitivity": _fmt_pct(rep.get("sensitivity")),
                "Specificity": _fmt_pct(rep.get("specificity")),
                "Accuracy": _fmt_pct(rep.get("accuracy")),
                "PR-AUC": _fmt_float(rep.get("pr_auc")),
                "ROC-AUC": _fmt_float(rep.get("roc_auc")),
                "F2": _fmt_float(rep.get("f2")),
                "Decision Threshold": _fmt_float(rep.get("threshold"), digits=3),
                "Signal Used": spec["signal"],
                "Input Representation": REPRESENTATION.get(name, "—"),
                "Test Windows (N)": str(rep.get("n_test_windows", "—")),
                "Positive Windows (N)": str(rep.get("n_test_positives", "—")),
                "Dataset / Task": task,
                "Source Paper": PAPER_SHORT.get(name, ""),
                "DOI / Citation": spec["ref"],
                "Notes for Interpretation": spec["notes"],
            }
        )
    return rows


def _write_csv(path: Path, columns: List[str], rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare trained models.")
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output CSV path (default: pipeline_outputs/comparison.csv)",
    )
    parser.add_argument(
        "--readable-out",
        type=str,
        default=None,
        help="Presentation CSV path (default: pipeline_outputs/comparison_readable.csv)",
    )
    parser.add_argument(
        "--window-sec",
        type=float,
        default=None,
        help="Pre-apnea window length whose outputs to summarize (default: 60 / legacy).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="shhs2",
        choices=["shhs1", "shhs2", "combined"],
    )
    parser.add_argument(
        "--emg-only",
        action="store_true",
        help="Restrict to chin-EMG models (drop multimodal).",
    )
    args = parser.parse_args()

    cfg = config_for_run(args.window_sec, args.dataset)
    cfg.paths.ensure_dirs()
    models = list(EMG_ONLY_MODELS) if args.emg_only else ALL_MODELS
    out_path = Path(args.out) if args.out else cfg.paths.comparison_path
    readable_path = (
        Path(args.readable_out)
        if args.readable_out
        else cfg.paths.output_dir / "comparison_readable.csv"
    )

    rows = collect_rows(cfg.paths.output_dir, models=models, cfg=cfg)
    readable_rows = collect_readable_rows(cfg.paths.output_dir, models=models, cfg=cfg)

    _write_csv(out_path, COLUMNS, rows)
    _write_csv(readable_path, READABLE_COLUMNS, readable_rows)

    LOG.info("window_sec=%.1f | Wrote %d rows -> %s", cfg.window.window_sec, len(rows), out_path)
    LOG.info("Wrote readable table -> %s", readable_path)

    # Compact preview ranked by performance.
    print("Performance Rank | Architecture | Sens | Spec | Acc | PR-AUC | F2")
    print("-" * 72)
    for r in readable_rows:
        if r["PR-AUC"] == "—":
            continue
        print(
            f"{r['Performance Rank']:>2} | {r['Architecture']:<28} | "
            f"{r['Sensitivity']:>6} | {r['Specificity']:>6} | {r['Accuracy']:>6} | "
            f"{r['PR-AUC']:>6} | {r['F2']:>5}"
        )


if __name__ == "__main__":
    main()
