"""Aggregate per-model report.json files into a research-style ranking table.

Usage::

    python -m pipeline.compare
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

from pipeline.config import CONFIG, MODEL_SPECS
from pipeline.utils import get_logger

LOG = get_logger("pipeline.compare")

ALL_MODELS = sorted(MODEL_SPECS.keys(), key=lambda n: int(MODEL_SPECS[n]["rank"]))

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


def _fmt_pct(x) -> str:
    try:
        return f"{100.0 * float(x):.1f}%"
    except (TypeError, ValueError):
        return "—"


def collect_rows(output_dir: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for name in ALL_MODELS:
        spec = MODEL_SPECS[name]
        report_path = output_dir / name / "report.json"
        if not report_path.exists():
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
                    "Dataset": "SHHS2 (pre-apnea)",
                    "N_test_windows": "—",
                    "Ref": spec["ref"],
                    "Notes": "not evaluated yet; " + spec["notes"],
                }
            )
            continue
        with open(report_path) as f:
            rep = json.load(f)
        rows.append(
            {
                "Rank": spec["rank"],
                "Architecture": name,
                "Sensitivity": _fmt_pct(rep.get("sensitivity")),
                "Specificity": _fmt_pct(rep.get("specificity")),
                "Accuracy": _fmt_pct(rep.get("accuracy")),
                "PR_AUC": f"{float(rep.get('pr_auc', 0)):.3f}",
                "F2": f"{float(rep.get('f2', 0)):.3f}",
                "Signal Used": spec["signal"],
                "Dataset": "SHHS2 (pre-apnea)",
                "N_test_windows": str(rep.get("n_test_windows", "—")),
                "Ref": spec["ref"],
                "Notes": spec["notes"],
            }
        )
    rows.sort(key=lambda r: int(r["Rank"]))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare trained models.")
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output CSV path (default: pipeline_outputs/comparison.csv)",
    )
    args = parser.parse_args()

    cfg = CONFIG
    cfg.paths.ensure_dirs()
    out_path = Path(args.out) if args.out else cfg.paths.comparison_path
    rows = collect_rows(cfg.paths.output_dir)

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    LOG.info("Wrote %d rows -> %s", len(rows), out_path)
    # Also print a compact markdown-ish table to stdout.
    header = " | ".join(COLUMNS[:7])
    print(header)
    print("-" * len(header))
    for r in rows:
        print(" | ".join(str(r[c]) for c in COLUMNS[:7]))


if __name__ == "__main__":
    main()
