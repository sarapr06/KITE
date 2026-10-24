"""Cross-window comparison: which pre-apnea horizon (5 / 10 / 60 s) works best.

Aggregates report.json files across window lengths into one table plus a
per-model pivot by window.

Ranking uses baseline-adjusted PR-AUC, not raw PR-AUC. Shorter windows admit far
more positives (a 60 s pre-event window usually collides with the preceding
event and is dropped; a 5 s one rarely does), so positive rates differ by window
-- roughly 57% at 60 s versus 85% at 5 s. Since a chance classifier scores
PR-AUC equal to the positive rate, raw PR-AUC would rank the shortest window
first no matter how well the models actually discriminate.

Usage::

    python -m pipeline.compare_windows
    python -m pipeline.compare_windows --windows 5 10 60
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

from pipeline.compare import DISPLAY_NAMES, PAPER_SHORT, REPRESENTATION
from pipeline.config import (
    CONFIG,
    EMG_ONLY_MODELS,
    MODEL_SPECS,
    WINDOW_SWEEP_SEC,
    config_for_run,
    window_tag,
)
from pipeline.models import ALL_MODELS
from pipeline.utils import get_logger

LOG = get_logger("pipeline.compare_windows")

LONG_COLUMNS = [
    "Performance Rank",
    "Window (s)",
    "Architecture",
    "Literature Rank",
    "Adjusted PR-AUC",
    "PR-AUC (raw)",
    "Chance Baseline",
    "Sensitivity",
    "Specificity",
    "Accuracy",
    "ROC-AUC",
    "F2",
    "Decision Threshold",
    "Signal Used",
    "Input Representation",
    "Test Windows (N)",
    "Source Paper",
    "Notes",
]

PIVOT_COLUMNS = [
    "Architecture",
    "Literature Rank",
    "Adj PR-AUC @ 5s",
    "Adj PR-AUC @ 10s",
    "Adj PR-AUC @ 60s",
    "Best Window (s)",
    "Best Adjusted PR-AUC",
    "Raw PR-AUC @ best",
    "Chance Baseline @ best",
    "Sens @ best",
    "Spec @ best",
    "Signal Used",
]


def _fmt_pct(x) -> str:
    try:
        return f"{100.0 * float(x):.1f}%"
    except (TypeError, ValueError):
        return "—"


def _fmt_float(x, digits: int = 3) -> str:
    try:
        return f"{float(x):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def chance_baseline(rep: dict) -> Optional[float]:
    """Positive rate of the test set, which is what a chance PR-AUC equals."""
    if rep.get("prevalence") is not None:
        return float(rep["prevalence"])
    # Reports written before prevalence was tracked still carry the counts.
    n, k = rep.get("n_test_windows"), rep.get("n_test_positives")
    if n and k is not None:
        return float(k) / float(n)
    return None


def adjusted_pr_auc(rep: dict) -> Optional[float]:
    """PR-AUC rescaled so chance maps to 0 and perfect maps to 1."""
    if rep.get("pr_auc_norm") is not None:
        return float(rep["pr_auc_norm"])
    pr_auc, prevalence = rep.get("pr_auc"), chance_baseline(rep)
    if pr_auc is None or prevalence is None or prevalence >= 1.0:
        return None
    return (float(pr_auc) - prevalence) / (1.0 - prevalence)


def _load_reports(windows: List[float], dataset: str = "shhs2", models=None) -> List[dict]:
    names = list(models) if models is not None else ALL_MODELS
    rows = []
    for w in windows:
        cfg = config_for_run(w, dataset)
        for name in names:
            path = cfg.paths.output_dir / name / "report.json"
            if not path.exists():
                continue
            with open(path) as f:
                rep = json.load(f)
            rep["_model"] = name
            rep["_window_sec"] = float(rep.get("window_sec", w))
            rep["_dataset"] = dataset
            rows.append(rep)
    return rows


def build_long_table(reports: List[dict]) -> List[Dict[str, str]]:
    ranked = sorted(reports, key=lambda r: -(adjusted_pr_auc(r) or -1.0))
    out = []
    for i, rep in enumerate(ranked, 1):
        name = rep["_model"]
        spec = MODEL_SPECS[name]
        w = rep["_window_sec"]
        out.append(
            {
                "Performance Rank": str(i),
                "Window (s)": str(int(w)),
                "Architecture": DISPLAY_NAMES.get(name, name),
                "Literature Rank": spec["rank"],
                "Adjusted PR-AUC": _fmt_float(adjusted_pr_auc(rep)),
                "PR-AUC (raw)": _fmt_float(rep.get("pr_auc")),
                "Chance Baseline": _fmt_float(chance_baseline(rep)),
                "Sensitivity": _fmt_pct(rep.get("sensitivity")),
                "Specificity": _fmt_pct(rep.get("specificity")),
                "Accuracy": _fmt_pct(rep.get("accuracy")),
                "ROC-AUC": _fmt_float(rep.get("roc_auc")),
                "F2": _fmt_float(rep.get("f2")),
                "Decision Threshold": _fmt_float(rep.get("threshold")),
                "Signal Used": spec["signal"],
                "Input Representation": REPRESENTATION.get(name, "—"),
                "Test Windows (N)": str(rep.get("n_test_windows", "—")),
                "Source Paper": PAPER_SHORT.get(name, ""),
                "Notes": (
                    f"Pre-apnea horizon = {int(w)} s; threshold tuned for ≥90% sensitivity. "
                    f"Ranked by PR-AUC adjusted for a {_fmt_float(chance_baseline(rep))} "
                    f"chance baseline. " + spec["notes"]
                ),
            }
        )
    return out


def build_pivot(reports: List[dict], windows: List[float], models=None) -> List[Dict[str, str]]:
    names = list(models) if models is not None else ALL_MODELS
    by_model: Dict[str, Dict[float, dict]] = {n: {} for n in names}
    for rep in reports:
        by_model[rep["_model"]][rep["_window_sec"]] = rep

    rows = []
    for name in names:
        spec = MODEL_SPECS[name]
        bucket = by_model[name]
        best_w, best_adj, best_rep = None, -1.0, None
        adj_cols = {}
        for w in windows:
            rep = bucket.get(float(w))
            key_name = f"Adj PR-AUC @ {int(w)}s"
            adj = adjusted_pr_auc(rep) if rep is not None else None
            if adj is None:
                adj_cols[key_name] = "—"
                continue
            adj_cols[key_name] = _fmt_float(adj)
            if adj > best_adj:
                best_adj, best_w, best_rep = adj, w, rep

        row = {
            "Architecture": DISPLAY_NAMES.get(name, name),
            "Literature Rank": spec["rank"],
            **{f"Adj PR-AUC @ {int(w)}s": adj_cols.get(f"Adj PR-AUC @ {int(w)}s", "—") for w in windows},
            "Best Window (s)": str(int(best_w)) if best_w is not None else "—",
            "Best Adjusted PR-AUC": _fmt_float(best_adj) if best_rep is not None else "—",
            "Raw PR-AUC @ best": _fmt_float(best_rep.get("pr_auc")) if best_rep else "—",
            "Chance Baseline @ best": _fmt_float(chance_baseline(best_rep)) if best_rep else "—",
            "Sens @ best": _fmt_pct(best_rep.get("sensitivity")) if best_rep else "—",
            "Spec @ best": _fmt_pct(best_rep.get("specificity")) if best_rep else "—",
            "Signal Used": spec["signal"],
        }
        rows.append(row)

    def key(r):
        try:
            return -float(r["Best Adjusted PR-AUC"])
        except ValueError:
            return 0.0

    rows.sort(key=key)
    return rows


def _write(path: Path, columns: List[str], rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare models across window lengths.")
    parser.add_argument(
        "--windows",
        type=float,
        nargs="*",
        default=list(WINDOW_SWEEP_SEC),
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Directory for cross-window CSVs (default: pipeline_outputs).",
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
        help="Restrict to chin-EMG models.",
    )
    args = parser.parse_args()

    windows = [float(w) for w in args.windows]
    models = list(EMG_ONLY_MODELS) if args.emg_only else ALL_MODELS
    if args.out_dir:
        out_dir = Path(args.out_dir)
    elif args.dataset == "shhs2":
        out_dir = CONFIG.paths.output_dir
    else:
        out_dir = config_for_run(windows[0], args.dataset).paths.output_dir.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    reports = _load_reports(windows, dataset=args.dataset, models=models)
    if not reports:
        raise SystemExit("No report.json files found for the requested windows.")

    pivot_cols = (
        ["Architecture", "Literature Rank"]
        + [f"Adj PR-AUC @ {int(w)}s" for w in windows]
        + [
            "Best Window (s)",
            "Best Adjusted PR-AUC",
            "Raw PR-AUC @ best",
            "Chance Baseline @ best",
            "Sens @ best",
            "Spec @ best",
            "Signal Used",
        ]
    )
    long_rows = build_long_table(reports)
    pivot_rows = build_pivot(reports, windows, models=models)

    long_path = out_dir / "comparison_by_window.csv"
    pivot_path = out_dir / "comparison_window_pivot.csv"
    _write(long_path, LONG_COLUMNS, long_rows)
    _write(pivot_path, pivot_cols, pivot_rows)

    LOG.info("Wrote %d rows -> %s", len(long_rows), long_path)
    LOG.info("Wrote pivot -> %s", pivot_path)

    print("Best overall (by baseline-adjusted PR-AUC):")
    print("-" * 88)
    for r in long_rows[:10]:
        print(
            f"{r['Performance Rank']:>2}. {r['Window (s)']:>2}s | "
            f"{r['Architecture']:<28} | adj {r['Adjusted PR-AUC']} "
            f"(raw {r['PR-AUC (raw)']} vs chance {r['Chance Baseline']}) | "
            f"sens {r['Sensitivity']}"
        )
    print("\nPer-model best window (baseline-adjusted):")
    print("-" * 88)
    for r in pivot_rows:
        win_bits = " ".join(
            f"{int(w)}s={r.get(f'Adj PR-AUC @ {int(w)}s', '—')}" for w in windows
        )
        print(
            f"{r['Architecture']:<28} | best={r['Best Window (s)']:>2}s "
            f"(adj {r['Best Adjusted PR-AUC']}) | {win_bits}"
        )

    _print_window_summary(reports, windows)


def _print_window_summary(reports: List[dict], windows: List[float]) -> None:
    """Average each window across models -- the actual 'which window wins' answer."""
    print("\nWindow ranking (mean across models):")
    print("-" * 88)
    summary = []
    for w in windows:
        vals = [
            adjusted_pr_auc(r)
            for r in reports
            if r["_window_sec"] == float(w) and adjusted_pr_auc(r) is not None
        ]
        if not vals:
            continue
        summary.append((sum(vals) / len(vals), w, len(vals)))
    for mean_adj, w, n in sorted(summary, reverse=True):
        print(f"{int(w):>2}s | mean adjusted PR-AUC {mean_adj:.3f} across {n} models")


if __name__ == "__main__":
    main()
