"""Figure: v3 10-s model AUC as the window ends earlier before event onset (horizon sweep).

Reads tables/results/v3_horizon_sweep.csv (analysis.v3_horizon --phase sweep): every
horizon is evaluated on the same events, so the curves show the window shift alone.
Top row: change in plain ROC-AUC on all windows; bottom row: change in within-stage AUC
on the strictest test. Error bars are paired subject-bootstrap 95% CIs of the change.

    python -m analysis.fig_horizon
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis import plotstyle as ps
from analysis.common import ANALYSIS_OUT
from analysis.v3_horizon import ALL, STRICT

RES = ANALYSIS_OUT / "tables" / "results"
FIG = ANALYSIS_OUT / "figures" / "results" / "fig_horizon_sweep"
MODELS = ["efficientnet", "mobilenet", "vgg16", "resnet50", "dcnn_scalogram", "rf_mu"]
DATASETS = ["shhs1", "shhs2", "combined"]


def main() -> None:
    sw = pd.read_csv(RES / "v3_horizon_sweep.csv")
    draw(sw, [(ALL, "All windows\nchange in ROC-AUC"), (STRICT, "Strictest test\nchange in within-stage AUC")],
         FIG, (7.2, 4.6))
    # one-row version for slides: the strictest test only
    draw(sw, [(STRICT, "Strictest test\nchange in within-stage AUC")], FIG.with_name(FIG.name + "_strict"), (7.2, 2.9))


def draw(sw: pd.DataFrame, rows, path, figsize) -> None:
    fig, axes = ps.plt.subplots(len(rows), 3, figsize=figsize, sharex=True, sharey="row", squeeze=False)
    offsets = np.linspace(-0.25, 0.25, len(MODELS))
    for i, (comp, ylabel) in enumerate(rows):
        for j, ds in enumerate(DATASETS):
            ax = axes[i, j]
            ax.axhline(0, color=ps.MUTED, lw=0.8, zorder=1)
            for k, m in enumerate(MODELS):
                d = sw[(sw.dataset == ds) & (sw.model == m) & (sw.comparison == comp)].sort_values("horizon_sec")
                x = d.horizon_sec.values + offsets[k]
                y = np.where(d.horizon_sec.values == 0, 0.0, d.change.values)
                lo = np.where(d.horizon_sec.values == 0, 0.0, d.change_lo.values)
                hi = np.where(d.horizon_sec.values == 0, 0.0, d.change_hi.values)
                ax.errorbar(x, y, yerr=[y - lo, hi - y], color=ps.MODEL_COLORS[m], lw=1.2, elinewidth=0.7,
                            marker="o", ms=3.5, capsize=0, label=ps.MODEL_LABEL[m], zorder=3)
            n = sw[(sw.dataset == ds) & (sw.comparison == comp) & (sw.horizon_sec == 0)].iloc[0]
            ax.set_title(ps.COHORT_LABEL[ds], loc="left")
            ax.text(0.02, 0.04, f"{int(n.n_pos)} events, {int(n.subjects)} people", transform=ax.transAxes,
                    color=ps.INK2, fontsize=6.5)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == len(rows) - 1:
                ax.set_xlabel("Gap between window end and onset (s)")
            ax.set_xticks(sorted(sw.horizon_sec.unique()))
    for ax, letter in zip(axes.ravel(), "abcdef"):
        ps.panel_label(ax, letter)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.04), frameon=False)
    fig.tight_layout(rect=(0, 0.06 if len(rows) == 1 else 0.04, 1, 1))
    ps.save(fig, path)
    print(path.with_suffix(".png"))


if __name__ == "__main__":
    main()
