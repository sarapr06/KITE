#!/usr/bin/env python3
"""Grant figure: chin-EMG-only test accuracy at 5 / 10 / 60 s."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("/Volumes/MAK Drive/kite/pipeline_outputs/fig_emg_accuracy_by_window")

# Chin EMG only — exclude MLP (EMG+ECG+EEG), RF EEG+EMG, CNN-LSTM (ECG+EMG)
models = [
    "SVM\n(MU-proxy)",
    "EfficientNet",
    "MobileNet",
    "VGG-16",
    "DCNN\n(scalogram)",
    "ResNet-50",
    "RF\n(MU-proxy)",
]
acc = {
    "5 s": [81.7, 81.4, 81.6, 81.3, 81.5, 81.2, 81.2],
    "10 s": [81.6, 81.7, 81.6, 81.6, 81.5, 81.5, 81.2],
    "60 s": [69.8, 69.5, 70.6, 70.9, 69.3, 70.4, 69.6],
}

order = np.argsort(acc["10 s"])[::-1]
models = [models[i] for i in order]
acc = {k: [v[i] for i in order] for k, v in acc.items()}

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "legend.fontsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.8,
    }
)

colors = {"5 s": "#0072B2", "10 s": "#E69F00", "60 s": "#009E73"}
x = np.arange(len(models))
width = 0.26
fig, ax = plt.subplots(figsize=(8.2, 4.4))
offsets = {"5 s": -width, "10 s": 0.0, "60 s": width}
bars = {}
for win in ("5 s", "10 s", "60 s"):
    bars[win] = ax.bar(
        x + offsets[win],
        acc[win],
        width,
        label=win,
        color=colors[win],
        edgecolor="white",
        linewidth=0.4,
        zorder=3,
    )

ax.set_ylabel("Accuracy (%)")
ax.set_title(
    "Chin-EMG-only pre-apnea detection  ·  SHHS2 held-out test\n"
    "Operating point fixed to ≥90% sensitivity"
)
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.set_ylim(60, 90)
ax.set_yticks(np.arange(60, 91, 5))
ax.yaxis.grid(True, linestyle="--", linewidth=0.5, color="#cccccc", zorder=0)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(title="Pre-onset window", frameon=False, loc="upper right", ncol=3)

for rect, val in zip(bars["10 s"], acc["10 s"]):
    ax.text(
        rect.get_x() + rect.get_width() / 2,
        val + 0.4,
        f"{val:.1f}",
        ha="center",
        va="bottom",
        fontsize=8,
        color="#333333",
    )

fig.tight_layout()
fig.savefig(OUT.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
print("wrote", OUT.with_suffix(".png"))
print("wrote", OUT.with_suffix(".pdf"))
