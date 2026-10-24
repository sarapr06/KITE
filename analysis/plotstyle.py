"""Publication figure style shared by every analysis figure.

Colours follow the validated reference palette (fixed categorical order, one
hue for sequential magnitude, blue<->red diverging with a grey midpoint).
Scatter plots use at most the first three categorical slots, which are the
only ones validated for all-pairs colour-vision-deficiency separation.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402

# Categorical slots in fixed order (never cycled).
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
NEUTRAL = "#f0efec"

SEQ_BLUE = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
            "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
SEQ = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
DIV = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#104281", "#3987e5", "#9ec5f4", NEUTRAL, "#f4b3ad", "#e34948", "#a32422"]
)
SEVERITY_COLORS = {"normal": "#86b6ef", "mild": "#3987e5", "moderate": "#1c5cab", "severe": "#0d366b"}

# Fixed identities used across every figure.
COHORT_COLORS = {"shhs1": CAT[0], "shhs2": CAT[1], "combined": CAT[2]}
COHORT_LABEL = {"shhs1": "SHHS1", "shhs2": "SHHS2", "combined": "SHHS1+2"}
PHASE_COLORS = {"before": CAT[0], "during": CAT[1], "after": CAT[2], "baseline": INK2, "wake": CAT[3]}
MODEL_ORDER = ["efficientnet", "mobilenet", "vgg16", "resnet50", "dcnn_scalogram", "rf_mu", "svm_mu"]
MODEL_LABEL = {"efficientnet": "EfficientNet-B0", "mobilenet": "MobileNetV2", "vgg16": "VGG-16",
               "resnet50": "ResNet-50", "dcnn_scalogram": "DCNN (scalogram)", "rf_mu": "RF (sEMG features)",
               "svm_mu": "SVM (sEMG features)"}
MODEL_COLORS = {m: CAT[i] for i, m in enumerate(MODEL_ORDER)}
STAGE_COLORS = {"W": CAT[3], "N1": CAT[2], "N2": CAT[0], "N3": CAT[6], "REM": CAT[1]}


def setup() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.titleweight": "bold",
        "axes.labelsize": 8,
        "axes.labelcolor": INK,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.frameon": True,
        "legend.framealpha": 0.85,
        "legend.facecolor": "white",
        "legend.edgecolor": "none",
        "lines.linewidth": 1.5,
        "lines.solid_capstyle": "round",
        "lines.markersize": 5,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,          # editable text in Illustrator / journals
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "text.color": INK,
    })


def panel_label(ax, letter: str, x: float = None, y: float = None) -> None:
    """Prefix the panel's (left-aligned) title with a bold letter; never collides with labels."""
    title = ax.get_title(loc="left") or ax.get_title()
    ax.set_title("")
    ax.set_title(rf"$\bf{{{letter}}}$   {title}", loc="left")


def save(fig, path: Path, formats: Iterable[str] = ("pdf", "png"), dpi: Optional[int] = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(path.with_suffix(f".{ext}"), dpi=dpi or 300)
    plt.close(fig)


def band(ax, x, mean, lo, hi, color, label=None, lw=1.5, alpha=0.12):
    ax.fill_between(x, lo, hi, color=color, alpha=alpha, lw=0)
    ax.plot(x, mean, color=color, lw=lw, label=label)


setup()
