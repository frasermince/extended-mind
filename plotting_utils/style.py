"""Shared visual styling, palettes, and figure helpers for paper plots.

Edit this file to adjust colors, font sizes, figure dimensions, or legend
placement consistently across both the linear Q-learning and DQN plotting
scripts.
"""

from __future__ import annotations

import os
from typing import Dict, Iterable, List, Tuple

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

# ---------------------------------------------------------------------------
# Chart families accepted by `--only` in both plotting CLIs
# ---------------------------------------------------------------------------
CHART_FAMILIES: Tuple[str, ...] = (
    "total_reward",
    "externalization",
    "pvals",
    "avg_reward",
    "sweeps",
    "tables",
)

# ---------------------------------------------------------------------------
# Typography
# ---------------------------------------------------------------------------
FONT_RC_PARAMS: Dict[str, object] = {
    "font.family": "sans-serif",
    "font.sans-serif": [
        "Helvetica",
        "Arial",
        "Nimbus Sans",
        "DejaVu Sans",
    ],
}


def apply_paper_style() -> None:
    """Configure matplotlib to use Helvetica-like sans-serif typography."""
    matplotlib.rcParams.update(FONT_RC_PARAMS)


# ---------------------------------------------------------------------------
# Color palettes (colorblind-friendly)
# ---------------------------------------------------------------------------
COLORS: List[str] = [
    "#4c72b0",  # blue
    "#dd8452",  # orange
    "#55a868",  # green
    "#c44e52",  # red
    "#8172b3",  # purple
    "#937860",  # brown
    "#da8bc3",  # pink
    "#8c8c8c",  # gray
    "#ccb974",  # olive
    "#64b5cd",  # cyan
]

PATH_TYPE_COLORS: Dict[str, str] = {
    "No Path": "#4c72b0",  # blue
    "Artifactless": "#4c72b0",  # blue (alias for No Path)
    "Optimal Path": "#dd8452",  # orange
    "Misleading Path": "#55a868",  # green
    "Random Path": "#c44e52",  # red
    "Landmarks": "#8172b3",  # purple
    "Suboptimal Path": "#937860",  # brown
    "Non Stationary": "#937860",  # brown
    "Dynamic": "#dd8452",  # orange (matches 2-bar Dynamic chart)
}

EXTERNALIZATION_SHADE_COLOR: str = "#9b8fbf"
EXTERNALIZATION_SHADE_ALPHA: float = 0.4
PVAL_CMAP_COLORS: List[str] = ["gray", "green"]


def get_path_type_color(label: str) -> str:
    """Return a deterministic color for a condition label."""
    return PATH_TYPE_COLORS.get(label, COLORS[hash(label) % len(COLORS)])


# ---------------------------------------------------------------------------
# Per-chart layout, font, and legend defaults (edit here to restyle figures)
# ---------------------------------------------------------------------------
SWEEP_STYLE: Dict[str, object] = {
    "panel_figsize": (8, 6),
    "title_fontsize": 26,
    "label_fontsize": 26,
    "tick_major_fontsize": 26,
    "tick_minor_fontsize": 24,
    "legend_fontsize": 22,
    "legend_title_fontsize": 20,
    "legend_loc": "upper right",
    "linewidth": 1.8,
    "alpha": 0.9,
}

AVG_REWARD_STYLE: Dict[str, object] = {
    "figsize": (8, 6),
    "title_fontsize": 26,
    "label_fontsize": 26,
    "tick_major_fontsize": 26,
    "tick_minor_fontsize": 24,
    "band_alpha": 0.15,
    "legend_loc": "upper left",
    "linear_legend_fontsize": 22,
    "linear_legend_title_fontsize": 20,
    "dqn_legend_fontsize": 18,
    "dqn_legend_title_fontsize": 18,
}

EXTERNALIZATION_STYLE: Dict[str, Dict[str, object]] = {
    "linear": {
        "figsize": (8, 5.5),
        "title_fontsize": 22,
        "label_fontsize": 20,
        "tick_major_fontsize": 18,
        "legend_fontsize": 16,
        "legend_loc": "lower right",
        "linewidth": 1.8,
        "ylim": (0, 10000),
        "num_yticks": 6,
    },
    "dqn": {
        "figsize": (8, 6),
        "title_fontsize": 24,
        "label_fontsize": 22,
        "tick_major_fontsize": 18,
        "legend_fontsize": 18,
        "legend_loc": "lower right",
        "linewidth": 1.8,
        "ylim": (0, 6000),
        "num_yticks": 5,
    },
}

BAR_CAPACITY_STYLE: Dict[str, Dict[str, object]] = {
    "linear": {
        "figsize_pair": (8, 6),
        "figsize_multi": (16, 6),
        "bar_width": 0.38,
        "title_fontsize": 26,
        "label_fontsize": 26,
        "tick_major_fontsize": 26,
        "tick_minor_fontsize": 24,
        "legend_fontsize": 22,
        "legend_title_fontsize": 20,
        "legend_bbox_left": (0, 1.05),
        "legend_bbox_right": (0.20, 1.05),
        "ylim": (0, 12000),
        "num_yticks": 7,
    },
    "dqn": {
        "figsize": (16, 6),
        "bar_width": 0.38,
        "title_fontsize": 26,
        "label_fontsize": 26,
        "tick_major_fontsize": 26,
        "tick_minor_fontsize": 24,
        "legend_fontsize": 22,
        "legend_bbox_left": (0.0, 1.05),
        "legend_bbox_right": (0.45, 1.05),
        "ylim": (0, 6000),
        "num_yticks": 5,
    },
}

FULL_RANGE_BAR_STYLE: Dict[str, object] = {
    "figsize": (8, 4.5),
    "title_fontsize": 16,
    "label_fontsize": 14,
    "tick_major_fontsize": 12,
    "legend_fontsize": 12,
    "legend_title_fontsize": 12,
    "legend_loc": "upper left",
    "ylim": (0, 12000),
    "num_yticks": 7,
}

LINES_BY_PATH_STYLE: Dict[str, object] = {
    "figsize": (8, 4.5),
    "title_fontsize": 16,
    "label_fontsize": 14,
    "tick_major_fontsize": 12,
    "legend_fontsize": 12,
    "legend_title_fontsize": 12,
    "legend_loc": "lower right",
    "linewidth": 1.8,
    "band_alpha": 0.15,
    "ylim": (0, 10000),
    "num_yticks": 6,
}

PVAL_HEATMAP_STYLE: Dict[str, Dict[str, object]] = {
    "linear_small": {
        "figsize": (6.0, 8.0),
        "annot_fontsize": 20,
        "tick_fontsize": 20,
        "title_fontsize": 26,
        "label_fontsize": 26,
        "legend_fontsize": 22,
        "legend_loc": "upper center",
        "legend_bbox": (0.5, 1.30),
        "legend_ncol": 1,
        "title_pad": 100,
    },
    "linear_large": {
        "annot_fontsize": 12,
        "tick_fontsize": 14,
        "title_fontsize": 26,
        "label_fontsize": 26,
        "legend_fontsize": 22,
        "legend_loc": "lower center",
        "legend_bbox": (0.5, 1.02),
        "legend_ncol": 2,
        "title_pad": 110,
    },
    "dqn": {
        "figsize": (6, 8),
        "annot_fontsize": 16,
        "tick_fontsize": 16,
        "title_fontsize": 26,
        "label_fontsize": 26,
        "legend_fontsize": 22,
        "legend_loc": "upper center",
        "legend_bbox": (0.5, 1.30),
        "legend_ncol": 1,
        "title_pad": 100,
    },
}


# ---------------------------------------------------------------------------
# Common plotting and statistical verdict helpers
# ---------------------------------------------------------------------------
def slug(label: str) -> str:
    """Normalize a display label to a filesystem-safe lowercase slug."""
    return label.lower().replace(" ", "_")


def sort_numeric_strings(values: Iterable[str]) -> List[str]:
    """Sort numeric string labels (e.g. learning rates) by float value."""
    return sorted(
        values,
        key=lambda s: float(s) if s not in {"unknown", ""} else float("inf"),
    )


def to_pdf_path(path: str) -> str:
    """Return `path` with a `.pdf` extension."""
    root, _ = os.path.splitext(path)
    return root + ".pdf"


def save_figure(
    fig: plt.Figure,
    output_path: str,
    *,
    dpi: int | None = 150,
    tight_layout: bool = False,
) -> None:
    """Save `fig` as both `.pdf` and `.png`, creating parent directories."""
    if tight_layout:
        fig.tight_layout()
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    root = output_path[:-4] if output_path.endswith((".pdf", ".png")) else output_path
    save_kwargs: Dict[str, object] = {"bbox_inches": "tight"}
    if dpi is not None:
        save_kwargs["dpi"] = dpi
    fig.savefig(f"{root}.pdf", **save_kwargs)
    fig.savefig(f"{root}.png", **save_kwargs)
    plt.close(fig)


def strip_axes(ax: plt.Axes) -> None:
    """Remove grid lines and hide top/right spines."""
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def mark_curve_max(ax: plt.Axes, x: np.ndarray, y: np.ndarray, color: str) -> None:
    """Place a star marker at the maximum finite y of a curve."""
    if x.size == 0 or y.size == 0:
        return
    with np.errstate(invalid="ignore"):
        idx = np.nanargmax(y) if np.isfinite(y).any() else None
    if idx is None:
        return
    ax.scatter(
        x[idx], y[idx], marker="*", s=240, edgecolor="none", c=[color], zorder=5
    )


def externalizing_row_mask(sig: np.ndarray) -> np.ndarray:
    """Boolean mask of rows passing the paper's externalization verdict.

    Row `r` passes iff:
      (C1) col `r + 1` is significant (strictly outperforms the next higher
           artifactless capacity), and
      (C2) every col in `0..r` is significant (outperforms all artifactless
           capacities at or below `r`).
    """
    n_rows = sig.shape[0]
    passing = np.zeros(n_rows, dtype=bool)
    for r in range(n_rows):
        if (r + 1 < n_rows) and bool(sig[r, r + 1]) and bool(sig[r, : r + 1].all()):
            passing[r] = True
    return passing


def outline_externalizing_heatmap_cells(ax: plt.Axes, sig: np.ndarray) -> None:
    """Draw black outlines around headline cells of rows passing externalization."""
    n_rows = sig.shape[0]
    passing = externalizing_row_mask(sig)
    inset = 0.06
    for r in range(n_rows):
        if not passing[r]:
            continue
        for c in range(r + 1, n_rows):
            if not sig[r, c]:
                break
            ax.add_patch(
                Rectangle(
                    (c + inset, r + inset),
                    1 - 2 * inset,
                    1 - 2 * inset,
                    fill=False,
                    edgecolor="black",
                    linewidth=1.5,
                    zorder=10,
                )
            )
