import argparse
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

# Prefer Helvetica-like sans fonts (Nature-style)
matplotlib.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Helvetica",
            "Arial",
            "Nimbus Sans",
            "DejaVu Sans",
        ],
    }
)

# Improved color palette (colorblind-friendly)
COLORS = [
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


# @title More Utility Code
def _parse_learning_rate_from_run_key(run_key: str) -> str:
    """
    Extract the learning rate substring from a run_key like:
    "experiment_runs/learning_rate_0.0001/network_depth_2/network_width_8"

    Returns the string form (e.g., "0.0001" or "1e-05") so that we preserve
    the original representation for labeling, while also enabling numeric
    sorting by converting to float when needed.
    """
    try:
        prefix = "learning_rate_"
        start = run_key.index(prefix) + len(prefix)
        end = run_key.index("/network_depth_", start)
        return run_key[start:end]
    except ValueError:
        return "unknown"


def _parse_optimal_path_from_run_key(run_key: str) -> bool:
    """
    Determine whether the run was performed with optimal path generation.

    We infer this from substrings in the run_key, e.g.:
    ".../generate_optimal_path_True/..." or
    ".../generate_optimal_path_False/..."
    If neither is present, default to False.
    """
    if "generate_optimal_path_True" in run_key:
        return True
    if "generate_optimal_path_False" in run_key:
        return False
    # Fallback: some aggregators may append a plain "optimal_path" marker
    if (
        "/optimal_path" in run_key
        or run_key.endswith("optimal_path")
        or "optimal_path" in run_key
    ):
        return True
    return False


def _sort_unique(values: List[str]) -> List[str]:
    """Sort a list of numeric strings by their float value."""
    return sorted(
        values,
        key=lambda s: float(s) if s not in {"unknown", ""} else float("inf"),
    )


def load_results(json_path: str) -> pd.DataFrame:
    """
    Load results JSON or JSONL into a DataFrame with columns:
    [learning_rate, depth, width, avg_success_rate,
    avg_average_episodic_reward]

    Supports both JSON array format (legacy) and JSONL format
    (one JSON object per line).
    """
    with open(json_path, "r", encoding="utf-8") as f:
        first_char = f.read(1)
        f.seek(0)

        if first_char == "[":
            data: List[Dict] = json.load(f)
        else:
            data = []
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError:
                    print(f"Warning: Skipping malformed line" f" in {json_path}")
                    continue

    records: List[Dict] = []
    max_learning_rate_per_capacity = {}
    for row in data:
        run_key = row.get("run_key", "")
        lr_str = row.get(
            "learning_rate_str",
            _parse_learning_rate_from_run_key(run_key),
        )
        optimal_path = row.get(
            "optimal_path",
            _parse_optimal_path_from_run_key(run_key),
        )
        # Optional new metrics
        auc_val = row.get("average_reward_area_under_curve")
        try:
            auc_float = float(auc_val) if auc_val is not None else np.nan
        except (TypeError, ValueError):
            auc_float = np.nan
        reward_curve_val = row.get("average_reward_curve", None)
        reward_curve_standard_error_val = row.get(
            "average_reward_curve_standard_error", None
        )
        per_seed_auc_val = row.get("per_seed_aucs", None)
        per_seed_auc_standard_error_val = row.get("per_seed_auc_standard_error", None)
        # Optional per-seed curves at each timestep (list-of-lists [T][S])
        all_avg_episodic_reward_val = row.get("all_avg_episodic_reward", None)
        record = {
            "learning_rate_str": lr_str,
            "learning_rate": (
                float(lr_str) if lr_str not in {"unknown", ""} else np.nan
            ),
            "optimal_path": optimal_path,
            "depth": int(row.get("depth", row.get("network_depth"))),
            "width": int(row.get("width", row.get("network_width"))),
            # "avg_success_rate": float(row["avg_success_rate"]),
            # "avg_average_episodic_reward": float(
            #    row["avg_average_episodic_reward"]
            # ),
            # New columns (may be NaN/None if not present)
            "average_reward_area_under_curve": auc_float,
            "average_reward_curve": reward_curve_val,
            "average_reward_curve_standard_error": reward_curve_standard_error_val,
            "per_seed_aucs": per_seed_auc_val,
            "per_seed_auc_standard_error": per_seed_auc_standard_error_val,
            # "all_avg_episodic_reward": all_avg_episodic_reward_val,
        }
        records.append(record)

    df = pd.DataFrame.from_records(records)
    return df


# @title Plotting Utilities
def _to_pdf_path(path: str) -> str:
    root, _ = os.path.splitext(path)
    return root + ".pdf"


def _snap_axes_to_ticks(ax: plt.Axes) -> None:
    """Make both axes end exactly on tick positions."""
    # X: if ticks exist, clamp limits to first/last tick
    xt = ax.get_xticks()
    if xt is not None and len(xt) > 1:
        ax.set_xlim(xt[0], xt[-1])
    # Y: use auto ticks (force draw first), then clamp
    ax.figure.canvas.draw_idle()
    yt = ax.get_yticks()
    if yt is not None and len(yt) > 1:
        ax.set_ylim(yt[0], yt[-1])


def _strip_axes(ax: plt.Axes) -> None:
    """Apply visual cleanup: no grid, hide top/right spines."""
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _mark_curve_max(ax: plt.Axes, x: np.ndarray, y: np.ndarray, color) -> None:
    """Place a star marker at the maximum y of a curve (ignores NaNs)."""
    if x.size == 0 or y.size == 0:
        return
    with np.errstate(invalid="ignore"):
        idx = np.nanargmax(y) if np.isfinite(y).any() else None
    if idx is None:
        return
    ax.scatter(x[idx], y[idx], marker="*", s=240, edgecolor="none", c=[color], zorder=5)


def _add_legend(ax: plt.Axes, title: str = "Network Size") -> None:
    handles, labels = ax.get_legend_handles_labels()
    if handles and labels:
        ax.legend(
            handles,
            labels,
            title=title,
            fontsize=12,
            title_fontsize=12,
            loc="upper right",
            frameon=False,
        )


# Stable color mapping for path-type labels (matches linear plotting script)
PATH_TYPE_COLORS = {
    "No Path": "#4c72b0",  # blue
    "Artifactless": "#4c72b0",  # blue (alias for No Path)
    "Optimal Path": "#dd8452",  # orange
    "Misleading Path": "#55a868",  # green
    "Random Path": "#c44e52",  # red
    "Landmarks": "#8172b3",  # purple
    "Suboptimal Path": "#937860",  # brown
    "Non Stationary": "#937860",  # brown
}


def _get_path_type_color(label: str) -> str:
    """Return a stable color for a path-type label, falling back to COLORS cycling."""
    return PATH_TYPE_COLORS.get(label, COLORS[hash(label) % len(COLORS)])


def _slug(label: str) -> str:
    return label.lower().replace(" ", "_")


def _build_pair_color_map(
    df_all: pd.DataFrame,
    cmap_name: str = "tab20",
) -> Dict[Tuple[int, int], str]:
    """Create a stable color map for (depth,width) pairs across plots."""
    pairs_iter = (
        df_all[["depth", "width"]]
        .drop_duplicates()
        .sort_values(["depth", "width"])  # type: ignore
        .itertuples(index=False, name=None)
    )
    pairs = list(pairs_iter)
    return {pair: COLORS[idx % len(COLORS)] for idx, pair in enumerate(pairs)}


def _plot_step_size_sweep(
    paths: List[Tuple[str, pd.DataFrame]],
    shared_colors: Dict[Tuple[int, int], str],
    ylabel: str,
    output_path: str,
) -> None:
    """
    Plot total reward (AUC) across step sizes, one panel per group.
    """
    metric = "average_reward_area_under_curve"
    for path_label, df in paths:
        if df.empty:
            return

    fig, axes = plt.subplots(1, len(paths), figsize=(8 * len(paths), 6), squeeze=False)

    pair_to_color = shared_colors

    def _draw_panel(ax, df_filtered: pd.DataFrame, title: str) -> None:
        if df_filtered.empty:
            ax.set_visible(False)
            return

        # Build per-(depth,width) curves over learning rates
        lr_strs_local = _sort_unique(df_filtered["learning_rate_str"].unique().tolist())
        x = np.arange(len(lr_strs_local))
        caps_df = df_filtered[["depth", "width"]].drop_duplicates().sort_values(["depth", "width"])  # type: ignore

        for depth_val, width_val in caps_df.itertuples(index=False, name=None):
            sub = df_filtered[
                (df_filtered["depth"] == depth_val)
                & (df_filtered["width"] == width_val)
            ]
            sub_map = {
                lr: v
                for lr, v in zip(
                    sub["learning_rate_str"].tolist(), sub[metric].tolist()
                )
            }
            y = np.array([sub_map.get(lr, np.nan) for lr in lr_strs_local], dtype=float)

            color = pair_to_color[(depth_val, width_val)]
            ax.plot(
                x,
                y,
                marker="o",
                linewidth=1.8,
                alpha=0.9,
                linestyle="-",
                color=color,
                label=f"{depth_val}x{width_val}",
            )
            _mark_curve_max(ax, x, y, color)

        ax.tick_params(axis="both", which="major", labelsize=26)
        ax.tick_params(axis="both", which="minor", labelsize=24)
        ax.set_title(title, fontsize=26)
        ax.set_xticks(x)
        ax.set_xticklabels(lr_strs_local, rotation=45, ha="right")
        ax.set_xlabel("Step-size", fontsize=26)
        yticks = np.linspace(0, 5500, 5)
        ax.set_yticks(yticks)
        ax.set_yticklabels([int(t) for t in yticks])
        ax.set_ylabel(ylabel, fontsize=26)
        ax.set_ylim(0, 5500)

        _strip_axes(ax)
        _snap_axes_to_ticks(ax)

    # Draw panels
    for i, (path_label, df) in enumerate(paths):
        _draw_panel(axes[0, i], df, path_label)

    # Match y-limits for comparability
    ymins, ymaxs = [], []
    for ax in axes[0, :]:
        if ax.get_visible():
            ymin, ymax = ax.get_ylim()
            ymins.append(ymin)
            ymaxs.append(ymax)
    if ymins and ymaxs:
        common_ylim = (min(ymins), max(ymaxs))
        for ax in axes[0, :]:
            if ax.get_visible():
                ax.set_ylim(*common_ylim)
                _snap_axes_to_ticks(ax)

    for ax in axes[0, :]:
        if ax.get_visible():
            legend = ax.legend(
                fontsize=22,
                loc="upper right",
                frameon=True,
                framealpha=0.5,
            )
            legend.get_frame().set_facecolor("white")

    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(_to_pdf_path(output_path), bbox_inches="tight")
    png_path = _to_pdf_path(output_path).replace(".pdf", ".png")
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)


def _plot_best_avg_reward_curves(
    label: str,
    df: pd.DataFrame,
    shared_colors: Dict[Tuple[int, int], str],
    output_path: str,
) -> None:
    """Plot reward curves by capacity, selecting the learning rate that maximizes
    reward AUC for each (depth, width) group.

    Requires columns:
      - "average_reward_area_under_curve"
      - "average_reward_curve"
      - "average_reward_curve_standard_error"
    """
    if df.empty:
        return
    if (
        "average_reward_area_under_curve" not in df.columns
        or "average_reward_curve" not in df.columns
    ):
        return

    pair_to_color = shared_colors

    def _draw_panel(ax, df_panel: pd.DataFrame, title: str) -> None:
        if df_panel.empty:
            ax.set_visible(False)
            return
        groups = df_panel.groupby(["depth", "width"], dropna=False)
        x = None
        for (depth_val, width_val), sub in groups:
            sub_valid = sub.dropna(
                subset=[
                    "average_reward_area_under_curve",
                    "average_reward_curve",
                    "average_reward_curve_standard_error",
                ]
            )
            if sub_valid.empty:
                continue
            idx = sub_valid["average_reward_area_under_curve"].idxmax()
            best_row = df_panel.loc[idx]

            mean_curve = np.asarray(best_row["average_reward_curve"]).mean(axis=0)
            sem_curve = np.asarray(best_row["average_reward_curve_standard_error"])
            if mean_curve is None:
                continue
            # Plot x in thousands of steps: subsampled every 10 steps -> index / 100
            x = np.arange(mean_curve.shape[0], dtype=float) / 100.0
            color = pair_to_color[(int(depth_val), int(width_val))]
            cap_label = f"{int(depth_val)}x{int(width_val)}"
            ax.plot(
                x,
                mean_curve,
                linestyle="-",
                color=color,
                label=cap_label,
            )

            if sem_curve is not None and np.all(np.isfinite(sem_curve)):
                ax.fill_between(
                    x,
                    mean_curve - sem_curve,
                    mean_curve + sem_curve,
                    color=color,
                    alpha=0.15,
                    linewidth=0,
                )

        ax.set_title(title, fontsize=26)
        ax.set_xlabel("Time Step (x $10^3$)", fontsize=26)
        ax.set_ylabel("Average Reward", fontsize=26)
        if x is not None:
            x_ticks = np.linspace(start=x[0], stop=x[-1], num=5)
            ax.set_xticks(x_ticks)
            ax.set_xticklabels([f"{int(round(t))}" for t in x_ticks])
            ax.set_xlim(0, x_ticks[-1])
        yticks = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05]
        ax.set_yticks(yticks)
        ax.set_ylim(0, 0.05)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="both", which="major", labelsize=26)
        ax.tick_params(axis="both", which="minor", labelsize=24)
        ax.grid(False)

    fig, ax = plt.subplots(figsize=(8, 6))
    _draw_panel(ax, df, label)

    handles, labels = ax.get_legend_handles_labels()
    if handles and labels:
        ax.legend(
            title="Network Size",
            fontsize=18,
            title_fontsize=18,
            loc="upper left",
            frameon=False,
        )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(_to_pdf_path(output_path), dpi=150, bbox_inches="tight")
    png_path = _to_pdf_path(output_path).replace(".pdf", ".png")
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _sorted_capacities(df: pd.DataFrame) -> List[Tuple[int, int]]:
    """Return unique (depth, width) pairs ordered by total units (depth * width), then depth."""
    pairs = (
        df[["depth", "width"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )
    return sorted(((int(d), int(w)) for d, w in pairs), key=lambda dw: (dw[0] * dw[1], dw[0]))


def _externalizing_capacities(
    pathless_df: pd.DataFrame,
    path_df: pd.DataFrame,
    metric: str,
    dot_metric: str,
) -> set[Tuple[int, int]]:
    """Return the set of (depth, width) capacities that pass the externalization verdict.

    Capacities are ordered by total units (depth * width). Row r passes iff:
      (C1) col r+1 is significant (rounded p <= 0.05), and
      (C2) every col in 0..r is significant.
    """
    capacities = _sorted_capacities(pathless_df)

    def _best_seeds(df: pd.DataFrame, d: int, w: int) -> Optional[np.ndarray]:
        sub = df[(df["depth"] == d) & (df["width"] == w)]
        if sub.empty:
            return None
        best_idx = sub[metric].idxmax()
        return np.array(sub.loc[best_idx, dot_metric])

    n = len(capacities)
    sig = np.zeros((n, n), dtype=bool)
    for r, (d_p, w_p) in enumerate(capacities):
        data_p = _best_seeds(path_df, d_p, w_p)
        for c, (d_n, w_n) in enumerate(capacities):
            data_n = _best_seeds(pathless_df, d_n, w_n)
            if data_p is None or data_n is None:
                continue
            _, p_val = stats.ttest_ind(data_n, data_p, equal_var=True, alternative="less")
            sig[r, c] = round(float(p_val), 2) <= 0.05

    passing: set[Tuple[int, int]] = set()
    for r, cap in enumerate(capacities):
        if (r + 1 < n) and bool(sig[r, r + 1]) and bool(sig[r, : r + 1].all()):
            passing.add(cap)
    return passing


def _plot_externalization_curves(
    pathless_df: pd.DataFrame,
    path_df: pd.DataFrame,
    pathless_label: str,
    path_label: str,
    metric: str,
    dot_metric: str,
    error_metric: str,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: str,
) -> None:
    """Plot artifactual vs artifactless DQN mean performance curves with the
    same-capacity significant externalization region shaded between them."""
    if pathless_df.empty or path_df.empty:
        return

    capacities = _sorted_capacities(pathless_df)
    path_caps = set(_sorted_capacities(path_df))
    common = [c for c in capacities if c in path_caps]
    if not common:
        return

    def _best_row(df: pd.DataFrame, d: int, w: int) -> pd.Series:
        sub = df[(df["depth"] == d) & (df["width"] == w)]
        return sub.loc[sub[metric].idxmax()]

    x = np.arange(len(common), dtype=float)
    y_pathless = np.array([float(_best_row(pathless_df, d, w)[metric]) for d, w in common])
    y_path = np.array([float(_best_row(path_df, d, w)[metric]) for d, w in common])

    same_cap_sig = np.zeros(len(common), dtype=bool)
    for i, (d, w) in enumerate(common):
        data_n = np.array(_best_row(pathless_df, d, w)[dot_metric])
        data_p = np.array(_best_row(path_df, d, w)[dot_metric])
        _, p_val = stats.ttest_ind(data_n, data_p, equal_var=True, alternative="less")
        same_cap_sig[i] = round(float(p_val), 2) <= 0.05

    fig, ax = plt.subplots(figsize=(8, 6))
    pathless_color = _get_path_type_color(pathless_label)
    path_color = _get_path_type_color(path_label)

    ax.fill_between(
        x,
        y_pathless,
        y_path,
        where=same_cap_sig,
        color="#9b8fbf",
        alpha=0.4,
        linewidth=0,
        label="Externalizes\nMemory",
    )
    ax.plot(
        x,
        y_pathless,
        marker="o",
        linewidth=1.8,
        color=pathless_color,
        label=pathless_label,
    )
    ax.plot(
        x,
        y_path,
        marker="o",
        linewidth=1.8,
        color=path_color,
        label=path_label,
    )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{d}x{w}\n({d * w})" for d, w in common])
    ax.set_xlabel(xlabel, fontsize=22)
    ax.set_ylabel(ylabel, fontsize=22)
    if title:
        ax.set_title(title, fontsize=24)
    ax.tick_params(axis="both", which="major", labelsize=18)

    yticks = np.linspace(0, 6000, 5)
    ax.set_yticks(yticks)
    ax.set_yticklabels([int(t) for t in yticks])
    ax.set_ylim(0, 6000)
    _strip_axes(ax)

    ax.legend(
        fontsize=18,
        loc="lower right",
        frameon=False,
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(_to_pdf_path(output_path), dpi=150, bbox_inches="tight")
    png_path = _to_pdf_path(output_path).replace(".pdf", ".png")
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_pvals(
    pathless_df: pd.DataFrame,
    path_df: pd.DataFrame,
    metric: str,
    dot_metric: Optional[str],
    error_metric: str,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: str,
    agg: str = "max",
    show_error_bars: bool = True,
    capsize: float = 3.0,
    path_label: str = "Path Visible",
    pathless_label: str = "Artifactless",
    pathless_color: str = "#d62728",
    path_color: str = "#1f77b4",
    show_sample_dots: bool = True,
    sample_dot_size: float = 18.0,
    sample_dot_alpha: float = 0.75,
    mask_lower_triangle: bool = False,
) -> None:
    capacities = _sorted_capacities(pathless_df)

    def _best_lr_seed_values(
        sub_df: pd.DataFrame,
    ) -> Optional[np.ndarray]:
        if sub_df.empty:
            return None
        best_idx = sub_df[metric].idxmax()
        candidate = sub_df.loc[best_idx, dot_metric]
        return np.array(candidate)

    p_values: Dict[str, Dict[str, float]] = {}
    for d_i, w_i in capacities:
        size_i = f"{d_i}x{w_i}"
        df_sub_i = pathless_df[
            (pathless_df["depth"] == d_i)
            & (pathless_df["width"] == w_i)
        ]
        data_i = _best_lr_seed_values(df_sub_i)

        p_values[size_i] = {}
        for d_j, w_j in capacities:
            size_j = f"{d_j}x{w_j}"
            df_sub_j = path_df[
                (path_df["depth"] == d_j)
                & (path_df["width"] == w_j)
            ]
            data_j = _best_lr_seed_values(df_sub_j)

            _, p_value = stats.ttest_ind(
                data_i, data_j,
                equal_var=True,
                alternative="less",
            )
            p_values[size_i][size_j] = p_value

    p_values_df = pd.DataFrame(p_values)
    print(p_values_df)

    mask = None
    if mask_lower_triangle:
        mask = np.zeros_like(p_values_df.values, dtype=bool)
        size_labels = list(p_values_df.index)
        for i, size_i in enumerate(size_labels):
            for j, size_j in enumerate(size_labels):
                d_i, w_i = map(int, size_i.split("x"))
                d_j, w_j = map(int, size_j.split("x"))
                if d_i * w_i > d_j * w_j:
                    mask[i, j] = True

    custom_cmap = ListedColormap(["gray", "green"])
    sig = np.round(p_values_df.values, 2) <= 0.05
    color_matrix = pd.DataFrame(
        sig.astype(int),
        index=p_values_df.index,
        columns=p_values_df.columns,
    )

    fig = plt.figure(figsize=(6, 8))
    ax = sns.heatmap(
        color_matrix,
        mask=mask,
        annot=p_values_df,
        fmt=".2f",
        cmap=custom_cmap,
        square=True,
        linewidths=0.1,
        cbar=False,
        annot_kws={"size": 16},
    )
    ax.tick_params(axis="both", labelsize=16)

    if not mask_lower_triangle:
        n_rows = sig.shape[0]
        for r in range(n_rows):
            cond1 = (r + 1 < n_rows) and bool(sig[r, r + 1])
            cond2 = bool(sig[r, : r + 1].all())
            if not (cond1 and cond2):
                continue
            for c in range(r + 1, n_rows):
                if not sig[r, c]:
                    break
                inset = 0.06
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

    plt.gca().grid(False)

    legend_elements = [
        Patch(
            facecolor="green",
            label="$p \\leq 0.05$ (significant)",
        ),
        Patch(
            facecolor="gray",
            label="$p > 0.05$ (not significant)",
        ),
    ]
    plt.legend(
        handles=legend_elements,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.30),
        ncol=1,
        fontsize=22,
    )

    ax.set_title(
        f"P-values for the Null Hypothesis\n"
        f"{pathless_label} $\\geq$ {path_label}",
        fontsize=26,
        pad=100,
    )
    plt.xlabel(
        f"Network Size ({pathless_label})", fontsize=26
    )
    plt.ylabel(
        f"Network Size ({path_label})", fontsize=26
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(_to_pdf_path(output_path), dpi=150, bbox_inches="tight")
    png_path = _to_pdf_path(output_path).replace(".pdf", ".png")
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_total_reward_by_capacity(
    paths: List[Tuple[str, pd.DataFrame]],
    metric: str,
    dot_metric: Optional[str],
    error_metric: str,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: str,
    agg: str = "max",  # y-value per bar: "max" or "mean" across LRs
    show_error_bars: bool = True,  # toggle error bars
    capsize: float = 3.0,  # error bar cap size
    path_label: str = "Path",
    pathless_label: str = "No Path",
    pathless_color: str = "#EC8380",  # red
    path_color: str = "#89BEDF",  # blue
    show_sample_dots: bool = True,
    sample_dot_size: float = 18.0,
    sample_dot_alpha: float = 0.75,
    sample_jitter: float = 0,
) -> None:
    # Use the global color palette
    colors = COLORS
    for path_label, df in paths:
        if df.empty:
            return
    if agg not in {"max", "mean"}:
        raise ValueError("agg must be 'max' or 'mean'")

    def _get(pvt: pd.DataFrame | None, d: int, w: int, value_col: str) -> float:
        if pvt is None or (d, w) not in pvt.index:
            return float("nan")
        # Ensure we index with a tuple index correctly
        idx_key = (d, w)
        try:
            raw_val = pvt.loc[idx_key][value_col]
        except (KeyError, IndexError, TypeError, ValueError):
            return float("nan")
        coerced = pd.to_numeric(pd.Series([raw_val]), errors="coerce").iloc[0]
        return float(coerced) if pd.notna(coerced) else float("nan")

    fig = None
    ax = None
    num_bars = len(paths)
    bar_width = 0.38
    group_gap = 0.3 * num_bars if num_bars > 2 else 0.15

    # Per (depth,width) stats across learning rates
    for i, (path_label, df) in enumerate(paths):
        color = _get_path_type_color(path_label)
        idx = df.groupby(["depth", "width"])[metric].idxmax()
        best_rows = df.loc[idx]
        agg_stats = best_rows.groupby(["depth", "width"]).agg(
            mean=(metric, np.mean),
            sem=((f"{error_metric}", "first")),
            count=(metric, "count"),
            max=(metric, np.max),
        )
        agg_stats = agg_stats.reset_index()
        agg_stats = agg_stats.sort_values(["depth", "width"])  # type: ignore[call-arg]

        capacities = _sorted_capacities(agg_stats)
        labels = [f"{d}x{w}\n({d * w})" for d, w in capacities]

        value_col = "max"
        value_pivot = agg_stats.pivot_table(
            index=["depth", "width"],
            values=value_col,
            aggfunc="first",
        )
        sem_pivot = (
            agg_stats.pivot_table(
                index=["depth", "width"],
                values="sem",
                aggfunc="first",
            )
            if show_error_bars
            else None
        )

        y = [_get(value_pivot, d, w, value_col) for d, w in capacities]
        yerr = (
            [_get(sem_pivot, d, w, "sem") for d, w in capacities]
            if show_error_bars
            else None
        )

        if i == 0:
            fig, ax = plt.subplots(figsize=(16, 6))

        x = np.arange(len(labels)) * (1.0 + group_gap)
        offset = (i - (len(paths) - 1) / 2) * bar_width
        ax.bar(
            x + offset,
            y,
            width=bar_width,
            color=color,
            label=path_label,
            yerr=yerr,
            capsize=capsize if show_error_bars else 0.0,
        )

    zorder = 1
    if show_sample_dots:

        def _best_lr_seed_values(sub_df: pd.DataFrame) -> Optional[np.ndarray]:
            if sub_df.empty:
                return None
            best_idx = sub_df[metric].idxmax()
            candidate = sub_df.loc[best_idx, dot_metric]
            return np.array(candidate)

        x = np.arange(len(labels)) * (1.0 + group_gap)
        for idx_cap, (d_val, w_val) in enumerate(capacities):
            for i, (path_label, df) in enumerate(paths):
                color = _get_path_type_color(path_label)
                sub = df[(df["depth"] == d_val) & (df["width"] == w_val)]
                vals = _best_lr_seed_values(sub)
                if not sub.empty and vals is not None and vals.size > 0:
                    offset = (i - (len(paths) - 1) / 2) * bar_width
                    xs = [x[idx_cap] + offset] * vals.size
                    ax.scatter(
                        xs,
                        vals,
                        s=sample_dot_size,
                        color=color,
                        edgecolors="white",
                        linewidths=0.4,
                        alpha=sample_dot_alpha,
                        zorder=zorder,
                    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.tick_params(axis="both", which="major", labelsize=26)
    ax.tick_params(axis="both", which="minor", labelsize=24)
    ax.set_xlabel(xlabel, fontsize=26)
    yticks = np.linspace(0, 6000, 5)
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{t:.1f}" for t in yticks])
    ax.set_ylim(0, 6000)
    ax.set_ylabel(ylabel, fontsize=26)
    if title:
        ax.set_title(title, fontsize=26)
    ax.grid(False)

    handles, labels_leg = ax.get_legend_handles_labels()
    if len(paths) > 2:
        midpoint = len(labels_leg) // 2
        legend1 = ax.legend(
            handles[:midpoint],
            labels_leg[:midpoint],
            loc="upper left",
            fontsize=22,
            ncols=1,
            bbox_to_anchor=(0.0, 1.05),
            frameon=False,
        )
        ax.legend(
            handles[midpoint:],
            labels_leg[midpoint:],
            loc="upper left",
            fontsize=22,
            ncols=1,
            bbox_to_anchor=(0.45, 1.05),
            frameon=False,
        )
        ax.add_artist(legend1)
    else:
        ax.legend(
            handles,
            labels_leg,
            loc="upper left",
            fontsize=22,
            ncols=2,
            bbox_to_anchor=(0.0, 1.05),
            frameon=False,
        )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(_to_pdf_path(output_path), dpi=150, bbox_inches="tight")
    png_path = _to_pdf_path(output_path).replace(".pdf", ".png")
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _generate_latex_table(
    pathless_df: pd.DataFrame,
    path_experiments: List[Tuple[str, pd.DataFrame]],
    metric: str,
    error_metric: str,
    output_path: str,
    pathless_label: str = "No Path",
    decimal_places: int = 2,
) -> None:
    """Generate a standalone LaTeX table of DQN Total Reward (Mean +- SEM) by depth x width."""
    depths = sorted(pathless_df["depth"].unique())
    widths = sorted(pathless_df["width"].unique())

    def _best_map(df: pd.DataFrame) -> Dict[Tuple[int, int], Tuple[float, float]]:
        idx = df.groupby(["depth", "width"])[metric].idxmax()
        best = df.loc[idx]
        return {
            (int(r["depth"]), int(r["width"])): (float(r[metric]), float(r[error_metric]))
            for _, r in best.iterrows()
        }

    all_rows: List[Tuple[str, Dict[Tuple[int, int], Tuple[float, float]], set[Tuple[int, int]]]] = [
        (pathless_label, _best_map(pathless_df), set())
    ]
    for label, df in path_experiments:
        passing = _externalizing_capacities(pathless_df, df, metric, "per_seed_aucs")
        all_rows.append((label, _best_map(df), passing))

    num_w = len(widths)
    col_format = "lc" + "c" * num_w
    header_w = " & ".join([f"\\textbf{{{w}}}" for w in widths])
    lines = [
        "\\documentclass{standalone}",
        "\\usepackage{booktabs}",
        "\\usepackage{amsmath}",
        "\\usepackage{amssymb}",
        "\\usepackage{multirow}",
        "\\usepackage[T1]{fontenc}",
        "\\pagestyle{empty}",
        "",
        "\\begin{document}",
        "\\large",
        "",
        f"\\begin{{tabular}}{{{col_format}}}",
        "\\toprule",
        f"\\textbf{{Setting}} & \\textbf{{Depth}} & \\multicolumn{{{num_w}}}{{c}}{{\\textbf{{Width}}}} \\\\",
        f"\\cmidrule(lr){{3-{num_w + 2}}}",
        f" &  & {header_w} \\\\",
        "\\midrule",
    ]
    for idx_row, (label, data_map, passing) in enumerate(all_rows):
        if idx_row > 0:
            lines.append("\\midrule")
        for d_idx, d in enumerate(depths):
            prefix = f"\\multirow{{{len(depths)}}}{{*}}{{{label}}}" if d_idx == 0 else ""
            cells = []
            for w in widths:
                if (d, w) in data_map:
                    m, s = data_map[(d, w)]
                    if (d, w) in passing:
                        cells.append(f"\\textbf{{{m:.{decimal_places}f} $\\pm$ {s:.{decimal_places}f}}}")
                    else:
                        cells.append(f"${m:.{decimal_places}f} \\pm {s:.{decimal_places}f}$")
                else:
                    cells.append("N/A")
            lines.append(f"{prefix} & {d} & " + " & ".join(cells) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "",
        "\\end{document}",
    ]
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote LaTeX table to: {output_path}")


def _resolve_mode_file(directory: str, path_mode: str, candidates: List[str]) -> str:
    for pattern in candidates:
        candidate = os.path.join(directory, pattern.format(path_mode=path_mode))
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(
        f"Could not find file for path_mode={path_mode} in {directory}; tried {candidates}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate DQN paper figures.")
    parser.add_argument(
        "--confirmation-dir",
        default="data/processed/deep_confirmation",
        help="Directory containing DQN confirmation JSONL files.",
    )
    parser.add_argument(
        "--sweep-dir",
        default="data/processed/deep_sweeps",
        help="Directory containing DQN step-size sweep JSON/JSONL files.",
    )
    parser.add_argument(
        "--output-dir",
        default="deep_plots_final",
        help="Root directory for generated plots.",
    )
    parser.add_argument(
        "--baseline-label",
        default="Artifactless",
        help="Legend/axis label for the baseline condition (e.g. 'Artifactless' or 'No Path').",
    )
    parser.add_argument(
        "--mask-lower-triangle",
        action="store_true",
        help="Mask lower triangle of p-value heatmaps (legacy layout).",
    )
    args = parser.parse_args()

    conf_patterns = [
        "full_run_deep_parquet_apr_6_path_mode_{path_mode}_confirmation.jsonl",
        "path_mode_{path_mode}_confirmation.jsonl",
        "{path_mode}_confirmation.jsonl",
    ]
    sweep_patterns = [
        "{path_mode}_aggregation_progress.jsonl",
        "{path_mode}_results.json",
        "full_run_deep_parquet_mar_25_path_mode_{path_mode}_aggregation_progress.jsonl",
    ]

    conf_dfs = {
        mode: load_results(_resolve_mode_file(args.confirmation_dir, mode, conf_patterns))
        for mode in [
            "NONE",
            "SHORTEST_PATH",
            "SUBOPTIMAL_PATH",
            "MISLEADING_PATH",
            "RANDOM_PATH",
            "LANDMARKS",
        ]
    }
    sweep_dfs = {}
    if args.sweep_dir and os.path.isdir(args.sweep_dir):
        for mode in conf_dfs:
            try:
                sweep_dfs[mode] = load_results(
                    _resolve_mode_file(args.sweep_dir, mode, sweep_patterns)
                )
            except FileNotFoundError:
                pass

    baseline = args.baseline_label
    outdir = args.output_dir
    EXP1 = os.path.join(outdir, "experiment_1")
    EXP2 = os.path.join(outdir, "experiment_2")

    shared_colors = _build_pair_color_map(conf_dfs["NONE"])
    mode_to_label = {
        "NONE": baseline,
        "RANDOM_PATH": "Random Path",
        "LANDMARKS": "Landmarks",
        "MISLEADING_PATH": "Misleading Path",
        "SUBOPTIMAL_PATH": "Suboptimal Path",
        "SHORTEST_PATH": "Optimal Path",
    }

    # Experiment 1: baseline vs Optimal Path
    _plot_total_reward_by_capacity(
        paths=[
            (baseline, conf_dfs["NONE"]),
            ("Optimal Path", conf_dfs["SHORTEST_PATH"]),
        ],
        metric="average_reward_area_under_curve",
        dot_metric="per_seed_aucs",
        error_metric="per_seed_auc_standard_error",
        sample_dot_size=50,
        capsize=5.0,
        title="",
        xlabel="Network Size",
        ylabel="Total Reward",
        output_path=os.path.join(EXP1, "total_reward", "total_reward_pathless_path.pdf"),
        agg="max",
        show_sample_dots=True,
    )
    for mode in ["NONE", "SHORTEST_PATH"]:
        label = mode_to_label[mode]
        _plot_best_avg_reward_curves(
            label=label,
            df=conf_dfs[mode],
            shared_colors=shared_colors,
            output_path=os.path.join(EXP1, "average_reward", f"average_reward_{_slug(label)}.pdf"),
        )
        if mode in sweep_dfs:
            _plot_step_size_sweep(
                paths=[(label, sweep_dfs[mode])],
                ylabel="Total Reward",
                shared_colors=shared_colors,
                output_path=os.path.join(EXP1, "sweeps", f"sweeps_{_slug(label)}.pdf"),
            )
    _plot_externalization_curves(
        pathless_df=conf_dfs["NONE"],
        path_df=conf_dfs["SHORTEST_PATH"],
        pathless_label=baseline,
        path_label="Optimal Path",
        metric="average_reward_area_under_curve",
        dot_metric="per_seed_aucs",
        error_metric="per_seed_auc_standard_error",
        title="Optimal Path",
        xlabel="Network Size",
        ylabel="Total Reward",
        output_path=os.path.join(EXP1, "externalization", "externalization_optimal_path.pdf"),
    )
    _plot_pvals(
        pathless_df=conf_dfs["NONE"],
        path_df=conf_dfs["SHORTEST_PATH"],
        metric="average_reward_area_under_curve",
        dot_metric="per_seed_aucs",
        error_metric="per_seed_auc_standard_error",
        title="",
        xlabel="Network Size",
        ylabel="Total Reward",
        path_label="Optimal Path",
        pathless_label=baseline,
        output_path=os.path.join(EXP1, "pvals", "optimal_path_pvals.pdf"),
        agg="max",
        show_sample_dots=True,
        mask_lower_triangle=args.mask_lower_triangle,
    )

    # Experiment 2: all 6 static settings
    exp2_order = [
        "NONE",
        "RANDOM_PATH",
        "LANDMARKS",
        "MISLEADING_PATH",
        "SUBOPTIMAL_PATH",
        "SHORTEST_PATH",
    ]
    _plot_total_reward_by_capacity(
        paths=[(mode_to_label[m], conf_dfs[m]) for m in exp2_order],
        metric="average_reward_area_under_curve",
        dot_metric="per_seed_aucs",
        error_metric="per_seed_auc_standard_error",
        sample_dot_size=50,
        capsize=5.0,
        title="",
        xlabel="Network Size",
        ylabel="Total Reward",
        output_path=os.path.join(EXP2, "total_reward", "total_reward_all_paths.pdf"),
        agg="max",
        show_sample_dots=True,
    )
    for mode in exp2_order:
        label = mode_to_label[mode]
        _plot_best_avg_reward_curves(
            label=label,
            df=conf_dfs[mode],
            shared_colors=shared_colors,
            output_path=os.path.join(EXP2, "average_reward", f"average_reward_{_slug(label)}.pdf"),
        )
        if mode in sweep_dfs:
            _plot_step_size_sweep(
                paths=[(label, sweep_dfs[mode])],
                ylabel="Total Reward",
                shared_colors=shared_colors,
                output_path=os.path.join(EXP2, "sweeps", f"sweeps_{_slug(label)}.pdf"),
            )
    for mode in ["SHORTEST_PATH", "SUBOPTIMAL_PATH", "MISLEADING_PATH", "RANDOM_PATH", "LANDMARKS"]:
        label = mode_to_label[mode]
        _plot_externalization_curves(
            pathless_df=conf_dfs["NONE"],
            path_df=conf_dfs[mode],
            pathless_label=baseline,
            path_label=label,
            metric="average_reward_area_under_curve",
            dot_metric="per_seed_aucs",
            error_metric="per_seed_auc_standard_error",
            title=label,
            xlabel="Network Size",
            ylabel="Total Reward",
            output_path=os.path.join(EXP2, "externalization", f"externalization_{_slug(label)}.pdf"),
        )
        _plot_pvals(
            pathless_df=conf_dfs["NONE"],
            path_df=conf_dfs[mode],
            metric="average_reward_area_under_curve",
            dot_metric="per_seed_aucs",
            error_metric="per_seed_auc_standard_error",
            title="",
            xlabel="Network Size",
            ylabel="Total Reward",
            path_label=label,
            pathless_label=baseline,
            output_path=os.path.join(EXP2, "pvals", f"{_slug(label)}_pvals.pdf"),
            agg="max",
            show_sample_dots=True,
            mask_lower_triangle=args.mask_lower_triangle,
        )
    _generate_latex_table(
        pathless_df=conf_dfs["NONE"],
        path_experiments=[
            ("Optimal", conf_dfs["SHORTEST_PATH"]),
            ("Suboptimal", conf_dfs["SUBOPTIMAL_PATH"]),
            ("Misleading", conf_dfs["MISLEADING_PATH"]),
            ("Random", conf_dfs["RANDOM_PATH"]),
            ("Landmarks", conf_dfs["LANDMARKS"]),
        ],
        metric="average_reward_area_under_curve",
        error_metric="per_seed_auc_standard_error",
        output_path=os.path.join(EXP2, "tables", "all_paths_table.tex"),
        pathless_label=baseline,
    )


if __name__ == "__main__":
    main()
