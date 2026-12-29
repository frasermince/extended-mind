import argparse
import gc
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

try:
    from plotting_utils.style import (
        AVG_REWARD_STYLE,
        BAR_CAPACITY_STYLE,
        CHART_FAMILIES,
        COLORS,
        EXTERNALIZATION_SHADE_ALPHA,
        EXTERNALIZATION_SHADE_COLOR,
        EXTERNALIZATION_STYLE,
        FULL_RANGE_BAR_STYLE,
        LINES_BY_PATH_STYLE,
        PATH_TYPE_COLORS,
        PVAL_CMAP_COLORS,
        PVAL_HEATMAP_STYLE,
        SWEEP_STYLE,
        apply_paper_style,
        externalizing_row_mask,
        get_path_type_color,
        mark_curve_max,
        outline_externalizing_heatmap_cells,
        save_figure,
        slug,
        sort_numeric_strings,
        strip_axes,
    )
except ImportError:
    from style import (  # type: ignore[no-redef]
        AVG_REWARD_STYLE,
        BAR_CAPACITY_STYLE,
        CHART_FAMILIES,
        COLORS,
        EXTERNALIZATION_SHADE_ALPHA,
        EXTERNALIZATION_SHADE_COLOR,
        EXTERNALIZATION_STYLE,
        FULL_RANGE_BAR_STYLE,
        LINES_BY_PATH_STYLE,
        PATH_TYPE_COLORS,
        PVAL_CMAP_COLORS,
        PVAL_HEATMAP_STYLE,
        SWEEP_STYLE,
        apply_paper_style,
        externalizing_row_mask,
        get_path_type_color,
        mark_curve_max,
        outline_externalizing_heatmap_cells,
        save_figure,
        slug,
        sort_numeric_strings,
        strip_axes,
    )

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

apply_paper_style()

# Grouping column for capacity (edge_dim)
GROUP_COLS = ["edge_dim"]


def _make_label(vals) -> str:
    """Create a capacity label (edge_dim^2) from grouping values."""
    if isinstance(vals, tuple):
        return f"{vals[0] * vals[0]}"
    if hasattr(vals, "__getitem__") and not isinstance(vals, (int, float)):
        return f"{vals['edge_dim'] * vals['edge_dim']}"
    return f"{vals}"


def _process_row(row: Dict) -> Dict:
    """Process a single JSONL record into the DataFrame row format."""
    lr_str = row.get("learning_rate_str", "unknown")
    optimal_path = row.get("optimal_path", False)
    auc_val = row.get("average_reward_area_under_curve")
    try:
        auc_float = float(auc_val) if auc_val is not None else np.nan
    except (TypeError, ValueError):
        auc_float = np.nan
    return {
        "learning_rate_str": lr_str,
        "learning_rate": (float(lr_str) if lr_str not in {"unknown", ""} else np.nan),
        "optimal_path": optimal_path,
        "edge_dim": int(row["edge_dim"]),
        "decay_pixels": (
            int(row["decay_pixels"])
            if "decay_pixels" in row and row["decay_pixels"] is not None
            else None
        ),
        "decay_chance": (
            float(row["decay_chance"])
            if "decay_chance" in row and row["decay_chance"] is not None
            else None
        ),
        "inclusion_pixels": (
            int(row["inclusion_pixels"])
            if "inclusion_pixels" in row and row["inclusion_pixels"] is not None
            else None
        ),
        "average_reward_area_under_curve": auc_float,
        "average_reward_curve": row.get("average_reward_curve", None),
        "average_reward_curve_standard_error": row.get(
            "average_reward_curve_standard_error", None
        ),
        "per_seed_aucs": row.get("per_seed_aucs", None),
        "per_seed_auc_standard_error": row.get("per_seed_auc_standard_error", None),
        "path_mode": row.get("path_mode", None),
        "start_epsilon": row.get("start_epsilon", None),
        "end_epsilon": row.get("end_epsilon", None),
        "exploration_fraction": row.get("exploration_fraction", None),
    }


def load_results(json_path: str) -> pd.DataFrame:
    """Load results JSON or JSONL into a DataFrame."""
    records: List[Dict] = []

    with open(json_path, "r", encoding="utf-8") as f:
        first_char = f.read(1)
        f.seek(0)

        if first_char == "[":
            data: List[Dict] = json.load(f)
            for row in data:
                records.append(_process_row(row))
        else:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(_process_row(json.loads(line)))
                except json.JSONDecodeError:
                    print(f"Warning: Skipping malformed line in {json_path}")
                    continue

    return pd.DataFrame.from_records(records)


def load_results_many(json_paths: List[str]) -> pd.DataFrame:
    """Load multiple JSON/JSONL result files and concatenate into one DataFrame."""
    frames = [load_results(p) for p in json_paths]
    return pd.concat(frames, ignore_index=True)


def _snap_axes_to_ticks(ax: plt.Axes) -> None:
    """Make both axes end exactly on tick positions within data range."""
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()

    xt = ax.get_xticks()
    if xt is not None and len(xt) > 1:
        valid_xt = xt[(xt >= xlim[0] - 1e-9) & (xt <= xlim[1] + 1e-9)]
        if len(valid_xt) >= 2:
            ax.set_xlim(valid_xt[0], valid_xt[-1])

    ax.figure.canvas.draw_idle()

    yt = ax.get_yticks()
    if yt is not None and len(yt) > 1:
        valid_yt_lower = yt[yt >= ylim[0] - 1e-9]
        valid_yt = valid_yt_lower[valid_yt_lower <= ylim[1] + 1e-9]
        ticks_above = yt[yt > ylim[1] + 1e-9]
        if len(ticks_above) > 0 and len(valid_yt) >= 1:
            ax.set_ylim(valid_yt[0], ticks_above[0])
        elif len(valid_yt) >= 2:
            ax.set_ylim(valid_yt[0], valid_yt[-1])


def _build_pair_color_map(
    df_all: pd.DataFrame,
    cmap_name: str = "tab20",
) -> Dict[tuple, str]:
    """Create a stable color map for GROUP_COLS values across plots."""
    pairs_iter = (
        df_all[GROUP_COLS]
        .drop_duplicates()
        .sort_values(GROUP_COLS)  # type: ignore
        .itertuples(index=False, name=None)
    )
    pairs = list(pairs_iter)
    return {pair: COLORS[idx % len(COLORS)] for idx, pair in enumerate(pairs)}


def _plot_step_size_sweep(
    paths: List[Tuple[str, pd.DataFrame]],
    shared_colors: Dict[tuple, str],
    ylabel: str,
    output_path: str,
) -> None:
    """Plot total reward (AUC) across learning rates, one panel per group."""
    metric = "average_reward_area_under_curve"
    for _, df in paths:
        if df.empty:
            return

    st = SWEEP_STYLE
    fig, axes = plt.subplots(1, len(paths), figsize=st["panel_figsize"], squeeze=False)
    pair_to_color = shared_colors

    def _draw_panel(ax, df_filtered: pd.DataFrame, panel_title: str) -> None:
        if df_filtered.empty:
            ax.set_visible(False)
            return

        lr_strs_local = sort_numeric_strings(
            df_filtered["learning_rate_str"].unique().tolist()
        )
        x = np.arange(len(lr_strs_local))
        caps_df = (
            df_filtered[GROUP_COLS].drop_duplicates().sort_values(GROUP_COLS)
        )  # type: ignore

        for config_vals in caps_df.itertuples(index=False, name=None):
            mask = pd.Series(True, index=df_filtered.index)
            for col, val in zip(GROUP_COLS, config_vals):
                mask &= df_filtered[col] == val
            sub = df_filtered[mask]

            sub_map = dict(
                zip(sub["learning_rate_str"].tolist(), sub[metric].tolist())
            )
            y = np.array(
                [sub_map.get(lr, np.nan) for lr in lr_strs_local], dtype=float
            )

            color = pair_to_color[config_vals]
            ax.plot(
                x,
                y,
                marker="o",
                linewidth=st["linewidth"],
                alpha=st["alpha"],
                linestyle="-",
                color=color,
                label=_make_label(config_vals),
            )
            mark_curve_max(ax, x, y, color)

        ax.tick_params(axis="both", which="major", labelsize=st["tick_major_fontsize"])
        ax.tick_params(axis="both", which="minor", labelsize=st["tick_minor_fontsize"])
        ax.set_title(panel_title, fontsize=st["title_fontsize"])
        ax.set_xticks(x)
        ax.set_xticklabels(lr_strs_local, rotation=45, ha="right")
        ax.set_xlabel("Step-size", fontsize=st["label_fontsize"])
        yticks = np.linspace(0, 10000, 5)
        ax.set_yticks(yticks)
        ax.set_ylabel(ylabel, fontsize=st["label_fontsize"])
        ax.set_ylim(0, 10000)
        strip_axes(ax)
        _snap_axes_to_ticks(ax)

    for i, (path_label, df) in enumerate(paths):
        _draw_panel(axes[0, i], df, path_label)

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
                title="Capacity",
                fontsize=st["legend_fontsize"],
                title_fontsize=st["legend_title_fontsize"],
                loc=st["legend_loc"],
                frameon=True,
                framealpha=0.5,
                edgecolor="none",
            )
            legend.get_frame().set_facecolor("white")

    save_figure(fig, output_path, dpi=None, tight_layout=True)


def _plot_best_avg_reward_curves(
    label: str,
    df: pd.DataFrame,
    output_path: str,
) -> None:
    """Plot reward curves by capacity, selecting the learning rate that maximizes
    reward AUC for each capacity group."""
    if df.empty:
        return
    if (
        "average_reward_area_under_curve" not in df.columns
        or "average_reward_curve" not in df.columns
    ):
        return

    st = AVG_REWARD_STYLE
    fig, ax = plt.subplots(figsize=st["figsize"])

    groups = df.groupby(GROUP_COLS, dropna=False)
    x = None
    for i, (group_vals, sub) in enumerate(groups):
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
        best_row = df.loc[idx]

        mean_curve = np.asarray(best_row["average_reward_curve"]).mean(axis=0)
        sem_curve = np.asarray(best_row["average_reward_curve_standard_error"])
        if mean_curve is None:
            continue
        x = np.arange(mean_curve.shape[0], dtype=float) / 100.0
        color = COLORS[i % len(COLORS)]
        ax.plot(
            x,
            mean_curve,
            linestyle="-",
            color=color,
            label=_make_label(group_vals),
        )

        if sem_curve is not None and np.all(np.isfinite(sem_curve)):
            ax.fill_between(
                x,
                mean_curve - sem_curve,
                mean_curve + sem_curve,
                color=color,
                alpha=st["band_alpha"],
                linewidth=0,
            )

    ax.set_title(label, fontsize=st["title_fontsize"])
    ax.set_xlabel("Time Step (x $10^3$)", fontsize=st["label_fontsize"])
    ax.set_ylabel("Average Reward", fontsize=st["label_fontsize"])

    if x is not None:
        x_tick_locations = np.linspace(start=x[0], stop=x[-1], num=5, dtype=int)
        ax.set_xticks(x_tick_locations)
        ax.set_xticklabels(["0", "50", "100", "150", "200"])
        ax.set_xlim(0, x_tick_locations[-1])

    yticks = [0, 0.01, 0.02, 0.03, 0.04, 0.05]
    ax.set_yticks(yticks)
    ax.set_ylim(0, 0.05)
    strip_axes(ax)
    ax.tick_params(axis="both", which="major", labelsize=st["tick_major_fontsize"])
    ax.tick_params(axis="both", which="minor", labelsize=st["tick_minor_fontsize"])

    ax.legend(
        title="Capacity",
        fontsize=st["linear_legend_fontsize"],
        title_fontsize=st["linear_legend_title_fontsize"],
        loc=st["legend_loc"],
        frameon=False,
    )

    save_figure(fig, output_path, dpi=150, tight_layout=False)


def _plot_total_reward_by_capacity(
    paths: List[Tuple[str, pd.DataFrame]],
    metric: str,
    dot_metric: Optional[str],
    error_metric: str,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: str,
    title_suffix: Optional[str] = None,
    agg: str = "max",
    show_error_bars: bool = True,
    capsize: float = 5.0,
    show_sample_dots: bool = True,
    sample_dot_size: float = 18.0,
    sample_dot_alpha: float = 0.75,
    is_nonstationary: bool = True,
) -> None:
    for _, df in paths:
        if df.empty:
            return
    if agg not in {"max", "mean"}:
        raise ValueError("agg must be 'max' or 'mean'")

    def _get(pvt: pd.DataFrame | None, config_key: tuple, value_col: str) -> float:
        if pvt is None or config_key not in pvt.index:
            return float("nan")
        try:
            raw_val = pvt.loc[config_key][value_col]
        except (KeyError, IndexError, TypeError, ValueError):
            return float("nan")
        coerced = pd.to_numeric(pd.Series([raw_val]), errors="coerce").iloc[0]
        return float(coerced) if pd.notna(coerced) else float("nan")

    st = BAR_CAPACITY_STYLE["linear"]
    fig = None
    ax = None
    capacities_per_path = []

    for i, (path_label, df) in enumerate(paths):
        color = get_path_type_color(path_label)
        idx_capacity = df.groupby(GROUP_COLS)[metric].idxmax()
        best_rows_capacity = df.loc[idx_capacity]
        agg_stats = best_rows_capacity.groupby(GROUP_COLS).agg(
            mean=(metric, "mean"),
            sem=(error_metric, "first"),
            count=(metric, "count"),
            max=(metric, "max"),
        )
        agg_stats = agg_stats.reset_index().sort_values(GROUP_COLS)  # type: ignore[call-arg]

        capacities = list(
            agg_stats[GROUP_COLS]
            .drop_duplicates()
            .sort_values(GROUP_COLS)  # type: ignore
            .itertuples(index=False, name=None)
        )
        labels = [_make_label(c) for c in capacities]
        capacities_per_path.append(capacities)

        value_col = "max"
        value_pivot = agg_stats.pivot_table(
            index=GROUP_COLS,
            values=value_col,
            aggfunc="first",
        )
        sem_pivot = (
            agg_stats.pivot_table(
                index=GROUP_COLS,
                values="sem",
                aggfunc="first",
            )
            if show_error_bars
            else None
        )

        y = [_get(value_pivot, c[0], value_col) for c in capacities]
        yerr = (
            [_get(sem_pivot, c[0], "sem") for c in capacities]
            if show_error_bars
            else None
        )

        figsize = st["figsize_pair"] if len(paths) <= 2 else st["figsize_multi"]
        if i == 0:
            fig, ax = plt.subplots(figsize=figsize)

        num_bars = len(paths)
        bar_width = st["bar_width"]
        group_gap = 0.3 * num_bars if num_bars > 2 else 0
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
            return np.array(sub_df.loc[best_idx, dot_metric])

        capacities_for_scatter = capacities_per_path[0] if capacities_per_path else []
        labels = [_make_label(c) for c in capacities_for_scatter]
        x = np.arange(len(capacities_for_scatter)) * (1.0 + group_gap)
        for idx_cap, capacity_val in enumerate(capacities_for_scatter):
            for i, (path_label, df) in enumerate(paths):
                color = get_path_type_color(path_label)
                mask = pd.Series(True, index=df.index)
                cap_tuple = (
                    capacity_val if isinstance(capacity_val, tuple) else (capacity_val,)
                )
                for col, val in zip(GROUP_COLS, cap_tuple):
                    mask &= df[col] == val

                sub = df[mask]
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

    title_with_config = (
        f"{title}\n(Winning config: {title_suffix})" if title_suffix else title
    )

    strip_axes(ax)
    xticks = np.arange(len(labels)) * (1 + group_gap)
    ax.set_xticks(xticks)
    ax.set_xticklabels(labels)
    ax.tick_params(axis="both", which="major", labelsize=st["tick_major_fontsize"])
    ax.tick_params(axis="both", which="minor", labelsize=st["tick_minor_fontsize"])
    ax.set_xlabel(xlabel, fontsize=st["label_fontsize"])

    ymin, ymax = st["ylim"]
    yticks = np.linspace(ymin, ymax, st["num_yticks"])
    ax.set_yticks(yticks)
    ax.set_yticklabels([int(t) for t in yticks])
    ax.set_ylim(ymin, ymax)
    ax.set_ylabel(ylabel, fontsize=st["label_fontsize"])
    if is_nonstationary:
        fig.suptitle(title_with_config, fontsize=st["title_fontsize"], y=1.05)
    else:
        ax.set_title(title_with_config, fontsize=st["title_fontsize"])

    handles, labels_leg = ax.get_legend_handles_labels()
    midpoint = len(labels_leg) // 2 if len(paths) > 2 else len(labels_leg)
    handles1, labels1 = handles[:midpoint], labels_leg[:midpoint]
    if len(paths) > 2:
        handles2, labels2 = handles[midpoint:], labels_leg[midpoint:]

    legend1 = ax.legend(
        handles1,
        labels1,
        loc="upper left",
        fontsize=st["legend_fontsize"],
        title_fontsize=st["legend_title_fontsize"],
        ncols=1,
        bbox_to_anchor=st["legend_bbox_left"],
        frameon=False,
    )
    if len(labels_leg) > 2:
        ax.legend(
            handles2,
            labels2,
            loc="upper left",
            fontsize=st["legend_fontsize"],
            title_fontsize=st["legend_title_fontsize"],
            ncols=1,
            bbox_to_anchor=st["legend_bbox_right"],
            frameon=False,
        )
    ax.add_artist(legend1)

    save_figure(fig, output_path, dpi=150, tight_layout=True)


def _plot_total_reward_bars_full_range(
    paths: List[Tuple[str, pd.DataFrame]],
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
    show_sample_dots: bool = True,
    sample_dot_size: float = 12.0,
    sample_dot_alpha: float = 0.75,
) -> None:
    """Bar chart over the full capacity range on a continuous edge_dim x-axis."""
    if not paths:
        return
    for _, df in paths:
        if df.empty:
            return
    if agg not in {"max", "mean"}:
        raise ValueError("agg must be 'max' or 'mean'")

    st = FULL_RANGE_BAR_STYLE
    n_paths = len(paths)
    bar_width = 0.8 / n_paths

    fig, ax = plt.subplots(figsize=st["figsize"])
    x_per_path: List[np.ndarray] = []

    for i, (path_label, df) in enumerate(paths):
        color = get_path_type_color(path_label)
        idx_capacity = df.groupby(GROUP_COLS)[metric].idxmax()
        best_rows = df.loc[idx_capacity]
        agg_stats = (
            best_rows.groupby(GROUP_COLS)
            .agg(
                mean=(metric, "mean"),
                sem=(error_metric, "first"),
                max_val=(metric, "max"),
            )
            .reset_index()
            .sort_values(GROUP_COLS)
        )

        x = agg_stats["edge_dim"].values.astype(float)
        y = agg_stats["max_val"].values if agg == "max" else agg_stats["mean"].values
        yerr = agg_stats["sem"].values if show_error_bars else None

        offset = (i - (n_paths - 1) / 2) * bar_width
        ax.bar(
            x + offset,
            y,
            width=bar_width,
            color=color,
            label=path_label,
            yerr=yerr,
            capsize=capsize if show_error_bars else 0.0,
        )
        x_per_path.append(x)

    if show_sample_dots and dot_metric is not None:

        def _best_lr_seed_values(sub_df: pd.DataFrame) -> Optional[np.ndarray]:
            if sub_df.empty:
                return None
            best_idx = sub_df[metric].idxmax()
            return np.array(sub_df.loc[best_idx, dot_metric])

        for i, (path_label, df) in enumerate(paths):
            color = get_path_type_color(path_label)
            offset = (i - (n_paths - 1) / 2) * bar_width
            for edge_dim_val in x_per_path[i]:
                sub = df[df["edge_dim"] == int(edge_dim_val)]
                vals = _best_lr_seed_values(sub)
                if vals is None or vals.size == 0:
                    continue
                xs = [edge_dim_val + offset] * vals.size
                ax.scatter(
                    xs,
                    vals,
                    s=sample_dot_size,
                    color=color,
                    edgecolors="white",
                    linewidths=0.4,
                    alpha=sample_dot_alpha,
                    zorder=1,
                )

    all_edge_dims = np.unique(np.concatenate(x_per_path)) if x_per_path else np.array([])
    ax.set_xticks(all_edge_dims)
    ax.set_xticklabels(
        [str(int(d**2)) for d in all_edge_dims], rotation=45, ha="right"
    )
    if all_edge_dims.size:
        ax.set_xlim(all_edge_dims.min() - 0.5, all_edge_dims.max() + 0.5)

    ax.set_xlabel(xlabel, fontsize=st["label_fontsize"])
    ax.set_ylabel(ylabel, fontsize=st["label_fontsize"])
    if title:
        ax.set_title(title, fontsize=st["title_fontsize"])
    ax.tick_params(axis="both", which="major", labelsize=st["tick_major_fontsize"])

    ymin, ymax = st["ylim"]
    yticks = np.linspace(ymin, ymax, st["num_yticks"])
    ax.set_yticks(yticks)
    ax.set_yticklabels([int(t) for t in yticks])
    ax.set_ylim(ymin, ymax)
    strip_axes(ax)

    legend = ax.legend(
        fontsize=st["legend_fontsize"],
        title_fontsize=st["legend_title_fontsize"],
        loc=st["legend_loc"],
        frameon=True,
        framealpha=0.5,
    )
    legend.get_frame().set_facecolor("white")

    save_figure(fig, output_path, dpi=150, tight_layout=True)


def _plot_total_reward_lines_by_path_type(
    paths: List[Tuple[str, pd.DataFrame]],
    metric: str,
    error_metric: str,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: str,
    agg: str = "max",
    show_error_bars: bool = True,
) -> None:
    """Line chart with one line per path type, x = capacity, y = performance."""
    if not paths:
        return

    st = LINES_BY_PATH_STYLE
    fig, ax = plt.subplots(figsize=st["figsize"])

    for path_label, df in paths:
        if df.empty:
            continue
        idx_capacity = df.groupby(GROUP_COLS)[metric].idxmax()
        best_rows = df.loc[idx_capacity]
        agg_stats = (
            best_rows.groupby(GROUP_COLS)
            .agg(
                mean=(metric, "mean"),
                sem=(error_metric, "first"),
                max_val=(metric, "max"),
            )
            .reset_index()
            .sort_values(GROUP_COLS)
        )

        x = agg_stats["edge_dim"].values.astype(float)
        y = agg_stats["max_val"].values if agg == "max" else agg_stats["mean"].values
        yerr = agg_stats["sem"].values

        color = get_path_type_color(path_label)
        ax.plot(
            x,
            y,
            marker="o",
            linewidth=st["linewidth"],
            color=color,
            label=path_label,
        )
        if show_error_bars and yerr is not None and np.all(np.isfinite(yerr)):
            ax.fill_between(
                x,
                y - yerr,
                y + yerr,
                color=color,
                alpha=st["band_alpha"],
                linewidth=0,
            )

    for _, df in paths:
        if not df.empty:
            tick_edge_dims = np.arange(0, 25, 4)
            ax.set_xticks(tick_edge_dims)
            ax.set_xticklabels([str(int(d**2)) for d in tick_edge_dims])
            ax.set_xlim(0, 24)
            break

    ax.set_xlabel(xlabel, fontsize=st["label_fontsize"])
    ax.set_ylabel(ylabel, fontsize=st["label_fontsize"])
    if title:
        ax.set_title(title, fontsize=st["title_fontsize"])
    ax.tick_params(axis="both", which="major", labelsize=st["tick_major_fontsize"])
    ymin, ymax = st["ylim"]
    yticks = np.linspace(ymin, ymax, st["num_yticks"])
    ax.set_yticks(yticks)
    ax.set_yticklabels([int(t) for t in yticks])
    ax.set_ylim(ymin, ymax)
    strip_axes(ax)

    legend = ax.legend(
        fontsize=st["legend_fontsize"],
        title_fontsize=st["legend_title_fontsize"],
        loc=st["legend_loc"],
        frameon=True,
        framealpha=0.5,
        edgecolor="none",
    )
    legend.get_frame().set_facecolor("white")

    save_figure(fig, output_path, dpi=150, tight_layout=True)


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
    agg: str = "max",
) -> None:
    """Plot artifactual vs artifactless mean performance curves with the
    same-capacity significant externalization region shaded between them."""
    if pathless_df.empty or path_df.empty:
        return

    def _aggregate(df: pd.DataFrame) -> pd.DataFrame:
        idx = df.groupby(GROUP_COLS)[metric].idxmax()
        best_rows = df.loc[idx]
        return (
            best_rows.groupby(GROUP_COLS)
            .agg(
                mean=(metric, "mean"),
                sem=(error_metric, "first"),
                max_val=(metric, "max"),
            )
            .reset_index()
            .sort_values(GROUP_COLS)
        )

    pathless_stats = _aggregate(pathless_df)
    path_stats = _aggregate(path_df)

    common = sorted(
        set(pathless_stats["edge_dim"]).intersection(set(path_stats["edge_dim"]))
    )
    pathless_stats = (
        pathless_stats[pathless_stats["edge_dim"].isin(common)]
        .sort_values("edge_dim")
        .reset_index(drop=True)
    )
    path_stats = (
        path_stats[path_stats["edge_dim"].isin(common)]
        .sort_values("edge_dim")
        .reset_index(drop=True)
    )

    x = np.array(common, dtype=float)
    y_pathless = (
        pathless_stats["max_val"].values
        if agg == "max"
        else pathless_stats["mean"].values
    )
    y_path = (
        path_stats["max_val"].values
        if agg == "max"
        else path_stats["mean"].values
    )

    def _best_lr_seed_values(df: pd.DataFrame, edge_dim: int) -> Optional[np.ndarray]:
        sub = df[df["edge_dim"] == edge_dim]
        if sub.empty:
            return None
        best_idx = sub[metric].idxmax()
        return np.array(sub.loc[best_idx, dot_metric])

    n = len(common)
    same_cap_sig = np.zeros(n, dtype=bool)
    print(
        f"[curves] {path_label} vs {pathless_label} same-cap p-values "
        f"(cap, edge_dim, p_raw, p_rounded, sig):"
    )
    for i, ed in enumerate(common):
        data_path = _best_lr_seed_values(path_df, ed)
        data_pathless = _best_lr_seed_values(pathless_df, ed)
        if data_path is None or data_pathless is None:
            print(f"  cap={int(ed**2):>4}  edge_dim={ed:>2}  (missing data)")
            continue
        _, p_val = stats.ttest_ind(
            data_pathless, data_path, equal_var=True, alternative="less"
        )
        p_raw = float(p_val)
        p_rounded = round(p_raw, 2)
        same_cap_sig[i] = p_rounded <= 0.05
        print(
            f"  cap={int(ed**2):>4}  edge_dim={ed:>2}  "
            f"p_raw={p_raw:.6f}  p_rounded={p_rounded:.2f}  "
            f"sig={same_cap_sig[i]}"
        )

    st = EXTERNALIZATION_STYLE["linear"]
    fig, ax = plt.subplots(figsize=st["figsize"])

    pathless_color = get_path_type_color(pathless_label)
    path_color = get_path_type_color(path_label)

    ax.fill_between(
        x,
        y_pathless,
        y_path,
        where=same_cap_sig,
        color=EXTERNALIZATION_SHADE_COLOR,
        alpha=EXTERNALIZATION_SHADE_ALPHA,
        linewidth=0,
        label="Externalizes\nMemory",
    )

    ax.plot(
        x,
        y_pathless,
        marker="o",
        linewidth=st["linewidth"],
        color=pathless_color,
        label=pathless_label,
    )
    ax.plot(
        x,
        y_path,
        marker="o",
        linewidth=st["linewidth"],
        color=path_color,
        label=path_label,
    )

    tick_edge_dims = np.arange(0, 25, 4)
    ax.set_xticks(tick_edge_dims)
    ax.set_xticklabels([str(int(d**2)) for d in tick_edge_dims])
    ax.set_xlim(0, 24)

    ax.set_xlabel(xlabel, fontsize=st["label_fontsize"])
    ax.set_ylabel(ylabel, fontsize=st["label_fontsize"])
    if title:
        ax.set_title(title, fontsize=st["title_fontsize"])
    ax.tick_params(axis="both", which="major", labelsize=st["tick_major_fontsize"])

    ymin, ymax = st["ylim"]
    yticks = np.linspace(ymin, ymax, st["num_yticks"])
    ax.set_yticks(yticks)
    ax.set_yticklabels([int(t) for t in yticks])
    ax.set_ylim(ymin, ymax)
    strip_axes(ax)

    ax.legend(
        fontsize=st["legend_fontsize"],
        loc=st["legend_loc"],
        frameon=False,
    )

    save_figure(fig, output_path, dpi=150, tight_layout=True)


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
    pathless_label: str = "No Path",
    pathless_color: str = "#d62728",
    path_color: str = "#1f77b4",
    show_sample_dots: bool = True,
    sample_dot_size: float = 18.0,
    sample_dot_alpha: float = 0.75,
    mask_lower_triangle: bool = False,
) -> None:
    pathless_df = pathless_df.copy()
    pathless_df["edge_dim"] = pathless_df["edge_dim"] ** 2
    path_df = path_df.copy()
    path_df["edge_dim"] = path_df["edge_dim"] ** 2

    capacities = sorted(int(c) for c in pathless_df["edge_dim"].unique())

    def _best_lr_seed_values(sub_df: pd.DataFrame) -> Optional[np.ndarray]:
        if sub_df.empty:
            return None
        best_idx = sub_df[metric].idxmax()
        return np.array(sub_df.loc[best_idx, dot_metric])

    p_values: Dict[str, Dict[str, float]] = {}
    for cap_i in capacities:
        size_i = str(cap_i)
        data_i = _best_lr_seed_values(pathless_df[pathless_df["edge_dim"] == cap_i])
        p_values[size_i] = {}
        for cap_j in capacities:
            size_j = str(cap_j)
            data_j = _best_lr_seed_values(path_df[path_df["edge_dim"] == cap_j])
            _, p_value = stats.ttest_ind(
                data_i, data_j, equal_var=True, alternative="less"
            )
            p_values[size_i][size_j] = p_value

    p_values_df = pd.DataFrame(p_values)
    print(p_values_df)

    n_caps = len(capacities)
    if n_caps > 8:
        st = PVAL_HEATMAP_STYLE["linear_large"]
        fig_w = max(6.0, 0.6 * n_caps)
        fig_h = max(8.0, 0.6 * n_caps + 4)
    else:
        st = PVAL_HEATMAP_STYLE["linear_small"]
        fig_w, fig_h = st["figsize"]

    fig = plt.figure(figsize=(fig_w, fig_h))
    custom_cmap = ListedColormap(PVAL_CMAP_COLORS)

    mask = None
    if mask_lower_triangle:
        mask = np.zeros_like(p_values_df.values, dtype=bool)
        size_labels = list(p_values_df.index)
        for i, si in enumerate(size_labels):
            for j, sj in enumerate(size_labels):
                if int(si) > int(sj):
                    mask[i, j] = True

    color_matrix = (np.round(p_values_df, 2) <= 0.05).astype(int)
    ax = sns.heatmap(
        color_matrix,
        mask=mask,
        annot=p_values_df,
        fmt=".2f",
        cmap=custom_cmap,
        square=True,
        linewidths=0.1,
        cbar=False,
        annot_kws={"size": st["annot_fontsize"]},
    )
    ax.tick_params(axis="both", labelsize=st["tick_fontsize"])

    sig = np.round(p_values_df.values, 2) <= 0.05
    if not mask_lower_triangle:
        outline_externalizing_heatmap_cells(ax, sig)

    plt.gca().grid(False)

    legend_elements = [
        Patch(facecolor="green", label="$p \\leq 0.05$ (significant)"),
        Patch(facecolor="gray", label="$p > 0.05$ (not significant)"),
    ]
    plt.legend(
        handles=legend_elements,
        loc=st["legend_loc"],
        bbox_to_anchor=st["legend_bbox"],
        ncol=st["legend_ncol"],
        fontsize=st["legend_fontsize"],
    )

    ax.set_title(
        f"P-values for the Null Hypothesis\n"
        f"{pathless_label} $\\geq$ {path_label}",
        fontsize=st["title_fontsize"],
        pad=st["title_pad"],
    )
    plt.xlabel(f"Capacity ({pathless_label})", fontsize=st["label_fontsize"])
    plt.ylabel(f"Capacity ({path_label})", fontsize=st["label_fontsize"])

    save_figure(fig, output_path, dpi=150, tight_layout=False)


def _externalizing_edge_dims(
    pathless_df: pd.DataFrame,
    path_df: pd.DataFrame,
    metric: str,
    dot_metric: str,
) -> set[int]:
    """Return the set of edge_dims that pass the externalization verdict (C1 and C2)."""
    edge_dims = sorted(int(d) for d in pathless_df["edge_dim"].unique())

    def _best_seeds(df: pd.DataFrame, ed: int) -> Optional[np.ndarray]:
        sub = df[df["edge_dim"] == ed]
        if sub.empty:
            return None
        best_idx = sub[metric].idxmax()
        return np.array(sub.loc[best_idx, dot_metric])

    n = len(edge_dims)
    sig = np.zeros((n, n), dtype=bool)
    for r, ed_p in enumerate(edge_dims):
        data_p = _best_seeds(path_df, ed_p)
        for c, ed_n in enumerate(edge_dims):
            data_n = _best_seeds(pathless_df, ed_n)
            if data_p is None or data_n is None:
                continue
            _, p_val = stats.ttest_ind(data_n, data_p, equal_var=True, alternative="less")
            sig[r, c] = round(float(p_val), 2) <= 0.05

    passing_mask = externalizing_row_mask(sig)
    return {ed for ed, ok in zip(edge_dims, passing_mask) if ok}


def _generate_latex_full_table(
    pathless_df: pd.DataFrame,
    path_experiments: list,
    metric: str,
    dot_metric: str,
    error_metric: str,
    output_path: str,
    decimal_places: int = 2,
    pathless_label: str = "Artifactless",
    cols_per_panel: int = 6,
) -> None:
    """Generate the 24-capacity multi-panel LaTeX table (Table 1 in NeurIPS draft),
    bolding cells that satisfy the externalization verdict."""
    edge_dims = sorted(int(d) for d in pathless_df["edge_dim"].unique())

    def _best_map(df: pd.DataFrame) -> Dict[int, Tuple[float, float]]:
        idx = df.groupby(["edge_dim"])[metric].idxmax()
        best = df.loc[idx]
        return {
            int(r["edge_dim"]): (float(r[metric]), float(r[error_metric]))
            for _, r in best.iterrows()
        }

    all_rows: List[Tuple[str, Dict[int, Tuple[float, float]], set[int]]] = [
        (pathless_label, _best_map(pathless_df), set())
    ]
    for label, df in path_experiments:
        passing = _externalizing_edge_dims(pathless_df, df, metric, dot_metric)
        all_rows.append((label, _best_map(df), passing))

    panels = [
        edge_dims[i : i + cols_per_panel]
        for i in range(0, len(edge_dims), cols_per_panel)
    ]
    blocks = []
    for panel_dims in panels:
        num_cols = len(panel_dims)
        col_format = "l" + "c" * num_cols
        header_row = " & ".join([f"\\textbf{{{ed**2}}}" for ed in panel_dims])
        lines = [
            f"\\begin{{tabular}}{{{col_format}}}",
            "\\toprule",
            f"\\textbf{{Setting}} & \\multicolumn{{{num_cols}}}{{c}}{{\\textbf{{Capacity}}}} \\\\",
            f"\\cmidrule(lr){{2-{num_cols + 1}}}",
            f" & {header_row} \\\\",
            "\\midrule",
        ]
        for label, data_map, passing in all_rows:
            cells = [label]
            for ed in panel_dims:
                if ed in data_map:
                    m, s = data_map[ed]
                    if ed in passing:
                        cells.append(
                            f"\\textbf{{{m:.{decimal_places}f} $\\pm$ {s:.{decimal_places}f}}}"
                        )
                    else:
                        cells.append(
                            f"${m:.{decimal_places}f} \\pm {s:.{decimal_places}f}$"
                        )
                else:
                    cells.append("N/A")
            lines.append(" & ".join(cells) + " \\\\")
        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
        blocks.append("\n".join(lines))

    latex_doc = (
        "\\documentclass{article}\n"
        "\\usepackage[paperwidth=30cm,paperheight=24cm,margin=5mm]{geometry}\n"
        "\\usepackage{booktabs}\n"
        "\\usepackage{amsmath}\n"
        "\\usepackage{amssymb}\n"
        "\\usepackage[T1]{fontenc}\n"
        "\\pagestyle{empty}\n\n"
        "\\begin{document}\n"
        "\\centering\n"
        + "\n\\vspace{4mm}\n\n".join(blocks)
        + "\n\\end{document}\n"
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(latex_doc)
    print(f"Successfully wrote full LaTeX table to: {output_path}")


def _generate_latex_pvals_table(
    pathless_df: pd.DataFrame,
    path_experiments: list,
    metric: str,
    dot_metric: Optional[str],
    error_metric: str,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: str,
    decimal_places: int = 2,
    pathless_label: str = "No Path",
) -> None:
    """Generate a LaTeX table of performance (Mean +- SEM) across subset capacities."""
    pathless_idx = pathless_df.groupby(["edge_dim", "optimal_path"])[metric].idxmax()
    pathless_best_rows = pathless_df.loc[pathless_idx]
    pathless_agg_results = (
        pathless_best_rows.groupby(["edge_dim", "optimal_path"])
        .agg(
            mean=(metric, "mean"),
            sem=(error_metric, "first"),
        )
        .reset_index()
        .sort_values(["edge_dim"])
    )

    edge_dims = sorted(pathless_agg_results["edge_dim"].unique())
    formatted_data = {}
    row_labels = [pathless_label]

    for edge_dim in edge_dims:
        no_path = pathless_agg_results[pathless_agg_results["edge_dim"] == edge_dim]
        if not no_path.empty:
            mean_np = no_path["mean"].iloc[0]
            sem_np = no_path["sem"].iloc[0]
            formatted_data[edge_dim, pathless_label] = (
                f"${mean_np:.{decimal_places}f} \\pm {sem_np:.{decimal_places}f}$"
            )
        else:
            formatted_data[edge_dim, pathless_label] = "N/A"

    for path_label, path_df in path_experiments:
        row_labels.append(path_label)
        path_idx = path_df.groupby(["edge_dim", "optimal_path"])[metric].idxmax()
        path_best_rows = path_df.loc[path_idx]
        path_agg_results = (
            path_best_rows.groupby(["edge_dim", "optimal_path"])
            .agg(
                mean=(metric, "mean"),
                sem=(error_metric, "first"),
            )
            .reset_index()
            .sort_values(["edge_dim"])
        )

        for edge_dim in edge_dims:
            path = path_agg_results[path_agg_results["edge_dim"] == edge_dim]
            if not path.empty:
                mean_p = path["mean"].iloc[0]
                sem_p = path["sem"].iloc[0]
                formatted_data[edge_dim, path_label] = (
                    f"${mean_p:.{decimal_places}f} \\pm {sem_p:.{decimal_places}f}$"
                )
            else:
                formatted_data[edge_dim, path_label] = "N/A"

    def make_tabular(edge_dims, formatted_data, row_labels):
        if not edge_dims:
            return ""
        num_cols = len(edge_dims)
        col_format = "l" + "c" * num_cols
        header_row = " & ".join([f"\\textbf{{{ed**2}}}" for ed in edge_dims])
        tabular = f"""\\begin{{center}}
\\begin{{tabular}}{{{col_format}}}
\\toprule
\\textbf{{Setting}} & \\multicolumn{{{num_cols}}}{{c}}{{\\textbf{{Capacity}}}} \\\\
\\cmidrule(lr){{2-{num_cols + 1}}}
 & {header_row} \\\\
\\midrule
        """
        for status in row_labels:
            row_values = [status]
            for edge_dim in edge_dims:
                row_values.append(formatted_data.get((edge_dim, status), "N/A"))
            tabular += " & ".join(row_values) + " \\\\\n"
        tabular += "\\bottomrule\n\\end{tabular}\n\\end{center}"
        return tabular

    tabular_content = make_tabular(edge_dims, formatted_data, row_labels)
    paper_height = 3 + len(row_labels)

    latex_document = f"""\\documentclass{{article}}
\\usepackage[paperwidth=30cm,paperheight={paper_height}cm,margin=3mm]{{geometry}}
\\usepackage{{booktabs}}
\\usepackage{{amsmath}}
\\usepackage{{amssymb}}
\\usepackage[T1]{{fontenc}}
\\pagestyle{{empty}}

\\begin{{document}}
\\large

{tabular_content}

\\end{{document}}"""

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(latex_document)
    print(f"Successfully wrote LaTeX table to: {output_path}")
    print("To compile to PDF, use: pdflatex " + output_path)
    print("Then crop with: pdfcrop " + output_path.replace(".tex", ".pdf"))


_CHART_SUBDIRS = {
    "total_reward": "total_reward",
    "sweeps": "sweeps",
    "avg_reward": "average_reward",
    "pvals": "pvals",
    "tables": "tables",
    "externalization": "externalization",
}


def _exp_path(root: str, experiment: str, chart_type: str, name: str) -> str:
    return os.path.join(root, experiment, _CHART_SUBDIRS[chart_type], name)


def _resolve_linear_file(directory: str, path_mode: str, suffixes: List[str]) -> str:
    """Find a JSONL file for `path_mode` in `directory` matching any candidate suffix."""
    dir_name = os.path.basename(os.path.normpath(directory))
    candidates = []
    for suffix in suffixes:
        candidates.append(
            os.path.join(directory, f"{dir_name}_path_mode_{path_mode}_{suffix}")
        )
        candidates.append(os.path.join(directory, f"path_mode_{path_mode}_{suffix}"))
        candidates.append(os.path.join(directory, f"{path_mode}_{suffix}"))
    for path in candidates:
        if os.path.exists(path):
            return path
    if os.path.isdir(directory):
        for fname in sorted(os.listdir(directory)):
            if f"path_mode_{path_mode}_" in fname and any(
                fname.endswith(s) for s in suffixes
            ):
                return os.path.join(directory, fname)
    raise FileNotFoundError(
        f"Could not find file for path_mode={path_mode} in {directory} (suffixes={suffixes})"
    )


def all_edge_dims_main(
    confirmation_dir: str = "data/processed/linear_confirmation",
    selection_dirs: Optional[List[str]] = None,
    output_dir: str = "linear_plots_final",
    baseline_label: str = "Artifactless",
    mask_lower_triangle: bool = False,
    only: Optional[List[str]] = None,
):
    selected = set(only) if only else set(CHART_FAMILIES)
    need_conf = bool(selected - {"sweeps"})
    need_sweeps = "sweeps" in selected

    root = output_dir
    EXP1 = "experiment_1"
    EXP2 = "experiment_2"
    EXP3 = "experiment_3"

    if selection_dirs is None:
        selection_dirs = [
            "data/processed/linear_selection_even",
            "data/processed/linear_selection_odd",
        ]

    def _conf_file(path_mode: str) -> str:
        return _resolve_linear_file(
            confirmation_dir,
            path_mode,
            ["confirmation.jsonl", "aggregation_progress.jsonl"],
        )

    def _selection_files(path_mode: str) -> List[str]:
        return [
            _resolve_linear_file(
                sel_dir,
                path_mode,
                ["selection.jsonl", "aggregation_progress.jsonl"],
            )
            for sel_dir in selection_dirs
        ]

    SUBSET_EDGE_DIMS = [4, 8, 16, 20, 24]

    def _filter_dims(df: pd.DataFrame) -> pd.DataFrame:
        return df[df["edge_dim"].isin(SUBSET_EDGE_DIMS)]

    # ==================================================================
    # Phase 1 — full-range charts (confirmation data across all 24 capacities).
    # ==================================================================
    no_path_sub = optimal_path_sub = suboptimal_path_sub = None
    misleading_path_sub = random_path_sub = landmarks_sub = visited_cells_sub = None

    if need_conf:
        no_path_df = load_results(_conf_file("NONE"))
        optimal_path_df = load_results(_conf_file("SHORTEST_PATH"))
        suboptimal_path_df = load_results(_conf_file("SUBOPTIMAL_PATH"))
        misleading_path_df = load_results(_conf_file("MISLEADING_PATH"))
        random_path_df = load_results(_conf_file("RANDOM_PATH"))
        landmarks_df = load_results(_conf_file("LANDMARKS"))
        visited_cells_df = load_results(_conf_file("VISITED_CELLS"))

        exp2_full_bar_pairs = [
            ("Optimal Path", optimal_path_df),
            ("Suboptimal Path", suboptimal_path_df),
            ("Misleading Path", misleading_path_df),
            ("Random Path", random_path_df),
            ("Landmarks", landmarks_df),
        ]

        if "total_reward" in selected:
            _plot_total_reward_bars_full_range(
                paths=[(baseline_label, no_path_df), ("Optimal Path", optimal_path_df)],
                metric="average_reward_area_under_curve",
                dot_metric="per_seed_aucs",
                error_metric="per_seed_auc_standard_error",
                title="",
                xlabel="Capacity",
                ylabel="Total Reward",
                output_path=_exp_path(
                    root, EXP1, "total_reward", "total_reward_pathless_path_full"
                ),
                agg="max",
                show_sample_dots=True,
            )
            _plot_total_reward_lines_by_path_type(
                paths=[
                    (baseline_label, no_path_df),
                    ("Random Path", random_path_df),
                    ("Landmarks", landmarks_df),
                    ("Misleading Path", misleading_path_df),
                    ("Suboptimal Path", suboptimal_path_df),
                    ("Optimal Path", optimal_path_df),
                ],
                metric="average_reward_area_under_curve",
                error_metric="per_seed_auc_standard_error",
                title="",
                xlabel="Capacity",
                ylabel="Total Reward",
                output_path=_exp_path(
                    root, EXP2, "total_reward", "total_reward_lines_by_path_type"
                ),
                agg="max",
                show_error_bars=True,
            )
            for path_label, path_variant_df in exp2_full_bar_pairs:
                _plot_total_reward_bars_full_range(
                    paths=[(baseline_label, no_path_df), (path_label, path_variant_df)],
                    metric="average_reward_area_under_curve",
                    dot_metric="per_seed_aucs",
                    error_metric="per_seed_auc_standard_error",
                    title="",
                    xlabel="Capacity",
                    ylabel="Total Reward",
                    output_path=_exp_path(
                        root,
                        EXP2,
                        "total_reward",
                        f"total_reward_{slug(path_label)}_full",
                    ),
                    agg="max",
                    show_sample_dots=True,
                )
            _plot_total_reward_bars_full_range(
                paths=[(baseline_label, no_path_df), ("Dynamic", visited_cells_df)],
                metric="average_reward_area_under_curve",
                dot_metric="per_seed_aucs",
                error_metric="per_seed_auc_standard_error",
                title="",
                xlabel="Capacity",
                ylabel="Total Reward",
                output_path=_exp_path(
                    root, EXP3, "total_reward", "total_reward_dynamic_full"
                ),
                agg="max",
                show_sample_dots=True,
            )
            _plot_total_reward_lines_by_path_type(
                paths=[("Dynamic", visited_cells_df)],
                metric="average_reward_area_under_curve",
                error_metric="per_seed_auc_standard_error",
                title="",
                xlabel="Capacity",
                ylabel="Total Reward",
                output_path=_exp_path(
                    root, EXP3, "total_reward", "total_reward_lines_visited_cells"
                ),
                agg="max",
                show_error_bars=True,
            )

        if "externalization" in selected:
            _plot_externalization_curves(
                pathless_df=no_path_df,
                path_df=optimal_path_df,
                pathless_label=baseline_label,
                path_label="Optimal Path",
                metric="average_reward_area_under_curve",
                dot_metric="per_seed_aucs",
                error_metric="per_seed_auc_standard_error",
                title="Optimal Path",
                xlabel="Capacity",
                ylabel="Total Reward",
                output_path=_exp_path(
                    root, EXP1, "externalization", "externalization_optimal_path"
                ),
                agg="max",
            )
            for path_label, path_variant_df in exp2_full_bar_pairs:
                _plot_externalization_curves(
                    pathless_df=no_path_df,
                    path_df=path_variant_df,
                    pathless_label=baseline_label,
                    path_label=path_label,
                    metric="average_reward_area_under_curve",
                    dot_metric="per_seed_aucs",
                    error_metric="per_seed_auc_standard_error",
                    title=path_label,
                    xlabel="Capacity",
                    ylabel="Total Reward",
                    output_path=_exp_path(
                        root,
                        EXP2,
                        "externalization",
                        f"externalization_{slug(path_label)}",
                    ),
                    agg="max",
                )
            _plot_externalization_curves(
                pathless_df=no_path_df,
                path_df=visited_cells_df,
                pathless_label=baseline_label,
                path_label="Dynamic",
                metric="average_reward_area_under_curve",
                dot_metric="per_seed_aucs",
                error_metric="per_seed_auc_standard_error",
                title="Dynamic",
                xlabel="Capacity",
                ylabel="Total Reward",
                output_path=_exp_path(
                    root, EXP3, "externalization", "externalization_dynamic"
                ),
                agg="max",
            )

        if "tables" in selected:
            _generate_latex_full_table(
                pathless_df=no_path_df,
                path_experiments=[
                    ("Optimal", optimal_path_df),
                    ("Suboptimal", suboptimal_path_df),
                    ("Misleading", misleading_path_df),
                    ("Random", random_path_df),
                    ("Landmarks", landmarks_df),
                    ("Dynamic", visited_cells_df),
                ],
                metric="average_reward_area_under_curve",
                dot_metric="per_seed_aucs",
                error_metric="per_seed_auc_standard_error",
                output_path=_exp_path(root, EXP2, "tables", "all_paths_table_full.tex"),
                pathless_label=baseline_label,
            )

        if "pvals" in selected:
            _plot_pvals(
                pathless_df=no_path_df,
                path_df=optimal_path_df,
                metric="average_reward_area_under_curve",
                dot_metric="per_seed_aucs",
                error_metric="per_seed_auc_standard_error",
                title="",
                xlabel="Capacity",
                ylabel="Total Reward",
                path_label="Optimal Path",
                pathless_label=baseline_label,
                output_path=_exp_path(root, EXP1, "pvals", "optimal_path_pvals_full"),
                agg="max",
                show_sample_dots=True,
                mask_lower_triangle=mask_lower_triangle,
            )
            for path_label, path_variant_df in exp2_full_bar_pairs:
                _plot_pvals(
                    pathless_df=no_path_df,
                    path_df=path_variant_df,
                    metric="average_reward_area_under_curve",
                    dot_metric="per_seed_aucs",
                    error_metric="per_seed_auc_standard_error",
                    title="",
                    xlabel="Capacity",
                    ylabel="Total Reward",
                    path_label=path_label,
                    pathless_label=baseline_label,
                    output_path=_exp_path(
                        root, EXP2, "pvals", f"{slug(path_label)}_pvals_full"
                    ),
                    agg="max",
                    show_sample_dots=True,
                    mask_lower_triangle=mask_lower_triangle,
                )
            _plot_pvals(
                pathless_df=no_path_df,
                path_df=visited_cells_df,
                metric="average_reward_area_under_curve",
                dot_metric="per_seed_aucs",
                error_metric="per_seed_auc_standard_error",
                title="",
                xlabel="Capacity",
                ylabel="Total Reward",
                path_label="Dynamic Path",
                pathless_label=baseline_label,
                output_path=_exp_path(root, EXP3, "pvals", "dynamic_path_pvals_full"),
                agg="max",
                show_sample_dots=True,
                mask_lower_triangle=mask_lower_triangle,
            )

        no_path_sub = _filter_dims(no_path_df)
        optimal_path_sub = _filter_dims(optimal_path_df)
        suboptimal_path_sub = _filter_dims(suboptimal_path_df)
        misleading_path_sub = _filter_dims(misleading_path_df)
        random_path_sub = _filter_dims(random_path_df)
        landmarks_sub = _filter_dims(landmarks_df)
        visited_cells_sub = _filter_dims(visited_cells_df)

        del (
            no_path_df,
            optimal_path_df,
            suboptimal_path_df,
            misleading_path_df,
            random_path_df,
            landmarks_df,
            visited_cells_df,
            exp2_full_bar_pairs,
        )
        gc.collect()

    # ==================================================================
    # Phase 2 — selection-phase sweep data (loaded only if `sweeps` requested).
    # ==================================================================
    sweep_variants_by_label: Dict[str, List[Tuple[str, pd.DataFrame]]] = {}
    no_path_sweep_sub = None
    if need_sweeps:
        no_path_sweep_sub = _filter_dims(load_results_many(_selection_files("NONE")))
        optimal_path_sweep_sub = _filter_dims(
            load_results_many(_selection_files("SHORTEST_PATH"))
        )
        suboptimal_path_sweep_sub = _filter_dims(
            load_results_many(_selection_files("SUBOPTIMAL_PATH"))
        )
        misleading_path_sweep_sub = _filter_dims(
            load_results_many(_selection_files("MISLEADING_PATH"))
        )
        random_path_sweep_sub = _filter_dims(
            load_results_many(_selection_files("RANDOM_PATH"))
        )
        landmarks_sweep_sub = _filter_dims(
            load_results_many(_selection_files("LANDMARKS"))
        )
        visited_cells_sweep_sub = _filter_dims(
            load_results_many(_selection_files("VISITED_CELLS"))
        )
        gc.collect()

        sweep_variants_by_label = {
            baseline_label: [(baseline_label, no_path_sweep_sub)],
            "Optimal Path": [("Optimal Path", optimal_path_sweep_sub)],
            "Suboptimal Path": [("Suboptimal Path", suboptimal_path_sweep_sub)],
            "Misleading Path": [("Misleading Path", misleading_path_sweep_sub)],
            "Random Path": [("Random Path", random_path_sweep_sub)],
            "Landmarks": [("Landmarks", landmarks_sweep_sub)],
            "Dynamic": [("Dynamic", visited_cells_sweep_sub)],
        }

    # ==================================================================
    # Phase 3 — subset charts (5 representative capacities: 16, 64, 256, 400, 576).
    # ==================================================================
    ref_sub = no_path_sub if no_path_sub is not None else no_path_sweep_sub
    shared_colors = _build_pair_color_map(ref_sub) if ref_sub is not None else {}

    exp1_labels = [baseline_label, "Optimal Path"]
    exp2_labels = [
        baseline_label,
        "Random Path",
        "Landmarks",
        "Misleading Path",
        "Suboptimal Path",
        "Optimal Path",
    ]
    exp3_labels = [baseline_label, "Dynamic"]

    sub_by_label = (
        {
            baseline_label: no_path_sub,
            "Optimal Path": optimal_path_sub,
            "Suboptimal Path": suboptimal_path_sub,
            "Misleading Path": misleading_path_sub,
            "Random Path": random_path_sub,
            "Landmarks": landmarks_sub,
            "Dynamic": visited_cells_sub,
        }
        if need_conf
        else {}
    )

    # Experiment 1: pathless vs optimal (subset)
    if "total_reward" in selected:
        _plot_total_reward_by_capacity(
            paths=[(lbl, sub_by_label[lbl]) for lbl in exp1_labels],
            metric="average_reward_area_under_curve",
            dot_metric="per_seed_aucs",
            error_metric="per_seed_auc_standard_error",
            sample_dot_size=50,
            title="",
            xlabel="Capacity",
            ylabel="Total Reward",
            output_path=_exp_path(
                root, EXP1, "total_reward", "total_reward_pathless_path"
            ),
            agg="max",
            show_sample_dots=True,
        )
    for label in exp1_labels:
        if "avg_reward" in selected:
            _plot_best_avg_reward_curves(
                label=label,
                df=sub_by_label[label],
                output_path=_exp_path(
                    root, EXP1, "avg_reward", f"average_reward_{slug(label)}"
                ),
            )
        if "sweeps" in selected:
            _plot_step_size_sweep(
                paths=sweep_variants_by_label[label],
                ylabel="Total Reward",
                shared_colors=shared_colors,
                output_path=_exp_path(root, EXP1, "sweeps", f"sweeps_{slug(label)}"),
            )
    if "pvals" in selected:
        _plot_pvals(
            pathless_df=no_path_sub,
            path_df=optimal_path_sub,
            metric="average_reward_area_under_curve",
            dot_metric="per_seed_aucs",
            error_metric="per_seed_auc_standard_error",
            title="",
            xlabel="Capacity",
            ylabel="Total Reward",
            path_label="Optimal Path",
            pathless_label=baseline_label,
            output_path=_exp_path(root, EXP1, "pvals", "optimal_path_pvals"),
            agg="max",
            show_sample_dots=True,
            mask_lower_triangle=mask_lower_triangle,
        )

    # Experiment 2: all static paths (subset)
    if "total_reward" in selected:
        _plot_total_reward_by_capacity(
            paths=[(lbl, sub_by_label[lbl]) for lbl in exp2_labels],
            metric="average_reward_area_under_curve",
            dot_metric="per_seed_aucs",
            error_metric="per_seed_auc_standard_error",
            sample_dot_size=50,
            title="",
            xlabel="Capacity",
            ylabel="Total Reward",
            output_path=_exp_path(root, EXP2, "total_reward", "total_reward_all_paths"),
            agg="max",
            show_sample_dots=True,
        )
    for label in exp2_labels:
        if "avg_reward" in selected:
            _plot_best_avg_reward_curves(
                label=label,
                df=sub_by_label[label],
                output_path=_exp_path(
                    root, EXP2, "avg_reward", f"average_reward_{slug(label)}"
                ),
            )
        if "sweeps" in selected:
            _plot_step_size_sweep(
                paths=sweep_variants_by_label[label],
                ylabel="Total Reward",
                shared_colors=shared_colors,
                output_path=_exp_path(root, EXP2, "sweeps", f"sweeps_{slug(label)}"),
            )
    if "pvals" in selected:
        exp2_pvals = [
            ("Optimal Path", optimal_path_sub),
            ("Suboptimal Path", suboptimal_path_sub),
            ("Misleading Path", misleading_path_sub),
            ("Random Path", random_path_sub),
            ("Landmarks", landmarks_sub),
        ]
        for path_label, path_variant_df in exp2_pvals:
            _plot_pvals(
                pathless_df=no_path_sub,
                path_df=path_variant_df,
                metric="average_reward_area_under_curve",
                dot_metric="per_seed_aucs",
                error_metric="per_seed_auc_standard_error",
                title="",
                xlabel="Capacity",
                ylabel="Total Reward",
                path_label=path_label,
                pathless_label=baseline_label,
                output_path=_exp_path(
                    root, EXP2, "pvals", f"{slug(path_label)}_pvals"
                ),
                agg="max",
                show_sample_dots=True,
                mask_lower_triangle=mask_lower_triangle,
            )
    if "tables" in selected:
        exp2_table = [
            ("Optimal", optimal_path_sub),
            ("Suboptimal", suboptimal_path_sub),
            ("Misleading", misleading_path_sub),
            ("Random", random_path_sub),
            ("Landmarks", landmarks_sub),
            ("Dynamic", visited_cells_sub),
        ]
        _generate_latex_pvals_table(
            pathless_df=no_path_sub,
            path_experiments=exp2_table,
            metric="average_reward_area_under_curve",
            dot_metric="per_seed_aucs",
            error_metric="per_seed_auc_standard_error",
            title="",
            xlabel="Capacity",
            ylabel="Total Reward",
            output_path=_exp_path(root, EXP2, "tables", "all_paths_table.tex"),
            pathless_label=baseline_label,
        )

    # Experiment 3: dynamic / visited cells (subset)
    if "total_reward" in selected:
        _plot_total_reward_by_capacity(
            paths=[(lbl, sub_by_label[lbl]) for lbl in exp3_labels],
            metric="average_reward_area_under_curve",
            dot_metric="per_seed_aucs",
            error_metric="per_seed_auc_standard_error",
            sample_dot_size=50,
            title="",
            xlabel="Capacity",
            ylabel="Total Reward",
            output_path=_exp_path(root, EXP3, "total_reward", "total_reward_dynamic"),
            agg="max",
            show_sample_dots=True,
        )
    for label in exp3_labels:
        if "avg_reward" in selected:
            _plot_best_avg_reward_curves(
                label=label,
                df=sub_by_label[label],
                output_path=_exp_path(
                    root, EXP3, "avg_reward", f"average_reward_{slug(label)}"
                ),
            )
        if "sweeps" in selected:
            _plot_step_size_sweep(
                paths=sweep_variants_by_label[label],
                ylabel="Total Reward",
                shared_colors=shared_colors,
                output_path=_exp_path(root, EXP3, "sweeps", f"sweeps_{slug(label)}"),
            )
    if "pvals" in selected:
        _plot_pvals(
            pathless_df=no_path_sub,
            path_df=visited_cells_sub,
            metric="average_reward_area_under_curve",
            dot_metric="per_seed_aucs",
            error_metric="per_seed_auc_standard_error",
            title="",
            xlabel="Capacity",
            ylabel="Total Reward",
            path_label="Dynamic Path",
            pathless_label=baseline_label,
            output_path=_exp_path(root, EXP3, "pvals", "dynamic_path_pvals"),
            agg="max",
            show_sample_dots=True,
            mask_lower_triangle=mask_lower_triangle,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate linear Q-learning paper figures."
    )
    parser.add_argument(
        "--confirmation-dir",
        default="data/processed/linear_confirmation",
        help="Directory containing linear confirmation JSONL files.",
    )
    parser.add_argument(
        "--selection-dirs",
        nargs="+",
        default=[
            "data/processed/linear_selection_even",
            "data/processed/linear_selection_odd",
        ],
        help="Directories containing linear selection-phase LR sweep JSONL files.",
    )
    parser.add_argument(
        "--output-dir",
        default="linear_plots_final",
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
        help="Mask lower triangle of p-value heatmaps (matches initial arXiv layout).",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=CHART_FAMILIES,
        default=None,
        help=(
            "Only generate the specified chart families "
            f"({', '.join(CHART_FAMILIES)}). Defaults to all."
        ),
    )
    args = parser.parse_args()
    all_edge_dims_main(
        confirmation_dir=args.confirmation_dir,
        selection_dirs=args.selection_dirs,
        output_dir=args.output_dir,
        baseline_label=args.baseline_label,
        mask_lower_triangle=args.mask_lower_triangle,
        only=args.only,
    )
