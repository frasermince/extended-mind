# Paper Plotting Guide

Both plotting scripts run directly via CLI and share centralized visual defaults in `plotting_utils/style.py`.

## Quick Start

```bash
# 1. Set up Python 3.12 environment
uv venv --python 3.12
uv sync --python 3.12

# 2. Unpack the compact processed dataset (15 MB -> 81 MB under data/processed/)
tar -xzf paper_data_compact.tar.gz

# 3. Generate all Linear Q-learning figures + tables -> linear_plots_final/
uv run --python 3.12 python plotting_utils/plot_hyperparam_results_linear.py

# 4. Generate all DQN figures + table -> deep_plots_final/
uv run --python 3.12 python plotting_utils/plot_hyperparam_results.py
```

### Fast Iteration with `--only`

Pass `--only` with one or more chart families (`total_reward`, `externalization`, `pvals`, `avg_reward`, `sweeps`, `tables`) to regenerate just the charts you are editing (skips loading sweep files when `sweeps` is omitted):

```bash
uv run --python 3.12 python plotting_utils/plot_hyperparam_results_linear.py --only externalization total_reward
uv run --python 3.12 python plotting_utils/plot_hyperparam_results.py --only externalization pvals
```

Both scripts also accept `--confirmation-dir`, `--output-dir`, `--baseline-label` (default `"Artifactless"`), and `--mask-lower-triangle`. The linear script takes `--selection-dirs` and the DQN script takes `--sweep-dir`.

## Expected Data Layout

```text
data/processed/
├── linear_confirmation/      # 7 *_path_mode_<MODE>_confirmation.jsonl files (seeds 30-59)
├── linear_selection_even/    # 7 *_path_mode_<MODE>_aggregation_progress.jsonl (even edge dims)
├── linear_selection_odd/     # 7 *_path_mode_<MODE>_aggregation_progress.jsonl (odd edge dims)
├── deep_confirmation/        # 6 *_path_mode_<MODE>_confirmation.jsonl files (seeds 30-59)
└── deep_sweeps/              # 6-7 <MODE>_aggregation_progress.jsonl (or *_results.json)
```

## Where to Edit Legends, Colors, and Sizing

Start in **`plotting_utils/style.py`**, which centralizes:
- `COLORS`, `PATH_TYPE_COLORS`, and `EXTERNALIZATION_SHADE_COLOR`
- Per-chart figure dimensions, font sizes, y-limits, and legend positions (`SWEEP_STYLE`, `AVG_REWARD_STYLE`, `EXTERNALIZATION_STYLE`, `BAR_CAPACITY_STYLE`, `FULL_RANGE_BAR_STYLE`, `LINES_BY_PATH_STYLE`, `PVAL_HEATMAP_STYLE`)

### Linear Q-learning — `plotting_utils/plot_hyperparam_results_linear.py`
Entry point: `all_edge_dims_main()`.

| Paper Figure / Table | `--only` Family | Function | Output under `linear_plots_final/` |
|---|---|---|---|
| Fig. 2 (left), Fig. 6 (left) — full-range bars | `total_reward` | `_plot_total_reward_bars_full_range` | `experiment_{1,3}/total_reward/*_full.pdf` |
| Fig. 3 (left), Fig. 4, Fig. 6 (right) — externalization curves | `externalization` | `_plot_externalization_curves` | `experiment_{1,2,3}/externalization/*.pdf` |
| Fig. 9 (top), Fig. 15 (top), Fig. 22 — step-size sweeps | `sweeps` | `_plot_step_size_sweep` | `experiment_{1,2,3}/sweeps/*.pdf` |
| Fig. 10, Figs. 17–20, Fig. 23 — 24×24 p-value heatmaps | `pvals` | `_plot_pvals` | `experiment_{1,2,3}/pvals/*_full.pdf` |
| Fig. 12 — all fixed artifacts line chart | `total_reward` | `_plot_total_reward_lines_by_path_type` | `experiment_2/total_reward/total_reward_lines_by_path_type.pdf` |
| Fig. 14 (top) — 5-capacity grouped bars | `total_reward` | `_plot_total_reward_by_capacity` | `experiment_2/total_reward/total_reward_all_paths.pdf` |
| Fig. 16 (top), Fig. 22 — average reward curves | `avg_reward` | `_plot_best_avg_reward_curves` | `experiment_{1,2,3}/average_reward/*.pdf` |
| Table 1 (top) — 24-capacity 4-panel table | `tables` | `_generate_latex_full_table` | `experiment_2/tables/all_paths_table_full.tex` |

### DQN — `plotting_utils/plot_hyperparam_results.py`
Entry point: `main()`.

| Paper Figure / Table | `--only` Family | Function | Output under `deep_plots_final/` |
|---|---|---|---|
| Fig. 2 (right), Fig. 14 (bottom) — grouped bars | `total_reward` | `_plot_total_reward_by_capacity` | `experiment_{1,2}/total_reward/*.pdf` |
| Fig. 3 (right), Fig. 5 — externalization curves | `externalization` | `_plot_externalization_curves` | `experiment_{1,2}/externalization/*.pdf` |
| Fig. 9 (bottom), Fig. 15 (bottom) — step-size sweeps | `sweeps` | `_plot_step_size_sweep` | `experiment_{1,2}/sweeps/*.pdf` |
| Fig. 11, Fig. 21 — 8×8 p-value heatmaps | `pvals` | `_plot_pvals` | `experiment_{1,2}/pvals/*.pdf` |
| Fig. 16 (bottom) — average reward curves | `avg_reward` | `_plot_best_avg_reward_curves` | `experiment_{1,2}/average_reward/*.pdf` |
| Table 1 (bottom) — Depth × Width table | `tables` | `_generate_latex_table` | `experiment_2/tables/all_paths_table.tex` |
