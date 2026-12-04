"""Plot linear Q-learning trail runs with the existing plotting utilities.

Aggregates every run under a parquet root (all seeds, step sizes and capacities)
with hyperparam_selection.aggregate_runs_linear_duckdb, then draws:
  - average_reward.{png,pdf}: best step size per capacity (like paper Fig. 18, right)
  - sweeps.{png,pdf}: total reward vs step size per capacity (like Fig. 18, left)

Usage (from the repo root):
    uv run python plotting_utils/plot_trail_results.py parquet/trail_action_True --out trail_plots
"""

import argparse
import os

from hyperparam_selection import aggregate_runs_linear_duckdb
from plot_hyperparam_results_linear import (
    _build_pair_color_map,
    _plot_best_avg_reward_curves,
    _plot_step_size_sweep,
    load_results,
)

parser = argparse.ArgumentParser()
parser.add_argument("parquet_root", help="e.g. parquet/trail_action_True")
parser.add_argument("--out", default="trail_plots")
parser.add_argument("--label", default="Trail")
args = parser.parse_args()

os.makedirs(args.out, exist_ok=True)
jsonl = os.path.join(args.out, "aggregation.jsonl")
if os.path.exists(jsonl):
    os.remove(jsonl)  # the aggregator resumes from this file; start fresh
aggregate_runs_linear_duckdb(args.parquet_root, jsonl)

df = load_results(jsonl)
_plot_best_avg_reward_curves(args.label, df, os.path.join(args.out, "average_reward"))
_plot_step_size_sweep([(args.label, df)], _build_pair_color_map(df), "Total Reward",
                      os.path.join(args.out, "sweeps"))
print(f"Plots saved to {args.out}/")
