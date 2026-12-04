"""Check whether two training runs are identical, step by step.

Compares the per-step metrics (action, reward, episode end), the episode
statistics and the final model parameters of two runs' metrics parquet files.

Usage (from the repo root):
    uv run python plotting_utils/compare_runs.py <run_a/metrics/part-0.parquet> <run_b/metrics/part-0.parquet>

Expected matches:
    no path                     vs  trail_action_subset=unmarked
    dynamic path (VISITED_CELLS) vs  trail_action_subset=marked
"""

import argparse
import json

import numpy as np
import pyarrow.parquet as pq

PER_STEP = ["action", "reward_per_timestep", "is_done"]
PER_EPISODE = ["charts/episodic_length", "charts/average_episodic_reward", "charts/success_rate"]


def load(path):
    return pq.read_table(path, columns=["metric", "step", "value", "json_value"]).to_pandas()


def series(df, metric):
    return df[df.metric == metric].sort_values("step").value.to_numpy()


parser = argparse.ArgumentParser()
parser.add_argument("run_a")
parser.add_argument("run_b")
args = parser.parse_args()
a, b = load(args.run_a), load(args.run_b)

all_match = True
for metric in PER_STEP + PER_EPISODE:
    x, y = series(a, metric), series(b, metric)
    n = min(len(x), len(y))
    diff = np.flatnonzero(x[:n] != y[:n])
    same = len(x) == len(y) and len(diff) == 0
    all_match &= same
    line = f"{'MATCH ' if same else 'DIFFER'}  {metric:32s} {len(x)} vs {len(y)} values"
    if len(diff):
        line += f", {len(diff)} differ, first at index {diff[0]}"
    print(line)

params = [df[df.metric == "model_params_json"].json_value.iloc[0] for df in (a, b)]
same = json.loads(params[0]) == json.loads(params[1])
all_match &= same
print(f"{'MATCH ' if same else 'DIFFER'}  final model parameters")

print()
for name, df in (("A", a), ("B", b)):
    print(f"Run {name}: total reward {series(df, 'reward_per_timestep').sum():.0f}, "
          f"{len(series(df, 'charts/episodic_length'))} episodes")
print("\nThe runs are identical." if all_match else "\nThe runs are NOT identical.")
