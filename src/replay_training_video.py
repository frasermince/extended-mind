"""Record a video of a whole linear Q-learning training run by replaying it.

Training logs every action, and the env is deterministic given the seed, so
stepping a fresh env (built exactly as linear_qlearning.main builds it) through
the logged actions reproduces the run, trail included. Each step's reward is
checked against the logged reward to confirm the replay matches.

Pass the same Hydra overrides you trained with, e.g.:
    uv run python src/replay_training_video.py \
        parquet/.../seed_1/metrics/part-0.parquet \
        trail_action=true training.step_size=0.004 training.agent_pixel_view_edge_dim=16 \
        training.start_epsilon=0.1 seed=1 --out training.mp4 --every 10

--every N keeps every Nth step (200k steps at --every 1 --fps 30 is ~1.9 hours).
--start/--end limit the recorded range of steps (the env is still stepped from 0).
"""

import argparse
import os

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import pyarrow.parquet as pq
from gymnasium.envs.registration import register
from hydra import compose, initialize_config_dir
from tqdm import tqdm

from env import trail_settings_from_cfg

register(
    id="MiniGrid-SaltAndPepper-v0-custom",
    entry_point="env:SaltAndPepper",
    kwargs={"size": 15},
)


def frame(env):
    """Full map (trail in blue) next to the agent's grayscale view."""
    full = env.get_full_render(highlight=False, tile_size=env.tile_size, reveal_all=True)
    view = np.repeat(env.get_pov_render(tile_size=env.tile_size), 3, axis=2)
    full = full.repeat(4, axis=0).repeat(4, axis=1)
    view = view.repeat(12, axis=0).repeat(12, axis=1)
    view = np.pad(view, ((0, full.shape[0] - view.shape[0]), (16, 0), (0, 0)), constant_values=255)
    return np.concatenate([full, view], axis=1).astype(np.uint8)


parser = argparse.ArgumentParser()
parser.add_argument("parquet_path")
parser.add_argument("--out", default="training.mp4")
parser.add_argument("--every", type=int, default=1)
parser.add_argument("--start", type=int, default=0)
parser.add_argument("--end", type=int, default=None)
parser.add_argument("--fps", type=int, default=30)
args, overrides = parser.parse_known_args()

config_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
with initialize_config_dir(config_dir=config_dir, version_base=None):
    cfg = compose(config_name="linear_qlearning_config.yaml", overrides=overrides)

# Same env as linear_qlearning.main.
env = gym.make(
    "MiniGrid-SaltAndPepper-v0-custom",
    render_mode="rgb_array",
    show_grid_lines=cfg.render_options.show_grid_lines,
    agent_view_size=cfg.agent_view_size,
    show_walls_pov=cfg.render_options.show_walls_pov,
    seed=cfg.seed,
    show_optimal_path=cfg.render_options.show_optimal_path,
    path_mode=cfg.path_mode,
    show_landmarks=cfg.show_landmarks,
    **trail_settings_from_cfg(cfg),
    nonstationary_path_decay_pixels=cfg.nonstationary_path_decay_pixels,
    nonstationary_path_inclusion_pixels=cfg.nonstationary_path_inclusion_pixels,
    nonstationary_path_decay_chance=cfg.nonstationary_path_decay_chance,
    nonstationary_visitations_before_path_appearance=cfg.nonstationary_visitations_before_path_appearance,
    nonstationary_steps_before_path_visible=cfg.nonstationary_steps_before_path_visible,
    nonstationary_max_path_count=cfg.nonstationary_max_path_count,
    nonstationary_only_optimal=cfg.nonstationary_only_optimal,
    max_steps=cfg.max_steps,
    tile_size=cfg.tile_size,
    path_width=cfg.path_width,
)
env = gym.wrappers.RecordEpisodeStatistics(env)
env = gym.wrappers.Autoreset(env)

df = pq.read_table(args.parquet_path, columns=["metric", "step", "value"]).to_pandas()
actions = df[df.metric == "action"].sort_values("step").value.to_numpy(dtype=int)
rewards = df[df.metric == "reward_per_timestep"].sort_values("step").value.to_numpy()
end = min(args.end or len(actions), len(actions))

env.reset(seed=cfg.seed)
mismatches = 0
with imageio.get_writer(args.out, fps=args.fps, macro_block_size=16) as writer:
    for t in tqdm(range(end)):
        _, r, _, _, _ = env.step(np.int64(actions[t]))
        if r != rewards[t]:
            mismatches += 1
        if t >= args.start and (t - args.start) % args.every == 0:
            writer.append_data(frame(env.unwrapped))

print(f"Saved {args.out} (steps {args.start}-{end}, every {args.every})")
if mismatches:
    print(f"WARNING: {mismatches} rewards differ from the log; check the overrides match training.")
else:
    print("Replay matches the logged rewards.")
