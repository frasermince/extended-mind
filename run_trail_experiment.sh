#!/bin/bash
# Linear Q-learning with the trail action at capacity 256: sweep the paper's
# step sizes, SEEDS seeds per step size. Then plots the results.
#
# Runs that already finished (their metrics/part-0.parquet exists) are skipped,
# so the script can be stopped with Ctrl-C and restarted to resume.
#
# Usage (from the repo root):
#   bash run_trail_experiment.sh
#   SEEDS=10 MAX_JOBS=10 bash run_trail_experiment.sh

SEEDS=${SEEDS:-5}           # seeds 1..SEEDS per step size
MAX_JOBS=${MAX_JOBS:-8}     # runs in parallel
EXTRA=${EXTRA:-}            # extra Hydra overrides for every run

STEP_SIZES="0.0004 0.0008 0.002 0.004 0.008 0.02 0.04"   # paper, Fig. 10/18
EDGE_DIM=16                                               # capacity 256
COMMON="trail_action=true training.agent_pixel_view_edge_dim=$EDGE_DIM training.start_epsilon=0.1 $EXTRA"
ROOT="parquet/trail_action_True/agent_name_linear_qlearning/path_mode_NONE"

TOTAL=$(( $(echo $STEP_SIZES | wc -w) * SEEDS ))
PROGRESS_DIR=$(mktemp -d)
START=$(date +%s)

# Background jobs ignore Ctrl-C, so on Ctrl-C stop the whole process group.
trap 'trap - INT TERM; echo; echo "Stopping all runs..."; rm -rf "$PROGRESS_DIR"; kill -TERM 0' INT TERM

elapsed() {
  local t=$(( $(date +%s) - START ))
  printf "%02d:%02d:%02d" $((t / 3600)) $((t % 3600 / 60)) $((t % 60))
}

report() {  # report <status> <label>
  # mkdir is atomic, so it serves as a lock when runs finish at the same time.
  while ! mkdir "$PROGRESS_DIR/.lock" 2>/dev/null; do sleep 0.1; done
  touch "$PROGRESS_DIR/$2"
  echo "[$(ls "$PROGRESS_DIR" | wc -l | tr -d ' ')/$TOTAL] $1 $2  (elapsed $(elapsed))"
  rmdir "$PROGRESS_DIR/.lock"
}

run() {  # run <label> <overrides...>
  local label=$1; shift
  if uv run python src/linear_qlearning.py "$@" > /dev/null 2>&1; then
    report "done   " "$label"
  else
    report "FAILED " "$label"
  fi
}

echo "Trail, capacity 256: $(echo $STEP_SIZES | wc -w | tr -d ' ') step sizes x $SEEDS seeds = $TOTAL runs, $MAX_JOBS at a time..."
for s in $(seq 1 "$SEEDS"); do
  for lr in $STEP_SIZES; do
    label="lr${lr}_seed$s"
    if ls $ROOT/step_size_$lr/agent_pixel_view_edge_dim_$EDGE_DIM/uid_*/seed_$s/metrics/part-0.parquet > /dev/null 2>&1; then
      report "skipped" "$label"
      continue
    fi
    while [ "$(jobs -r | wc -l)" -ge "$MAX_JOBS" ]; do sleep 1; done
    run "$label" training.step_size=$lr $COMMON seed=$s &
  done
done
wait
rm -rf "$PROGRESS_DIR"
echo "Training finished in $(elapsed). Plotting..."

uv run python plotting_utils/plot_trail_results.py "$ROOT" --label "Trail" --out trail_plots
