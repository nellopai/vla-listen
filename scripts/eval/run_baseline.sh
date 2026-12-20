#!/bin/bash
# Step 1 baseline: official SmolVLA LIBERO checkpoint on LIBERO-Goal with its own instructions.
# 10 tasks x N episodes (fixed LIBERO initial states, so episodes pair across conditions).
# Usage: scripts/eval/run_baseline.sh [N_EPISODES] [GPU] [TASK_IDS e.g. '[3,6]'] [BATCH]
set -euo pipefail
N=${1:-50}; GPU=${2:-0}; TASKS=${3:-}; BATCH=${4:-25}
CONDA=${CONDA_SH:-~/miniconda3/etc/profile.d/conda.sh}
source "$CONDA"; conda activate libero
export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=$GPU MUJOCO_EGL_DEVICE_ID=$GPU
TAG=baseline_goal_n$N${TASKS:+_t$(echo $TASKS | tr -dc 0-9)}
OUT=outputs/eval/$TAG
mkdir -p outputs/logs
lerobot-eval --policy.path=lerobot/smolvla_libero \
  --env.type=libero --env.task=libero_goal ${TASKS:+--env.task_ids=$TASKS} \
  --eval.n_episodes=$N --eval.batch_size=$BATCH --eval.use_async_envs=true \
  --policy.device=cuda --seed=1000 \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --output_dir=$OUT 2>&1 | tee outputs/logs/$TAG.log
