#!/bin/bash
# Step 4: continue fine-tuning lerobot/smolvla_libero on lerobot/libero (all 40 tasks), with or without paraphrases.
# Usage: P_ORIG=0.5 GPU=0 STEPS=5000 scripts/train/train.sh RUN_NAME --seed=1000 [extra lerobot-train args]
#   P_ORIG=1.0 -> control: identical run, training sentences only (separates "more training" from "paraphrases")
#
# Choices:
#   - Start from the official LIBERO checkpoint (88.4% on LIBERO-Goal), not from smolvla_base: the base recipe's
#     length is unknown (the checkpoint has no train_config.json) and would cost many times more per seed.
#   - Its recipe as far as known (config.json): everything trainable (vision encoder and language model), lr 1e-4,
#     1000 warmup steps, cosine decay to 2.5e-6. Here the decay runs over STEPS.
#   - Batch 32 (pusht-vla: full fine-tuning at batch 32 used 16.4 GB with one small camera; LIBERO has two 256x256).
#   - Same rename map as the evaluation: dataset cameras image/image2 -> the policy's camera1/camera2.
set -euo pipefail
RUN=${1:?usage: scripts/train/train.sh RUN_NAME [args]}; shift
STEPS=${STEPS:-5000}; GPU=${GPU:-0}
CONDA=${CONDA_SH:-~/miniconda3/etc/profile.d/conda.sh}
source "$CONDA"; conda activate libero
export CUDA_VISIBLE_DEVICES=$GPU P_ORIG=${P_ORIG:-0.5}
mkdir -p outputs/logs
python scripts/train/train_paraphrase.py \
  --policy.path=lerobot/smolvla_libero \
  --dataset.repo_id=lerobot/libero \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --batch_size=32 \
  --steps=$STEPS \
  --policy.scheduler_decay_steps=$STEPS \
  --save_freq=$STEPS \
  --log_freq=100 \
  --env_eval_freq=0 \
  --policy.push_to_hub=false \
  --policy.device=cuda \
  --output_dir=outputs/train/$RUN \
  "$@" 2>&1 | tee outputs/logs/train_$RUN.log
