#!/bin/bash
# Evaluate lerobot/smolvla_libero on LIBERO-Goal under an instruction condition (see scripts/eval/eval_instructions.py).
# Same settings as scripts/eval/run_baseline.sh (seed, batch 25, fixed initial states), so episodes pair with the baseline.
# Usage: [POLICY=path PREFIX=run_name] scripts/eval/run_instructions.sh CONDITION [N_EPISODES] [GPU] [TASK_IDS] [INSTRUCTIONS_JSON]
#   POLICY: checkpoint to evaluate (default: the official lerobot/smolvla_libero); PREFIX: prepended to the output tag
set -euo pipefail
COND=$1; N=${2:-50}; GPU=${3:-0}; TASKS=${4:-}; FILE=${5:-}
POLICY=${POLICY:-lerobot/smolvla_libero}; PREFIX=${PREFIX:-}
# camera keys: SmolVLA checkpoints expect camera1/camera2; step 11: pi05-libero uses the simulator's names (RENAME='{}')
EXTRA=${EXTRA:-}  # extra lerobot-eval arguments, e.g. EXTRA=--policy.compile_model=false (pi05: no 10-min compile)
RENAME=${RENAME:-'{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}'}
SUITE=${SUITE:-libero_goal}; export SUITE  # step 8: libero_object (no-harm check, original instructions only)
CONDA=${CONDA_SH:-~/miniconda3/etc/profile.d/conda.sh}
source "$CONDA"; conda activate libero
export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=$GPU MUJOCO_EGL_DEVICE_ID=$GPU
TAG=${PREFIX:+${PREFIX}_}${SUITE#libero_}_${COND}_n$N${TASKS:+_t$(echo $TASKS | tr -dc 0-9)}
OUT=outputs/eval/$TAG
mkdir -p outputs/logs; rm -rf $OUT
export VLA_ALT_LOG=$PWD/outputs/logs/$TAG.named.jsonl; rm -f $VLA_ALT_LOG
if [[ -n $FILE ]]; then SEL=(--instructions $FILE); else SEL=(--condition $COND); fi
python scripts/eval/eval_instructions.py "${SEL[@]}" --policy.path=$POLICY \
  --env.type=libero --env.task=$SUITE ${TASKS:+--env.task_ids=$TASKS} \
  --eval.n_episodes=$N --eval.batch_size=25 --eval.use_async_envs=true \
  --policy.device=cuda --seed=1000 \
  --rename_map="$RENAME" \
  --output_dir=$OUT $EXTRA 2>&1 | tee outputs/logs/$TAG.log
