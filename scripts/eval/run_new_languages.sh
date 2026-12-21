#!/bin/bash
# Step 7: evaluate trained runs on the held-out languages (French, Chinese; 3 sets each, 25 episodes per task).
# Usage (one tmux session per GPU, from the repo root):
#   GPU=0 bash scripts/eval/run_new_languages.sh official codeaug_s1000 aug_s2000 ...
# Run names: official (lerobot/smolvla_libero), aug_s<seed>, codeaug_s<seed>, multi_s<seed>, ctrl_s<seed>
# (checkpoints from step 4/5/6 in outputs/train/<run>/checkpoints/005000/pretrained_model).
# Resumable: an evaluation with eval_info.json is skipped. Stops before the next run if outputs/logs/step7_STOP exists.
# Progress: outputs/logs/step7_gpu<GPU>.txt
set -euo pipefail
GPU=${GPU:-0}; N=25
SETS=${SETS:-"fr1 fr2 fr3 zh1 zh2 zh3"}
PROG=outputs/logs/step7_gpu$GPU.txt; mkdir -p outputs/logs
for RUN in "$@"; do
  [[ -f outputs/logs/step7_STOP ]] && { echo "$(date +%F' '%H:%M) stop file found, not starting $RUN" >> $PROG; break; }
  if [[ $RUN == official ]]; then
    POL=lerobot/smolvla_libero
  else
    POL=outputs/train/$RUN/checkpoints/005000/pretrained_model
    [[ -f $POL/model.safetensors ]] || { echo "$(date +%F' '%H:%M) $RUN: no checkpoint, skipped" >> $PROG; continue; }
  fi
  if [[ $RUN == code* ]]; then export CODE_INPUT=1; else unset CODE_INPUT; fi
  if [[ $RUN == codeen* ]]; then export CODE_ENCODER=mpnet-en; else export CODE_ENCODER=labse; fi
  for S in $SETS; do
    [[ -f outputs/eval/${RUN}_goal_${S}_n$N/eval_info.json ]] && continue
    POLICY=$POL PREFIX=$RUN bash scripts/eval/run_instructions.sh $S $N $GPU "" data/instructions/sets/$S.json
    echo "$(date +%F' '%H:%M) $RUN $S done" >> $PROG
  done
done
echo "$(date +%F' '%H:%M) queue finished" >> $PROG
