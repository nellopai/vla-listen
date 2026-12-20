#!/bin/bash
# Step 4 queue for one GPU: for each run, train, then evaluate it on all instruction conditions.
# Usage (one tmux session per GPU, from the repo root):
#   GPU=0 scripts/train/run_step4.sh aug_s1000 ctrl_s2000 aug_s3000
#   GPU=1 scripts/train/run_step4.sh ctrl_s1000 aug_s2000 ctrl_s3000
# Run names: aug_s<seed> (paraphrases, P_ORIG=0.5) or ctrl_s<seed> (control, P_ORIG=1.0).
# Resumable: a finished training (checkpoint present) or evaluation (eval_info.json present) is skipped.
# Stops before the next run (never mid-run) if outputs/logs/step4_STOP exists.
# Progress: outputs/logs/step4_gpu<GPU>.txt
set -euo pipefail
GPU=${GPU:-0}; STEPS=${STEPS:-5000}
CK=$(printf %06d $STEPS)
PROG=outputs/logs/step4_gpu$GPU.txt; mkdir -p outputs/logs
for RUN in "$@"; do
  if [[ -f outputs/logs/step4_STOP ]]; then  # written by the go/no-go gate in scripts/train/start_step4.sh
    echo "$(date +%F' '%H:%M) stop file found, not starting $RUN" >> $PROG; break
  fi
  MODE=${RUN%%_s*}; SEED=${RUN##*_s}
  case $MODE in aug) P=0.5 ;; ctrl) P=1.0 ;; *) echo "unknown run $RUN"; exit 1 ;; esac
  POL=outputs/train/$RUN/checkpoints/$CK/pretrained_model
  if [[ ! -f $POL/model.safetensors ]]; then
    echo "$(date +%F' '%H:%M) $RUN train start" >> $PROG
    P_ORIG=$P GPU=$GPU STEPS=$STEPS bash scripts/train/train.sh $RUN --seed=$SEED
  fi
  echo "$(date +%F' '%H:%M) $RUN trained" >> $PROG
  for COND in original para1 para2 para3 de it; do
    [[ -f outputs/eval/${RUN}_goal_${COND}_n50/eval_info.json ]] && continue
    FILE=; [[ $COND != original ]] && FILE=data/instructions/sets/$COND.json
    POLICY=$POL PREFIX=$RUN bash scripts/eval/run_instructions.sh $COND 50 $GPU "" $FILE
    echo "$(date +%F' '%H:%M) $RUN $COND done" >> $PROG
  done
done
echo "$(date +%F' '%H:%M) queue finished" >> $PROG
