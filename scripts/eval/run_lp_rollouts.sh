#!/bin/bash
# Rollouts on the LIBERO-Para sets (data/instructions/libero_para/rollout_sets/lp_*.json), 25 episodes per task.
# Usage: GPU=0 [CONDA_SH=...] bash scripts/eval/run_lp_rollouts.sh POLICY_NAME...
#   POLICY_NAME: official (lerobot/smolvla_libero) or a step-4 run (aug_s1000, ctrl_s2000, ...)
# Skips evaluations that already have an eval_info.json; progress in outputs/logs/lp_gpu$GPU.txt.
set -uo pipefail
GPU=${GPU:-0}; N=25
LOG=outputs/logs/lp_gpu$GPU.txt; mkdir -p outputs/logs
for P in "$@"; do
  if [[ $P == official ]]; then POL=lerobot/smolvla_libero
  else POL=outputs/train/$P/checkpoints/005000/pretrained_model; fi
  for F in data/instructions/libero_para/rollout_sets/lp_*.json; do
    S=$(basename $F .json)
    [[ -f outputs/eval/${P}_goal_${S}_n$N/eval_info.json ]] && continue
    POLICY=$POL PREFIX=$P bash scripts/eval/run_instructions.sh $S $N $GPU "" $F > /dev/null 2>&1
    R=$(python3 -c "import json;print(json.load(open('outputs/eval/${P}_goal_${S}_n$N/eval_info.json'))['overall']['pc_success'])" 2>/dev/null || echo FAILED)
    echo "$(date '+%F %H:%M') $P $S $R" >> $LOG
  done
done
echo "$(date '+%F %H:%M') queue finished" >> $LOG
