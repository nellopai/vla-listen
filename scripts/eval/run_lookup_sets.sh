#!/bin/bash
# Step 5A: roll out the official checkpoint with the sentences the lookup returns
# (data/instructions/lookup_sets/lookup_<set>.json, from scripts/text_fixes/make_lookup_sets.py).
# Usage: GPU=0 [CONDA_SH=...] bash scripts/eval/run_lookup_sets.sh SET...   e.g. para1 de lp_obj
#   50 episodes per task for the step-2 sets (para1-3, de, it), 25 for the LIBERO-Para sets (lp_*) and the step-7
#   sets (fr1-3, zh1-3), as in their other rollouts.
# Skips evaluations that already have an eval_info.json; progress in outputs/logs/lookup_gpu$GPU.txt.
set -uo pipefail
GPU=${GPU:-0}
LOG=outputs/logs/lookup_gpu$GPU.txt; mkdir -p outputs/logs
for S in "$@"; do
  N=50; [[ $S == lp_* || $S == fr* || $S == zh* ]] && N=25
  F=data/instructions/lookup_sets/lookup_$S.json
  [[ -f outputs/eval/official_goal_lookup_${S}_n$N/eval_info.json ]] && continue
  PREFIX=official bash scripts/eval/run_instructions.sh lookup_$S $N $GPU "" $F > /dev/null 2>&1
  R=$(python3 -c "import json;print(json.load(open('outputs/eval/official_goal_lookup_${S}_n$N/eval_info.json'))['overall']['pc_success'])" 2>/dev/null || echo FAILED)
  echo "$(date '+%F %H:%M') lookup_$S $R" >> $LOG
done
echo "$(date '+%F %H:%M') queue finished" >> $LOG
