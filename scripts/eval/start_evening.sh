#!/bin/bash
# Evening queue on the remote machine (2026-12-21), started at 19:00 by a waiting tmux session:
#   1. Rollouts of the LLM-selected sentences (step 5B, prompt v3, 40 candidates) with the official checkpoint, so the
#      LLM row is measured, not estimated. Only accepted tasks are rolled out (data/instructions/llm_sets/tasks.json);
#      refused tasks score 0. 50 episodes per task for para1-3, de, it; 25 for fr1-3, zh1-3 and the LIBERO-Para sets.
#   2. LLM selection with Qwen3.5-9B (4-bit, as the 4B) on the test split, 40 and 10 candidates (size effect).
# Runs next to the overnight ablation (s7ab*): one rollout queue at a time, GPU chosen by GPU (default 1).
# Usage (repo root): CONDA_SH=... GPU=1 bash scripts/eval/start_evening.sh     Log: outputs/logs/evening.txt
set -uo pipefail
GPU=${GPU:-1}
PROG=outputs/logs/evening.txt; mkdir -p outputs/logs
log() { echo "$(date +%F' '%H:%M) $*" >> $PROG; }
log "start"

# 1. rollouts of the LLM-selected sentences
# SETS overrides the list; ROLLOUTS_ONLY=1 skips part 2 (rerun 2026-12-22 after the 20:00 run hit a full GPU).
for S in ${SETS:-para1 para2 para3 de it fr1 fr2 fr3 zh1 zh2 zh3 lp_act lp_comp1 lp_comp2 lp_obj}; do
  case $S in para*|de|it) N=50 ;; *) N=25 ;; esac
  IDS=$(python3 -c "import json; t=json.load(open('data/instructions/llm_sets/tasks.json'))['$S']; print('' if len(t)==10 else '['+','.join(map(str,t))+']')")
  TAG=llm_goal_${S}_n$N${IDS:+_t$(echo $IDS | tr -dc 0-9)}
  [[ -f outputs/eval/$TAG/eval_info.json ]] && continue
  PREFIX=llm bash scripts/eval/run_instructions.sh $S $N $GPU "$IDS" data/instructions/llm_sets/llm_$S.json > /dev/null 2>&1 \
    && log "rollouts $S done" || log "rollouts $S FAILED"
done

[[ ${ROLLOUTS_ONLY:-0} == 1 ]] && { log "rollouts finished (GPU $GPU)"; exit 0; }

# 2. Qwen3.5-9B selection (venv on top of the libero env + bitsandbytes, flash-linear-attention; see llm_env_setup.log)
source ~/vla-listen-run/llmvenv/bin/activate || { log "no llm venv, 9B skipped"; exit 0; }
export CUDA_VISIBLE_DEVICES=$GPU
python scripts/text_fixes/llm_select.py --model Qwen/Qwen3.5-9B --quant 4bit --split test --answer text \
  > outputs/logs/llm9b_all.txt 2>&1 && log "9B, 40 candidates done" || log "9B, 40 candidates FAILED"
python scripts/text_fixes/llm_select.py --model Qwen/Qwen3.5-9B --quant 4bit --split test --answer text \
  --candidates goal --skip libero_para_test > outputs/logs/llm9b_goal.txt 2>&1 && log "9B, 10 candidates done" || log "9B, 10 candidates FAILED"
python scripts/text_fixes/llm_select.py --model Qwen/Qwen3.5-9B --quant 4bit --answer text --latency \
  > outputs/logs/llm9b_latency.txt 2>&1 && log "9B latency done"
log "evening queue finished"
