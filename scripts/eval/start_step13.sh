#!/bin/bash
# Step 13 on the remote machine (planned 2026-12-26), no training: independent test sentences. LIBERO-Para (other
# authors, Gemini-written) machine-translated by OPUS-MT (not an LLM) into German, Italian, French, Chinese.
#   GPU 0: translation (make_mt_sets.py), then the first half of the rollouts.
#   GPU 1: front-end selection for the 16 translated rollout sets (LLM + lookup), the second half of the rollouts,
#          then the LLM front-end on all 3762 x 4 translated test paraphrases (text only, llm_select.py --split mt).
# Rollouts (25 episodes per task) on the 16 sets mt_lp_{act,comp1,comp2,obj}_{de,it,fr,zh}: original model, encoder
# model x3, original model + LLM front-end. Both GPUs wait until the other project (cwd ~/pusht-vla-run/repo, another
# session's runs) has been idle for 10 minutes. Resumable. Usage (repo root): CONDA_SH=... bash scripts/eval/start_step13.sh
set -uo pipefail
C=${CONDA_SH:?set CONDA_SH}
cd "$(dirname "$0")/../.."
SETS=$(for l in de it fr zh; do for s in act comp1 comp2 obj; do echo mt_lp_${s}_$l; done; done)

direct() { for S in $SETS; do echo "official lerobot/smolvla_libero 0 $S"; for sd in s1000 s2000 s3000; do
  echo "codeaug_$sd outputs/train/codeaug_$sd/checkpoints/005000/pretrained_model 1 $S"; done; done; }

line() {  # PREFIX POLICY CODE SET [ids from frontend tasks.json key] -> one guarded rollout command
  local PFX=$1 POL=$2 CODE=$3 S=$4 KEY=${5:-} G=$6
  local ENV="SUITE=libero_goal CODE_INPUT="; [[ $CODE == 1 ]] && ENV="SUITE=libero_goal CODE_INPUT=1 CODE_ENCODER=labse CODE_MODE=replace"
  local F=data/instructions/sets/$S.json T='""'
  if [[ -n $KEY ]]; then
    F=data/instructions/frontend_sets/$KEY.json
    echo "T=\$(python3 -c \"import json; t=json.load(open('data/instructions/frontend_sets/tasks.json'))['$KEY']; print('' if len(t)==10 else '['+','.join(map(str,t))+']')\")"
    echo "TAG=${PFX}_goal_${S}_n25\${T:+_t\$(echo \$T | tr -dc 0-9)}"
    T='"$T"'
  else
    echo "TAG=${PFX}_goal_${S}_n25"
  fi
  echo "[[ -f outputs/eval/\$TAG/eval_info.json ]] || { env $ENV POLICY=$POL PREFIX=$PFX bash scripts/eval/run_instructions.sh $S 25 $G $T $F > /dev/null 2>&1; [[ -f outputs/eval/\$TAG/eval_info.json ]] && log \"\$TAG done\" || log \"\$TAG FAILED\"; }"
}

head_() { local G=$1
  echo "cd $PWD; export CONDA_SH=$C"
  echo 'log() { echo "$(date +%F'"' '"'%H:%M) $*" >> outputs/logs/step13.txt; }'
  echo "bash outputs/logs/wait_other.sh"
  echo "while (( \$(nvidia-smi --id=$G --query-gpu=memory.free --format=csv,noheader,nounits) < 20 * 1024 )); do sleep 300; done"
  echo "log \"GPU $G start\""; }

mapfile -t D < <(direct); H=$(( ${#D[@]} / 2 ))
{
  head_ 0
  echo "( source ~/vla-listen-run/llmvenv/bin/activate; CUDA_VISIBLE_DEVICES=0 python scripts/text_fixes/make_mt_sets.py > outputs/logs/mt_step13.txt 2>&1 ) && log \"translation done\" || { log \"translation FAILED\"; exit 1; }"
  for j in "${D[@]:0:$H}"; do line $j "" 0; done
  echo "log \"GPU 0 finished\""
} > outputs/logs/s13g0.sh
{
  head_ 1
  echo "until [[ -f data/instructions/sets/mt_lp_obj_zh.json ]] || grep -q 'translation FAILED' outputs/logs/step13.txt 2>/dev/null; do sleep 120; done"
  echo "( source ~/vla-listen-run/llmvenv/bin/activate; CUDA_VISIBLE_DEVICES=1 python scripts/text_fixes/make_frontend_sets.py --sets $(echo $SETS) > outputs/logs/frontend_step13.txt 2>&1 ) && log \"selection done\" || log \"selection FAILED\""
  for j in "${D[@]:$H}"; do line $j "" 1; done
  for S in $SETS; do line official_llm lerobot/smolvla_libero 0 $S llm_$S 1; done
  echo "( source ~/vla-listen-run/llmvenv/bin/activate; CUDA_VISIBLE_DEVICES=1 python scripts/text_fixes/llm_select.py --model Qwen/Qwen3.5-4B --quant 4bit --split mt --answer text > outputs/logs/llm_4B_mt.txt 2>&1 ) && log \"LLM text-level done\" || log \"LLM text-level FAILED\""
  echo "log \"GPU 1 finished\""
} > outputs/logs/s13g1.sh
for G in 0 1; do bash -n outputs/logs/s13g$G.sh || exit 1; done
if [[ ${DRY:-0} == 1 ]]; then echo "dry run: $(grep -c run_instructions outputs/logs/s13g0.sh) + $(grep -c run_instructions outputs/logs/s13g1.sh) rollouts"; exit 0; fi
for G in 0 1; do tmux new -d -s s13g$G "bash outputs/logs/s13g$G.sh > outputs/logs/s13g$G.console 2>&1"; done
echo "started: $(tmux ls | cut -d: -f1 | tr '\n' ' ')"
