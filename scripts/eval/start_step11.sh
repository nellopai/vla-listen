#!/bin/bash
# Step 11 evaluation queues on the remote machine (planned 2026-12-25), no training.
#   A. another policy: lerobot/smolvla_libero_plus (SmolVLA trained on LIBERO-Plus, which varies the instructions)
#      on the diagnosis sets (original, empty, English paraphrases, German/Italian/French/Chinese, noise x 3 draws)
#      and with the LLM front-end (the sentences already selected in steps 5B/10). Starts at once.
#   B. more German/Italian sentences (sets de2, de3, it2, it3): original, paraphrase-trained x3, encoder x3,
#      translation-trained x3 and LIBERO-Plus models, then the LLM and lookup front-ends. Waits until
#      data/instructions/sets/DEIT_REVIEWED exists (the author's check of the new sentences), up to 48 h; the
#      front-end selection for the new sets runs first on GPU 1 (llmvenv).
#   C. (PART=C, added after the pi0.5 smoke test: 96% on task 0) lerobot/pi05-libero on everything part A runs plus
#      the new German/Italian sets and their LLM front-end sentences; camera keys without renaming, no torch.compile
#      (its max-autotune compile takes >10 min and ~26 GB). Sessions s11c<GPU> start when s11g<GPU> has ended.
# 25 episodes per task. One tmux session per GPU (s11g0, s11g1). Resumable: a set with eval_info.json is skipped.
# Usage (repo root): CONDA_SH=... bash scripts/eval/start_step11.sh        Progress: outputs/logs/step11.txt
set -uo pipefail
C=${CONDA_SH:?set CONDA_SH}
cd "$(dirname "$0")/../.."
SEEDS="s1000 s2000 s3000"
LP=lerobot/smolvla_libero_plus
PI=lerobot/pi05-libero
PART=${PART:-AB}
NEW="de2 de3 it2 it3"

ids() {  # tasks file, key -> "-" if all 10 tasks accepted, else "[i,j,...]"
  python3 -c "import json; t=json.load(open('$1'))['$2']; print('-' if len(t)==10 else '['+','.join(map(str,t))+']')"; }

# job line: PREFIX POLICY CODE COND FILE IDS GATE
jobs_a() {
  for c in original empty; do echo "lplus $LP 0 $c - - -"; done
  for s in para1 para2 para3 de it fr1 fr2 fr3 zh1 zh2 zh3; do echo "lplus $LP 0 $s sets/$s.json - -"; done
  for k in 1 2 3; do for d in "" _d2 _d3; do echo "lplus $LP 0 noise$k$d sets/noise$k$d.json - -"; done; done
  for s in para1 para2 para3 de it fr1 fr2 fr3 zh1 zh2 zh3; do
    echo "lplus_llm $LP 0 $s llm_sets/llm_$s.json $(ids data/instructions/llm_sets/tasks.json $s) -"; done
  for k in 1 2 3; do for d in "" _d2 _d3; do
    echo "lplus_llm $LP 0 noise$k$d frontend_sets/llm_noise$k$d.json $(ids data/instructions/frontend_sets/tasks.json llm_noise$k$d) -"; done; done
}
jobs_c() {
  for c in original empty; do echo "pi05 $PI 0 $c - - -"; done
  for s in para1 para2 para3 de it $NEW fr1 fr2 fr3 zh1 zh2 zh3; do echo "pi05 $PI 0 $s sets/$s.json - -"; done
  for k in 1 2 3; do for d in "" _d2 _d3; do echo "pi05 $PI 0 noise$k$d sets/noise$k$d.json - -"; done; done
  for s in para1 para2 para3 de it fr1 fr2 fr3 zh1 zh2 zh3; do
    echo "pi05_llm $PI 0 $s llm_sets/llm_$s.json $(ids data/instructions/llm_sets/tasks.json $s) -"; done
  for k in 1 2 3; do for d in "" _d2 _d3; do
    echo "pi05_llm $PI 0 noise$k$d frontend_sets/llm_noise$k$d.json $(ids data/instructions/frontend_sets/tasks.json llm_noise$k$d) -"; done; done
  for s in $NEW; do echo "pi05_llm $PI 0 $s frontend_sets/llm_$s.json @ -"; done
}
jobs_b() {
  for s in $NEW; do
    echo "official lerobot/smolvla_libero 0 $s sets/$s.json - DEIT_REVIEWED"
    echo "lplus $LP 0 $s sets/$s.json - DEIT_REVIEWED"
    for r in aug codeaug multi; do for sd in $SEEDS; do
      echo "${r}_$sd outputs/train/${r}_$sd/checkpoints/005000/pretrained_model $([[ $r == codeaug ]] && echo 1 || echo 0) $s sets/$s.json - DEIT_REVIEWED"
    done; done
  done
}
jobs_b_frontend() {  # needs the selection (written by GPU 1 before these jobs); ids read at run time
  for s in $NEW; do for fe in llm lookup; do
    echo "official_$fe lerobot/smolvla_libero 0 $s frontend_sets/${fe}_$s.json @ DEIT_REVIEWED"; done
    echo "lplus_llm $LP 0 $s frontend_sets/llm_$s.json @ DEIT_REVIEWED"
  done
}

runner() {  # GPU -> outputs/logs/s11g<GPU>.sh from job lines on stdin
  local G=$1
  {
    echo "cd $PWD; export CONDA_SH=$C"
    echo 'log() { echo "$(date +%F'"' '"'%H:%M) $*" >> outputs/logs/step11.txt; }'
    [[ $SESS == s11c ]] && echo "while tmux has-session -t =s11g$G 2>/dev/null; do sleep 300; done"
    echo "while (( \$(nvidia-smi --id=$G --query-gpu=memory.free --format=csv,noheader,nounits) < 20 * 1024 )); do sleep 300; done"
    echo "log \"GPU $G queue start\""
    while read -r PFX POL CODE COND FILE IDS GATE; do
      if [[ $PFX == SELECT ]]; then  # front-end selection for the new sets (LLM + lookup), once
        echo "for i in \$(seq 576); do [[ -f data/instructions/sets/DEIT_REVIEWED ]] && break; sleep 300; done"
        echo "[[ -f data/instructions/sets/DEIT_REVIEWED ]] || { log \"GPU $G: new sets not reviewed, stop\"; exit 0; }"
        echo "( source ~/vla-listen-run/llmvenv/bin/activate; CUDA_VISIBLE_DEVICES=$G python scripts/text_fixes/make_frontend_sets.py --sets $NEW > outputs/logs/frontend_step11.txt 2>&1 ) && log \"selection done\" || log \"selection FAILED\""
        continue
      fi
      if [[ $GATE != - ]]; then
        echo "for i in \$(seq 576); do [[ -f data/instructions/sets/$GATE ]] && break; sleep 300; done"
        echo "[[ -f data/instructions/sets/$GATE ]] || { log \"GPU $G: $GATE missing, stop\"; exit 0; }"
      fi
      local ENV="SUITE=libero_goal CODE_INPUT="
      [[ $CODE == 1 ]] && ENV="SUITE=libero_goal CODE_INPUT=1 CODE_ENCODER=labse CODE_MODE=replace"
      [[ $PFX == pi05* ]] && ENV="$ENV RENAME={} EXTRA=--policy.compile_model=false"
      local F=; [[ $FILE != - ]] && F=data/instructions/$FILE
      if [[ $IDS == @ ]]; then  # ids from the selection, at run time
        local KEY=$(basename $FILE .json)
        echo "T=\$(python3 -c \"import json; t=json.load(open('data/instructions/frontend_sets/tasks.json'))['$KEY']; print('' if len(t)==10 else '['+','.join(map(str,t))+']')\")"
        echo "TAG=${PFX}_goal_${COND}_n25\${T:+_t\$(echo \$T | tr -dc 0-9)}"
        echo "[[ -f outputs/eval/\$TAG/eval_info.json ]] || { env $ENV POLICY=$POL PREFIX=$PFX bash scripts/eval/run_instructions.sh $COND 25 $G \"\$T\" $F > /dev/null 2>&1; [[ -f outputs/eval/\$TAG/eval_info.json ]] && log \"\$TAG done\" || log \"\$TAG FAILED\"; }"
        continue
      fi
      local T=; [[ $IDS != - ]] && T=$IDS
      local TAG=${PFX}_goal_${COND}_n25${T:+_t$(echo $T | tr -dc 0-9)}
      echo "[[ -f outputs/eval/$TAG/eval_info.json ]] || { env $ENV POLICY=$POL PREFIX=$PFX bash scripts/eval/run_instructions.sh $COND 25 $G \"$T\" $F > /dev/null 2>&1; [[ -f outputs/eval/$TAG/eval_info.json ]] && log \"$TAG done\" || log \"$TAG FAILED\"; }"
    done
    echo "log \"GPU $G queue finished\""
  } > outputs/logs/${SESS}$G.sh
}

mkdir -p outputs/logs
if [[ $PART == C ]]; then
  SESS=s11c; mapfile -t CJ < <(jobs_c); HC=$(( (${#CJ[@]} + 1) / 2 ))
  printf '%s\n' "${CJ[@]:0:$HC}" | runner 0; printf '%s\n' "${CJ[@]:$HC}" | runner 1
  for G in 0 1; do bash -n outputs/logs/s11c$G.sh || exit 1; done
  if [[ ${DRY:-0} == 1 ]]; then echo "dry run C: $(grep -c run_instructions outputs/logs/s11c0.sh) + $(grep -c run_instructions outputs/logs/s11c1.sh)"; exit 0; fi
  for G in 0 1; do tmux new -d -s s11c$G "bash outputs/logs/s11c$G.sh > outputs/logs/s11c$G.console 2>&1"; done
  echo "started: $(tmux ls | cut -d: -f1 | tr '\n' ' ')"; exit 0
fi
SESS=s11g
mapfile -t A < <(jobs_a); mapfile -t B < <(jobs_b); mapfile -t BF < <(jobs_b_frontend)
HA=$(( (${#A[@]} + 1) / 2 )); HB=$(( ${#B[@]} / 2 ))
# GPU 0: first half of A, first half of B.  GPU 1: second half of A, the selection, second half of B, B front-ends.
{ printf '%s\n' "${A[@]:0:$HA}" "${B[@]:0:$HB}"; } | runner 0
{ printf '%s\n' "${A[@]:$HA}"; echo "SELECT - - - - - -"; printf '%s\n' "${B[@]:$HB}" "${BF[@]}"; } | runner 1
for G in 0 1; do bash -n outputs/logs/s11g$G.sh || exit 1; done
if [[ ${DRY:-0} == 1 ]]; then echo "dry run: $(grep -c run_instructions outputs/logs/s11g0.sh) + $(grep -c run_instructions outputs/logs/s11g1.sh) evaluations"; exit 0; fi
for G in 0 1; do tmux new -d -s s11g$G "bash outputs/logs/s11g$G.sh > outputs/logs/s11g$G.console 2>&1"; done
echo "started: $(tmux ls | cut -d: -f1 | tr '\n' ' ')"
