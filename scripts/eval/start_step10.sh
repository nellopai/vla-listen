#!/bin/bash
# Step 10 evaluation queues on the remote machine (planned 2026-12-24), no training. Two parts:
#   draws:    noise draws 2 and 3 (noise1-3_d2, _d3: same rules, new random seeds) for the original model, the
#             paraphrase-trained models x3 and the encoder models x3: is the noise collapse specific to one draw?
#   frontend: the original model on the sentences the two front-ends return (data/instructions/frontend_sets/,
#             make_frontend_sets.py) for noise1-3 (3 draws) and Spatial/Object de/fr/zh. Refused tasks (LLM "none")
#             are not rolled out (success 0), as in step 5B.
# 25 episodes per task everywhere. One tmux session per GPU (s10g0, s10g1). Resumable: a set with eval_info.json is
# skipped. Usage (repo root): CONDA_SH=... bash scripts/eval/start_step10.sh      Progress: outputs/logs/step10.txt
set -uo pipefail
C=${CONDA_SH:?set CONDA_SH}
cd "$(dirname "$0")/../.."
SEEDS="s1000 s2000 s3000"
DRAWS="noise1_d2 noise2_d2 noise3_d2 noise1_d3 noise2_d3 noise3_d3"

jobs_draws() { for R in official $(for s in $SEEDS; do echo aug_$s codeaug_$s; done); do
  for S in $DRAWS; do echo "$R libero_goal $S sets/$S.json -"; done; done; }
jobs_frontend() { python3 - <<'EOF'
import json
t = json.load(open("data/instructions/frontend_sets/tasks.json"))
for key, ids in t.items():
    fe, s = key.split("_", 1)
    suite = "libero_" + (s.split("_")[0] if s.startswith(("spatial", "object")) else "goal")
    sel = "-" if len(ids) == 10 else "[" + ",".join(map(str, ids)) + "]"
    if ids:
        print(f"official_{fe} {suite} {s} frontend_sets/{key}.json {sel}")
EOF
}

runner() {  # GPU, job lines on stdin -> outputs/logs/s10g<GPU>.sh
  local G=$1
  {
    echo "cd $PWD; export CONDA_SH=$C"
    echo 'log() { echo "$(date +%F'"' '"'%H:%M) $*" >> outputs/logs/step10.txt; }'
    echo "while (( \$(nvidia-smi --id=$G --query-gpu=memory.free --format=csv,noheader,nounits) < 20 * 1024 )); do sleep 300; done"
    echo "log \"GPU $G queue start\""
    while read -r R SUITE COND FILE IDS; do
      local POL=lerobot/smolvla_libero PFX=$R ENV="SUITE=$SUITE CODE_INPUT="
      [[ $R == aug_* || $R == codeaug_* ]] && POL=outputs/train/$R/checkpoints/005000/pretrained_model
      [[ $R == code* ]] && ENV="SUITE=$SUITE CODE_INPUT=1 CODE_ENCODER=labse CODE_MODE=replace"
      [[ $R == official ]] && PFX=official
      local T=; [[ $IDS != - ]] && T=$IDS
      local TAG=${PFX}_${SUITE#libero_}_${COND}_n25${T:+_t$(echo $T | tr -dc 0-9)}
      echo "[[ -f outputs/eval/$TAG/eval_info.json ]] || { env $ENV POLICY=$POL PREFIX=$PFX bash scripts/eval/run_instructions.sh $COND 25 $G \"$T\" data/instructions/$FILE > /dev/null 2>&1; [[ -f outputs/eval/$TAG/eval_info.json ]] && log \"$TAG done\" || log \"$TAG FAILED\"; }"
    done
    echo "log \"GPU $G queue finished\""
  } > outputs/logs/s10g$G.sh
}

mkdir -p outputs/logs
mapfile -t ALL < <(jobs_frontend; jobs_draws); H=$(( (${#ALL[@]} + 1) / 2 ))
printf '%s\n' "${ALL[@]:0:$H}" | runner 0
printf '%s\n' "${ALL[@]:$H}" | runner 1
for G in 0 1; do bash -n outputs/logs/s10g$G.sh || exit 1; done
if [[ ${DRY:-0} == 1 ]]; then echo "dry run: $(grep -c run_instructions outputs/logs/s10g0.sh) + $(grep -c run_instructions outputs/logs/s10g1.sh) evaluations"; exit 0; fi
for G in 0 1; do tmux new -d -s s10g$G "bash outputs/logs/s10g$G.sh > outputs/logs/s10g$G.console 2>&1"; done
echo "started: $(tmux ls | cut -d: -f1 | tr '\n' ' ')"
