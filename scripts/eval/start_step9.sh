#!/bin/bash
# Step 9 evaluation queues on the remote machine (planned 2026-12-22), no training. One tmux session per GPU (s9g0,
# s9g1); each starts when the step-8 training queue on its GPU (s8g<GPU>) has ended.
#   track:  codeaug_s1000 on the foreign Goal sets with VLA_TRACK_ALL=1 (which other task's goal does it reach?)
#   noise:  official, aug x3, codeaug x3 on noise1-3 (typos, speech style, both)
#   suites: control first (official, empty instruction, Spatial and Object: can these suites test language at all?),
#           then official, aug x3, codeaug x3 on Spatial original, and de/fr/zh on Spatial and Object. Waits until
#           data/instructions/sets/SUITES_REVIEWED exists (author's back-translation check), up to 24 h.
# 25 episodes per task everywhere. Resumable: a set with eval_info.json is skipped.
# Usage (repo root): CONDA_SH=... bash scripts/eval/start_step9.sh          Progress: outputs/logs/step9.txt
set -uo pipefail
C=${CONDA_SH:?set CONDA_SH}
cd "$(dirname "$0")/../.."
SEEDS="s1000 s2000 s3000"

jobs_track() { for S in de it fr1 fr2 fr3 zh1 zh2 zh3; do echo "codeaug_s1000 libero_goal $S sets/$S.json 1"; done; }
jobs_noise() { for R in official $(for s in $SEEDS; do echo aug_$s codeaug_$s; done); do
  for S in noise1 noise2 noise3; do echo "$R libero_goal $S sets/$S.json 0"; done; done; }
jobs_suites() {
  echo "official libero_spatial empty - 0"; echo "official libero_object empty - 0"
  for R in official $(for s in $SEEDS; do echo aug_$s codeaug_$s; done); do
    echo "$R libero_spatial original - 0"
    for L in de fr zh; do echo "$R libero_spatial $L sets/spatial_$L.json 0"; echo "$R libero_object $L sets/object_$L.json 0"; done
  done; }

runner() {  # GPU, job lines on stdin -> outputs/logs/s9g<GPU>.sh
  local G=$1
  {
    echo "cd $PWD; export CONDA_SH=$C"
    echo 'log() { echo "$(date +%F'"' '"'%H:%M) $*" >> outputs/logs/step9.txt; }'
    echo "while tmux has-session -t =s8g$G 2>/dev/null || (( \$(nvidia-smi --id=$G --query-gpu=memory.free --format=csv,noheader,nounits) < 20 * 1024 )); do sleep 300; done"
    echo "log \"GPU $G queue start\""
    while read -r R SUITE COND FILE TRACK; do
      if [[ $SUITE != libero_goal && $COND != empty && $COND != original ]]; then
        echo "for i in \$(seq 288); do [[ -f data/instructions/sets/SUITES_REVIEWED ]] && break; sleep 300; done"
        echo "[[ -f data/instructions/sets/SUITES_REVIEWED ]] || { log \"GPU $G: suites not reviewed, stop\"; exit 0; }"
      fi
      TAG=${R}$([[ $TRACK == 1 ]] && echo _track)_${SUITE#libero_}_${COND}_n25
      POL=lerobot/smolvla_libero; [[ $R != official ]] && POL=outputs/train/$R/checkpoints/005000/pretrained_model
      ENV="SUITE=$SUITE"; [[ $TRACK == 1 ]] && ENV="$ENV VLA_TRACK_ALL=1"
      if [[ $R == code* ]]; then ENV="$ENV CODE_INPUT=1 CODE_ENCODER=labse CODE_MODE=replace"; else ENV="$ENV CODE_INPUT="; fi
      F=; [[ $FILE != - ]] && F=data/instructions/$FILE
      PFX=${R}$([[ $TRACK == 1 ]] && echo _track); [[ $R == official ]] && PFX=official
      echo "[[ -f outputs/eval/$TAG/eval_info.json ]] || { env $ENV POLICY=$POL PREFIX=$PFX bash scripts/eval/run_instructions.sh $COND 25 $G \"\" $F > /dev/null 2>&1; [[ -f outputs/eval/$TAG/eval_info.json ]] && log \"$TAG done\" || log \"$TAG FAILED\"; }"
    done
    echo "log \"GPU $G queue finished\""
  } > outputs/logs/s9g$G.sh
}

# balance: GPU 0 tracking + first half of the suites, GPU 1 noise + second half
mapfile -t SUI < <(jobs_suites); H=$(( ${#SUI[@]} / 2 ))
{ jobs_track; printf '%s\n' "${SUI[@]:0:$H}"; } | runner 0
{ jobs_noise; printf '%s\n' "${SUI[@]:$H}"; } | runner 1
for G in 0 1; do bash -n outputs/logs/s9g$G.sh || exit 1; done
if [[ ${DRY:-0} == 1 ]]; then echo "dry run: $(grep -c run_instructions outputs/logs/s9g0.sh) + $(grep -c run_instructions outputs/logs/s9g1.sh) evaluations"; exit 0; fi
for G in 0 1; do tmux new -d -s s9g$G "bash outputs/logs/s9g$G.sh > outputs/logs/s9g$G.console 2>&1"; done
echo "started: $(tmux ls | cut -d: -f1 | tr '\n' ' ')"
