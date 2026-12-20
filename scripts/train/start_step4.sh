#!/bin/bash
# Step 4, unattended start on the remote machine: checks, smoke tests, then both GPU queues and the go/no-go gate.
# Usage (from the repo root): CONDA_SH=... bash scripts/train/start_step4.sh
# Log: outputs/logs/step4_start.log. Any failed check aborts before the queues start.
#
# Go/no-go gate (fixed before any step-4 result): when ctrl_s1000 has been evaluated on the original instructions,
# success below GATE_PCT (80%; official checkpoint 88.4%, 95% CI [85.3, 90.9]) means continued training itself
# hurts. Then outputs/logs/step4_STOP is written: the queues finish their current run and start no further seeds.
set -euo pipefail
export CONDA_SH=${CONDA_SH:-~/miniconda3/etc/profile.d/conda.sh}
GATE_PCT=${GATE_PCT:-80}
LOG=outputs/logs/step4_start.log; mkdir -p outputs/logs
log() { echo "$(date +%F' '%H:%M:%S) $*" | tee -a $LOG; }
fail() { log "ABORT: $*"; exit 1; }
trap 'fail "command failed (line $LINENO)"' ERR

log "start; code at commit $(git rev-parse --short HEAD 2>/dev/null || cat .synced_commit 2>/dev/null || echo unknown)"
rm -f outputs/logs/step4_STOP

# 1. disk and GPUs
free_gb=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
(( free_gb >= 40 )) || fail "only ${free_gb} GB free, need 40"
log "disk: ${free_gb} GB free"
# The machine is shared: other processes may hold some GPU memory. Require NEED_GB free per GPU (one full
# fine-tuning run at batch 32, estimated 20-25 GB, plus the evaluation afterwards), not an empty GPU.
NEED_GB=${NEED_GB:-30}
for i in $(seq 1 24); do  # wait up to 2 h
  short=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk -v n=$((NEED_GB * 1024)) '$1 < n' | wc -l)
  (( short == 0 )) && break
  (( i == 24 )) && fail "$short GPU(s) still below ${NEED_GB} GB free after 2 h"
  log "waiting: $short GPU(s) below ${NEED_GB} GB free"; sleep 300
done
log "GPUs ok: free memory $(nvidia-smi --query-gpu=memory.free --format=csv,noheader | tr '\n' ' ')"

# 2. dataset
source "$CONDA_SH"; conda activate libero
python -c "from lerobot.datasets.lerobot_dataset import LeRobotDataset as D; d = D('lerobot/libero'); print(len(d), 'frames')" \
  >> $LOG 2>&1 || fail "dataset download"
log "dataset ready"

# 3. smoke test: 20 training steps, then one evaluation batch with the smoke checkpoint
rm -rf outputs/train/smoke outputs/eval/smoke_*
STEPS=20 P_ORIG=0.5 GPU=0 bash scripts/train/train.sh smoke --seed=1 --log_freq=5 > /dev/null 2>&1 || fail "smoke training"
grep -q "\[paraphrase-aug\] after 1 batches" outputs/logs/train_smoke.log || fail "augmentation did not fire"
log "smoke training ok: $(grep -a -o 'step:20 .*' outputs/logs/train_smoke.log | grep -o -E 'loss:[0-9.]+|updt_s:[0-9.]+|mem_gb:[0-9.]+' | tr '\n' ' ')"
POLICY=outputs/train/smoke/checkpoints/000020/pretrained_model PREFIX=smoke \
  bash scripts/eval/run_instructions.sh para1 25 0 '[0]' data/instructions/sets/para1.json > /dev/null 2>&1 || fail "smoke evaluation"
[[ -f outputs/eval/smoke_goal_para1_n25_t0/eval_info.json ]] || fail "smoke evaluation wrote no eval_info.json"
log "smoke evaluation ok: $(python -c "import json; print(json.load(open('outputs/eval/smoke_goal_para1_n25_t0/eval_info.json'))['overall']['pc_success'])")% on task 0 (untrained-for-this, just a load check)"
rm -rf outputs/train/smoke outputs/eval/smoke_*

# 4. queues, one tmux session per GPU, seed 1000 of both arms first
# (tmux sessions do not inherit this shell's environment: pass CONDA_SH explicitly)
tmux new -d -s s4g0 -c "$PWD" "CONDA_SH=$CONDA_SH GPU=0 bash scripts/train/run_step4.sh aug_s1000 ctrl_s2000 aug_s3000 2>&1 | tee -a outputs/logs/step4_gpu0.console"
tmux new -d -s s4g1 -c "$PWD" "CONDA_SH=$CONDA_SH GPU=1 bash scripts/train/run_step4.sh ctrl_s1000 aug_s2000 ctrl_s3000 2>&1 | tee -a outputs/logs/step4_gpu1.console"
log "queues started (tmux s4g0, s4g1)"

# 5. go/no-go gate on ctrl_s1000 / original
trap - ERR
F=outputs/eval/ctrl_s1000_goal_original_n50/eval_info.json
until [[ -f $F ]]; do sleep 300; done
pct=$(python -c "import json; print(json.load(open('$F'))['overall']['pc_success'])")
if python -c "import sys; sys.exit(0 if $pct >= $GATE_PCT else 1)"; then
  log "gate passed: ctrl_s1000 original ${pct}% >= ${GATE_PCT}%"
else
  touch outputs/logs/step4_STOP
  log "gate FAILED: ctrl_s1000 original ${pct}% < ${GATE_PCT}%; step4_STOP written, no further seeds"
fi
