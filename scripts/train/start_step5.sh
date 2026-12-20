#!/bin/bash
# Step 5 C and D, unattended start on the remote machine: checks, smoke test, then both GPU queues.
# Usage (from the repo root): CONDA_SH=... bash scripts/train/start_step5.sh
# Log: outputs/logs/step5_start.log. Any failed check aborts before the queues start.
# Same recipe and checks as scripts/train/start_step4.sh; no go/no-go gate (the control arm is already known).
# Order: the three translated runs (C) first, the diverse-paraphrase runs (D) last (can be cancelled for step 6);
# translated runs wait in scripts/train/run_step4.sh until the Italian translations are marked as reviewed.
set -euo pipefail
export CONDA_SH=${CONDA_SH:-~/miniconda3/etc/profile.d/conda.sh}
LOG=outputs/logs/step5_start.log; mkdir -p outputs/logs
log() { echo "$(date +%F' '%H:%M:%S) $*" | tee -a $LOG; }
fail() { log "ABORT: $*"; exit 1; }
trap 'fail "command failed (line $LINENO)"' ERR

log "start; code at commit $(git rev-parse --short HEAD 2>/dev/null || cat .synced_commit 2>/dev/null || echo unknown)"
rm -f outputs/logs/step4_STOP

# 1. disk and GPUs (shared machine: require NEED_GB free per GPU, wait up to 2 h)
free_gb=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
(( free_gb >= 40 )) || fail "only ${free_gb} GB free, need 40"
log "disk: ${free_gb} GB free"
NEED_GB=${NEED_GB:-30}
for i in $(seq 1 24); do
  short=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk -v n=$((NEED_GB * 1024)) '$1 < n' | wc -l)
  (( short == 0 )) && break
  (( i == 24 )) && fail "$short GPU(s) still below ${NEED_GB} GB free after 2 h"
  log "waiting: $short GPU(s) below ${NEED_GB} GB free"; sleep 300
done
log "GPUs ok: free memory $(nvidia-smi --query-gpu=memory.free --format=csv,noheader | tr '\n' ' ')"

# 2. training pools parse and pass the leak check
source "$CONDA_SH"; conda activate libero
for p in train_translations train_paraphrases_diverse; do
  python scripts/train/check_train_paraphrases.py --pool data/instructions/$p.json >> $LOG 2>&1 || fail "leak check $p"
done
log "leak checks ok"

# 3. smoke test: 20 training steps with the diverse pool, then one evaluation batch
rm -rf outputs/train/smoke outputs/eval/smoke_*
PARAPHRASES=data/instructions/train_paraphrases_diverse.json STEPS=20 P_ORIG=0.5 GPU=0 \
  bash scripts/train/train.sh smoke --seed=1 --log_freq=5 > /dev/null 2>&1 || fail "smoke training"
grep -q "\[paraphrase-aug\] after 1 batches" outputs/logs/train_smoke.log || fail "augmentation did not fire"
grep -q "320 paraphrases" outputs/logs/train_smoke.log || fail "diverse pool not loaded (expected 320 paraphrases)"
log "smoke training ok: $(grep -a -o 'step:20 .*' outputs/logs/train_smoke.log | grep -o -E 'loss:[0-9.]+|updt_s:[0-9.]+|mem_gb:[0-9.]+' | tr '\n' ' ')"
POLICY=outputs/train/smoke/checkpoints/000020/pretrained_model PREFIX=smoke \
  bash scripts/eval/run_instructions.sh para1 25 0 '[0]' data/instructions/sets/para1.json > /dev/null 2>&1 || fail "smoke evaluation"
[[ -f outputs/eval/smoke_goal_para1_n25_t0/eval_info.json ]] || fail "smoke evaluation wrote no eval_info.json"
log "smoke evaluation ok"
rm -rf outputs/train/smoke outputs/eval/smoke_*

# 4. queues, one tmux session per GPU (tmux does not inherit this shell's environment: pass CONDA_SH explicitly)
tmux new -d -s s5g0 -c "$PWD" "CONDA_SH=$CONDA_SH GPU=0 bash scripts/train/run_step4.sh multi_s1000 multi_s3000 div_s2000 2>&1 | tee -a outputs/logs/step4_gpu0.console"
tmux new -d -s s5g1 -c "$PWD" "CONDA_SH=$CONDA_SH GPU=1 bash scripts/train/run_step4.sh multi_s2000 div_s1000 div_s3000 2>&1 | tee -a outputs/logs/step4_gpu1.console"
log "queues started (tmux s5g0, s5g1)"
