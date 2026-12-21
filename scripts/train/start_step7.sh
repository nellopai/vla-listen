#!/bin/bash
# Step 7 mechanism ablation, unattended start on the remote machine: smoke test of the English-only code input,
# then one queue per GPU that waits until that GPU's step-7 language evaluations (tmux s7g*/s7zh*) are finished.
# codeen_s<seed> = codeaug with all-mpnet-base-v2 (English only) instead of LaBSE; same data, recipe and seeds.
# Each run: training + original, para1-3, de, it (run_step4.sh, SKIP_LP=1) + fr1-3, zh1-3 (run_new_languages.sh).
# Usage (from the repo root): CONDA_SH=... bash scripts/train/start_step7.sh      Log: outputs/logs/step7_start.log
set -euo pipefail
export CONDA_SH=${CONDA_SH:-~/miniconda3/etc/profile.d/conda.sh}
LOG=outputs/logs/step7_start.log; mkdir -p outputs/logs
log() { echo "$(date +%F' '%H:%M:%S) $*" | tee -a $LOG; }
fail() { log "ABORT: $*"; exit 1; }
trap 'fail "command failed (line $LINENO)"' ERR
log "start; code at commit $(git rev-parse --short HEAD 2>/dev/null || cat .synced_commit 2>/dev/null || echo unknown)"

GPU=${SMOKE_GPU:-1}
rm -rf outputs/train/codeen_smoke outputs/eval/codeen_smoke_*
CODE_INPUT=1 CODE_ENCODER=mpnet-en STEPS=20 P_ORIG=0.5 GPU=$GPU \
  bash scripts/train/train.sh codeen_smoke --seed=1 --log_freq=5 > /dev/null 2>&1 || fail "smoke training"
grep -q "\[code-input\] adapter attached: mpnet-en" outputs/logs/train_codeen_smoke.log || fail "English encoder not installed"
grep -q "\[code-input\] first prefix" outputs/logs/train_codeen_smoke.log || fail "code input not used in the prefix"
log "smoke training ok: $(grep -a -o 'step:20 .*' outputs/logs/train_codeen_smoke.log | grep -o -E 'loss:[0-9.]+|mem_gb:[0-9.]+' | tr '\n' ' ')"
CODE_INPUT=1 CODE_ENCODER=labse POLICY=outputs/train/codeen_smoke/checkpoints/000020/pretrained_model PREFIX=codeen_smoke \
  bash scripts/eval/run_instructions.sh de 25 $GPU '[0]' data/instructions/sets/de.json > /dev/null 2>&1 && fail "guard did not stop a LaBSE evaluation of a codeen checkpoint"
log "encoder guard ok (LaBSE evaluation of codeen refused)"
CODE_INPUT=1 CODE_ENCODER=mpnet-en POLICY=outputs/train/codeen_smoke/checkpoints/000020/pretrained_model PREFIX=codeen_smoke \
  bash scripts/eval/run_instructions.sh de 25 $GPU '[0]' data/instructions/sets/de.json > /dev/null 2>&1 || fail "smoke evaluation"
grep -q "adapter attached: mpnet-en" outputs/logs/codeen_smoke_goal_de_n25_t0.log || fail "evaluation did not use the English encoder"
log "smoke evaluation ok"
rm -rf outputs/train/codeen_smoke outputs/eval/codeen_smoke_*

q() {  # q GPU WAIT_SESSIONS RUNS...
  local g=$1 w=$2; shift 2
  tmux new -d -s s7ab$g -c "$PWD" "for s in $w; do while tmux has-session -t \$s 2>/dev/null; do sleep 120; done; done; \
    for r in $*; do CONDA_SH=$CONDA_SH SKIP_LP=1 GPU=$g bash scripts/train/run_step4.sh \$r; \
    CONDA_SH=$CONDA_SH GPU=$g bash scripts/eval/run_new_languages.sh \$r; done 2>&1 | tee -a outputs/logs/step7ab_gpu$g.console"
}
q 0 "s7g0 s7zh0" codeen_s2000
q 1 "s7g1 s7zh1" codeen_s1000 codeen_s3000
log "queues started (tmux s7ab0, s7ab1), each waits for its GPU's language evaluations"
