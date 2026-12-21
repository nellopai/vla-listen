#!/bin/bash
# Restart of the remote queues (author asked on 2026-12-21 15:30 to pause all runs and restart at 20:00).
# GPU 0: the remaining Chinese evaluations (official, codeaug_s3000; finished sets are skipped), then the ablation
#        run codeen_s2000 (training, original/para/de/it, then fr/zh).
# GPU 1: ablation runs codeen_s1000 and codeen_s3000; in parallel the evening queue (LLM rollouts, Qwen3.5-9B).
# Usage (repo root): CONDA_SH=... bash scripts/train/start_restart.sh       Logs: outputs/logs/r20*.console
set -u
export CONDA_SH=${CONDA_SH:-~/pusht-vla-run/miniconda3/etc/profile.d/conda.sh}
tmux new -d -s r20g0 -c "$PWD" "export CONDA_SH=$CONDA_SH; bash -c 'SETS=\"zh1 zh2 zh3\" GPU=0 bash scripts/eval/run_new_languages.sh official codeaug_s3000; \
  SKIP_LP=1 GPU=0 bash scripts/train/run_step4.sh codeen_s2000; GPU=0 bash scripts/eval/run_new_languages.sh codeen_s2000' \
  >> outputs/logs/r20g0.console 2>&1"
tmux new -d -s r20g1 -c "$PWD" "export CONDA_SH=$CONDA_SH; bash -c 'for r in codeen_s1000 codeen_s3000; do SKIP_LP=1 GPU=1 bash scripts/train/run_step4.sh \$r; \
  GPU=1 bash scripts/eval/run_new_languages.sh \$r; done' >> outputs/logs/r20g1.console 2>&1"
tmux new -d -s r20ev -c "$PWD" "export CONDA_SH=$CONDA_SH; GPU=1 bash scripts/eval/start_evening.sh >> outputs/logs/r20ev.console 2>&1"
echo "$(date +%F' '%H:%M) restarted: r20g0, r20g1, r20ev" >> outputs/logs/restart.txt
