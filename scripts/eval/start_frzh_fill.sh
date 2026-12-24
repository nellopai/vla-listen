#!/bin/bash
# Fill the two empty French/Chinese cells of the main table (planned 2026-12-23), no training:
#   lookup: official checkpoint on the sentences the lookup returns for fr1-3, zh1-3 (make_lookup_sets.py)
#   multi:  the step-5 checkpoints trained on German/Italian translations (multi_s1000-3000) on fr1-3, zh1-3
# 25 episodes per task, as the other step-7 rollouts. Each GPU waits until its step-9 queue (s9g<GPU>) has ended.
#   GPU 0: lookup (6 sets) + multi_s1000;  GPU 1: multi_s2000 + multi_s3000      (12 + 12 evaluations, ~3 h)
# Usage (repo root, remote): CONDA_SH=... bash scripts/eval/start_frzh_fill.sh    Progress: outputs/logs/lookup_gpu0.txt,
# outputs/logs/step7_gpu<GPU>.txt
set -uo pipefail
C=${CONDA_SH:?set CONDA_SH}
cd "$(dirname "$0")/../.."
wait_s9() { echo "while tmux has-session -t =s9g$1 2>/dev/null || (( \$(nvidia-smi --id=$1 --query-gpu=memory.free --format=csv,noheader,nounits) < 20 * 1024 )); do sleep 300; done"; }
tmux new -d -s fillg0 "export CONDA_SH=$C; $(wait_s9 0); GPU=0 bash scripts/eval/run_lookup_sets.sh fr1 fr2 fr3 zh1 zh2 zh3; GPU=0 bash scripts/eval/run_new_languages.sh multi_s1000"
tmux new -d -s fillg1 "export CONDA_SH=$C; $(wait_s9 1); GPU=1 bash scripts/eval/run_new_languages.sh multi_s2000 multi_s3000"
echo "started: $(tmux ls | cut -d: -f1 | tr '\n' ' ')"
