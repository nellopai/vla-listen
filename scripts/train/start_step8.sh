#!/bin/bash
# Step 8 queues on the remote machine (2026-12-22), one tmux session per GPU, started from the repo root:
#   s8obj: LIBERO-Object no-harm check. No training needed: aug and codeaug were trained on all 40 LIBERO tasks
#          (Object with its original sentences only). Official, aug x3, codeaug x3 on the original Object
#          instructions, 50 episodes per task, GPU 0 (runs next to the LLM rollouts, ~6 GB each).
#   s8g0:  codehyb_s1000..3000 (code tokens added to the words), GPU 0
#   s8g1:  codee5_s1000..3000 (multilingual-e5-base instead of LaBSE), GPU 1
# Each training queue waits until NEED_GB of GPU memory is free (shared machine), runs a 20-step smoke test of its
# mode (train + one small evaluation) and starts the real runs only if it passed. Training waits for the rollout
# queues on its GPU (llmr0/llmr1, s8obj) to end; a crashed queue is retried twice (resumable).
# Evaluations per run: original, para1-3, de, it (50 episodes per task), fr1-3, zh1-3 (25); no LIBERO-Para sets.
# Usage: CONDA_SH=... bash scripts/train/start_step8.sh        Progress: outputs/logs/step4_gpu<GPU>.txt, step8.txt
set -uo pipefail
C=${CONDA_SH:?set CONDA_SH}
cd "$(dirname "$0")/../.."

cat > outputs/logs/s8obj.sh <<EOF
cd $PWD; export CONDA_SH=$C CODE_INPUT= SUITE=libero_object
log() { echo "\$(date +%F' '%H:%M) \$*" >> outputs/logs/step8.txt; }
bash scripts/eval/run_instructions.sh original 50 0 > /dev/null 2>&1; log "object official done"
for R in aug_s1000 aug_s2000 aug_s3000 codeaug_s1000 codeaug_s2000 codeaug_s3000; do
  [[ -f outputs/eval/\${R}_object_original_n50/eval_info.json ]] && continue
  if [[ \$R == code* ]]; then export CODE_INPUT=1 CODE_ENCODER=labse CODE_MODE=replace; else unset CODE_INPUT; fi
  POLICY=outputs/train/\$R/checkpoints/005000/pretrained_model PREFIX=\$R bash scripts/eval/run_instructions.sh original 50 0 > /dev/null 2>&1
  log "object \$R done"
done
log "object queue finished"
EOF

queue() {  # GPU MODE
  local G=$1 M=$2
  cat > outputs/logs/s8g$G.sh <<EOF
cd $PWD; export CONDA_SH=$C
log() { echo "\$(date +%F' '%H:%M) \$*" >> outputs/logs/step8.txt; }
# training (~29 GB) cannot share the GPU with rollouts (peaks ~17 GB): wait for our rollout queues on this GPU to end
while tmux has-session -t llmr$G 2>/dev/null || { [[ $G == 0 ]] && tmux has-session -t s8obj 2>/dev/null; } \
  || (( \$(nvidia-smi --id=$G --query-gpu=memory.free --format=csv,noheader,nounits) < 31 * 1024 )); do sleep 300; done
log "$M smoke start (GPU $G)"
export CODE_INPUT=1 CODE_ENCODER=$([[ $M == codee5 ]] && echo e5-base || echo labse) CODE_MODE=$([[ $M == codehyb ]] && echo hybrid || echo replace)
rm -rf outputs/train/${M}_smoke
GPU=$G STEPS=20 P_ORIG=0.5 PARAPHRASES=data/instructions/train_paraphrases.json bash scripts/train/train.sh ${M}_smoke --seed=1 > /dev/null 2>&1
POLICY=outputs/train/${M}_smoke/checkpoints/000020/pretrained_model PREFIX=${M}_smoke bash scripts/eval/run_instructions.sh de 25 $G "[0]" data/instructions/sets/de.json > /dev/null 2>&1
if [[ -f outputs/eval/${M}_smoke_goal_de_n25_t0/eval_info.json ]]; then log "$M smoke ok"; else log "$M smoke FAILED, queue not started"; exit 1; fi
for TRY in 1 2 3; do  # resumable: finished trainings and evaluations are skipped; retry after e.g. an out-of-memory crash
  GPU=$G NEED_GB=31 NEW_LANG=1 SKIP_LP=1 bash scripts/train/run_step4.sh ${M}_s1000 ${M}_s2000 ${M}_s3000 && break
  log "$M queue crashed (try \$TRY), retry in 10 min"; sleep 600
done
log "$M queue finished"
EOF
}
queue 0 codehyb
queue 1 codee5
for S in s8obj s8g0 s8g1; do
  tmux new -d -s $S "bash outputs/logs/$S.sh > outputs/logs/$S.console 2>&1"
done
echo "started: $(tmux ls | cut -d: -f1 | tr '\n' ' ')"
