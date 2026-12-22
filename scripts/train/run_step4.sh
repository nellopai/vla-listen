#!/bin/bash
# Step 4 queue for one GPU: for each run, train, then evaluate it on all instruction conditions.
# Usage (one tmux session per GPU, from the repo root):
#   GPU=0 scripts/train/run_step4.sh aug_s1000 ctrl_s2000 aug_s3000
#   GPU=1 scripts/train/run_step4.sh ctrl_s1000 aug_s2000 ctrl_s3000
# Run names: aug_s<seed> (paraphrases, P_ORIG=0.5), ctrl_s<seed> (control, P_ORIG=1.0); step 5:
#   multi_s<seed> (German/Italian translations, P_ORIG=0.5; waits up to 16 h until the Italian ones are marked as reviewed)
#   div_s<seed> (32 diverse English paraphrases per task, P_ORIG=0.5)
#   code_s<seed>, codeaug_s<seed> (step 6: multilingual code input, see scripts/code_input; encoder from CODE_ENCODER)
# Each run is evaluated on original, para1-3, de, it (50 episodes per task) and on the four LIBERO-Para rollout
# sets (25 episodes per task).
# Resumable: a finished training (checkpoint present) or evaluation (eval_info.json present) is skipped.
# Stops before the next run (never mid-run) if outputs/logs/step4_STOP exists.
# Progress: outputs/logs/step4_gpu<GPU>.txt
set -euo pipefail
GPU=${GPU:-0}; STEPS=${STEPS:-5000}
CK=$(printf %06d $STEPS)
PROG=outputs/logs/step4_gpu$GPU.txt; mkdir -p outputs/logs
for RUN in "$@"; do
  if [[ -f outputs/logs/step4_STOP ]]; then  # written by the go/no-go gate in scripts/train/start_step4.sh
    echo "$(date +%F' '%H:%M) stop file found, not starting $RUN" >> $PROG; break
  fi
  MODE=${RUN%%_s*}; SEED=${RUN##*_s}
  POOL=data/instructions/train_paraphrases.json
  case $MODE in
    aug) P=0.5 ;;
    ctrl) P=1.0 ;;
    multi) P=0.5; POOL=data/instructions/train_translations.json ;;
    div) P=0.5; POOL=data/instructions/train_paraphrases_diverse.json ;;
    code) P=1.0 ;;      # step 6: multilingual code input, training sentences only
    codeaug) P=0.5 ;;   # step 6: multilingual code input, same data as aug (the input is the only difference)
    codeen) P=0.5 ;;    # step 7 ablation: as codeaug, English-only encoder (all-mpnet-base-v2) instead of LaBSE
    codee5) P=0.5 ;;    # step 8: as codeaug, second multilingual encoder (multilingual-e5-base) instead of LaBSE
    codehyb) P=0.5 ;;   # step 8: as codeaug, code tokens added to the words instead of replacing them
    *) echo "unknown run $RUN"; exit 1 ;;
  esac
  if [[ $MODE == code* ]]; then export CODE_INPUT=1; else unset CODE_INPUT; fi  # read by train and eval scripts
  case $MODE in codeen) export CODE_ENCODER=mpnet-en ;; codee5) export CODE_ENCODER=e5-base ;; *) export CODE_ENCODER=labse ;; esac
  if [[ $MODE == codehyb ]]; then export CODE_MODE=hybrid; else export CODE_MODE=replace; fi
  if [[ $MODE == multi ]]; then  # the Italian translations must be reviewed by the author first (wait up to 16 h)
    for i in $(seq 1 96); do
      grep -q "Italian: reviewed by the author" $POOL && break
      (( i == 1 )) && echo "$(date +%F' '%H:%M) $RUN waiting for the reviewed translations" >> $PROG
      sleep 600
    done
    if ! grep -q "Italian: reviewed by the author" $POOL; then
      echo "$(date +%F' '%H:%M) $RUN skipped: translations not reviewed" >> $PROG; continue
    fi
  fi
  POL=outputs/train/$RUN/checkpoints/$CK/pretrained_model
  if [[ ! -f $POL/model.safetensors ]]; then
    # shared machine: wait until NEED_GB of GPU memory is free (other users' jobs can arrive at any time)
    while (( $(nvidia-smi --id=$GPU --query-gpu=memory.free --format=csv,noheader,nounits) < ${NEED_GB:-0} * 1024 )); do
      [[ -z ${WAITED:-} ]] && echo "$(date +%F' '%H:%M) $RUN waiting for ${NEED_GB} GB free" >> $PROG; WAITED=1; sleep 300
    done; unset WAITED
    rm -rf outputs/train/$RUN  # incomplete run from a crash: lerobot-train refuses an existing output dir
    echo "$(date +%F' '%H:%M) $RUN train start" >> $PROG
    PARAPHRASES=$POOL P_ORIG=$P GPU=$GPU STEPS=$STEPS bash scripts/train/train.sh $RUN --seed=$SEED
  fi
  echo "$(date +%F' '%H:%M) $RUN trained" >> $PROG
  for COND in original para1 para2 para3 de it; do
    [[ -f outputs/eval/${RUN}_goal_${COND}_n50/eval_info.json ]] && continue
    FILE=; [[ $COND != original ]] && FILE=data/instructions/sets/$COND.json
    POLICY=$POL PREFIX=$RUN bash scripts/eval/run_instructions.sh $COND 50 $GPU "" $FILE
    echo "$(date +%F' '%H:%M) $RUN $COND done" >> $PROG
  done
  if [[ ${NEW_LANG:-0} == 1 ]]; then  # step 8: French and Chinese (25 episodes per task)
    for COND in fr1 fr2 fr3 zh1 zh2 zh3; do
      [[ -f outputs/eval/${RUN}_goal_${COND}_n25/eval_info.json ]] && continue
      POLICY=$POL PREFIX=$RUN bash scripts/eval/run_instructions.sh $COND 25 $GPU "" data/instructions/sets/$COND.json
      echo "$(date +%F' '%H:%M) $RUN $COND done" >> $PROG
    done
  fi
  [[ ${SKIP_LP:-0} == 1 ]] && continue  # step 7 ablation: languages only, no LIBERO-Para sets
  for F in data/instructions/libero_para/rollout_sets/lp_*.json; do
    S=$(basename $F .json)
    [[ -f outputs/eval/${RUN}_goal_${S}_n25/eval_info.json ]] && continue
    POLICY=$POL PREFIX=$RUN bash scripts/eval/run_instructions.sh $S 25 $GPU "" $F
    echo "$(date +%F' '%H:%M) $RUN $S done" >> $PROG
  done
done
echo "$(date +%F' '%H:%M) queue finished" >> $PROG
