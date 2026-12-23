#!/bin/bash
# LLM selection on the laptop CPU with llama.cpp (2026-12-23): a fair CPU number instead of PyTorch fp32.
# Same prompt text as llm_select.py (HF chat template, prompt v3, copy answer); the model runs in a local llama-server.
# Setup (outside the repo): build llama.cpp for CPU, convert the cached HF checkpoints with convert_hf_to_gguf.py
# (bf16) and llama-quantize to Q4_K_M. Paths below; 14 threads = physical cores of the laptop CPU (llama-bench: best
# of 6/8/14/22; 22 with hyperthreads is much slower).
# Runs: latency (100 warm calls, 100 distinct dev requests) for 4B and 2B, 40 candidates with and without prompt-cache reuse, 10 scene
# candidates; selection accuracy of the 4B Q4_K_M on the test sets without LIBERO-Para (does the quantization change
# the answers? compare with the bitsandbytes 4-bit run).
# Usage (repo root, env lerobot): bash scripts/text_fixes/llamacpp_cpu.sh     Log: outputs/logs/llamacpp_cpu.txt
set -uo pipefail
LC=${LLAMA_CPP:-$HOME/tools/llama.cpp}; G=${GGUF_DIR:-$HOME/tools/gguf}; T=${THREADS:-14}; PORT=8080
mkdir -p outputs/logs; LOG=outputs/logs/llamacpp_cpu.txt
log() { echo "$(date +%F' '%H:%M) $*" | tee -a $LOG; }

serve() {  # model file -> llama-server in the background, wait until healthy
  [[ -n ${SPID:-} ]] && kill $SPID 2>/dev/null && wait $SPID 2>/dev/null
  if curl -s 127.0.0.1:$PORT/health > /dev/null; then log "port $PORT already in use (another server?), stop"; exit 1; fi
  $LC/build/bin/llama-server -m $G/$1 -t $T -c 4096 -np 1 --host 127.0.0.1 --port $PORT > outputs/logs/llama-server.log 2>&1 &
  SPID=$!
  for i in $(seq 120); do curl -s 127.0.0.1:$PORT/health | grep -q ok && return; sleep 2; done
  log "server for $1 did not start"; exit 1
}
trap '[[ -n ${SPID:-} ]] && kill $SPID 2>/dev/null' EXIT
run() { python scripts/text_fixes/llm_select.py --backend llamacpp --answer text --server http://127.0.0.1:$PORT "$@" 2>&1 | tail -25 >> $LOG; }

for SIZE in 4B 2B; do
  serve qwen3.5-${SIZE,,}-q4_k_m.gguf
  for C in "" "--no-cache"; do
    log "$SIZE latency, 40 candidates $C"; run --model Qwen/Qwen3.5-$SIZE --tag q4km-cpu-t$T --latency $C
  done
  log "$SIZE latency, 10 scene candidates"; run --model Qwen/Qwen3.5-$SIZE --tag q4km-cpu-t$T --latency --candidates goal
done
serve qwen3.5-4b-q4_k_m.gguf
log "4B accuracy, test sets without LIBERO-Para"
run --model Qwen/Qwen3.5-4B --tag q4km-cpu-t$T --split test --skip libero_para_test
log "done"
