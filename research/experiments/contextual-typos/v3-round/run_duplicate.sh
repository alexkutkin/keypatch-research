#!/bin/bash
set -euo pipefail
LAB=$(cd "$(dirname "$0")"; pwd); cd "$LAB"
export PYTHONPATH="$LAB/vendor" HF_HOME="$LAB/cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4
S="$LAB/llama/llama-b13852/llama-server"
export LD_LIBRARY_PATH="$(dirname "$S")"
for TAG in "${@:-qwen}"; do
 "$S" -m "$LAB/$TAG/model.gguf" --host 127.0.0.1 --port 8734 -c 1536 -t 7 -tb 7 -ngl 0 -np 1 --reasoning-budget 0 > "$TAG-duplicate-server.log" 2>&1 &
 PID=$!
 trap 'kill "$PID" 2>/dev/null || true' EXIT
 for i in $(seq 1 100); do curl -fsS http://127.0.0.1:8734/health >/dev/null 2>&1 && break; sleep 1; done
 for stage in ${KP_STAGES:-dev test}; do
  python -u duplicate_judge.py "$stage" "$TAG" > "$TAG-duplicate-$stage.log" 2>&1
 done
 kill "$PID"; wait "$PID" || true
 trap - EXIT
done
