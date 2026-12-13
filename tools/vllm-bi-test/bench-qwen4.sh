#!/usr/bin/env bash
# One Qwen4 server, three `vllm bench serve` loads; argv: label, then extra
# server args. VLLM_BATCH_INVARIANT comes from the caller's environment.
# The server flags follow production (internal/models/manager.go) at a
# 16k context. Runs only with the GPU free (after waitgpu).
set -u
export HF_HUB_OFFLINE=1
label=$1; shift
model=$(cat /data/logs/m4-path)
port=8100
vllm serve "$model" --served-model-name q4 --seed 0 --tensor-parallel-size 1 \
  --max-model-len 16384 --max-num-batched-tokens 16384 --enable-chunked-prefill \
  --gpu-memory-utilization 0.85 --kv-cache-dtype fp8 --max-num-seqs 64 \
  --language-model-only --tokenizer /opt/qwen4-tokenizer \
  --no-enable-log-requests --host 127.0.0.1 --port $port "$@" \
  > "/data/logs/server-$label.log" 2>&1 &
pid=$!
for _ in $(seq 1 180); do
  curl -fs "http://127.0.0.1:$port/health" >/dev/null && break
  kill -0 $pid 2>/dev/null || { echo "server exited"; tail -40 "/data/logs/server-$label.log"; exit 1; }
  sleep 10
done
curl -fs "http://127.0.0.1:$port/health" >/dev/null || { echo "server not ready"; kill $pid; exit 1; }
grep -m1 "GDN prefill kernel" "/data/logs/server-$label.log"
echo "batch invariant: ${VLLM_BATCH_INVARIANT:-unset}"
b() { # name input output concurrency prompts warmups
  echo "### $1: $2 in / $3 out, concurrency $4"
  vllm bench serve --model q4 --tokenizer /opt/qwen4-tokenizer --dataset-name random \
    --host 127.0.0.1 --port $port --ignore-eos --seed 0 \
    --random-input-len "$2" --random-output-len "$3" --max-concurrency "$4" \
    --num-prompts "$5" --num-warmups "$6" 2>&1 | sed -n '/Serving Benchmark Result/,/^=\+$/p'
}
b prefill 8192 1 4 32 4
b decode-c1 1024 256 1 8 2
b mixed-c16 1024 256 16 64 4
kill $pid; wait $pid 2>/dev/null
exit 0
