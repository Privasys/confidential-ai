#!/usr/bin/env bash
# CI variant of run.sh, for Dockerfile.ci: runs the line the PR adds to vLLM
# CI's B200 Batch Invariance job, as that job runs it (working directory
# /vllm-workspace, VLLM_WORKER_MULTIPROC_METHOD=spawn), in CI's own image.
# Then the bs1_vs_bsN cases again with the Qwen GDN warmup off, DeepGEMM off,
# and both, to separate those from the GPU. Each step's output goes to
# /data/logs/<step>.log and its result to /data/logs/status.json.
set -u
export HOME=/opt/home HF_HOME=/opt/home/.cache/huggingface
mkdir -p "$HOME"
LOGS=/data/logs
mkdir -p "$LOGS"
python3 /opt/bi-test/serve.py "$LOGS" "${PORT:-8080}" &

status() { # step state [exit]
  python3 - "$LOGS/status.json" "$1" "$2" "${3:-}" <<'PY'
import json, sys, time, os
path, step, state, code = sys.argv[1:5]
d = json.load(open(path)) if os.path.exists(path) else {}
d[step] = {"state": state, "exit": code, "at": time.strftime("%H:%M:%SZ", time.gmtime())}
json.dump(d, open(path, "w"), indent=1)
PY
}

run() { # step command...
  local step=$1; shift
  status "$step" running
  echo "\$ $*" > "$LOGS/$step.log"
  "$@" >> "$LOGS/$step.log" 2>&1
  status "$step" done "$?"
}

# The weights first, without the GPU, so this can run beside Confidential AI.
prefetch() {
  local m n
  for m in Qwen/Qwen3.5-0.8B ibm-granite/granite-3.1-1b-a400m-instruct; do
    for n in $(seq 1 100); do
      echo "$(date -u +%T) $m try $n"
      timeout 900 python3 -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1])" "$m" && break
      sleep 10
    done
  done
  du -sh "$HF_HOME"
}
status prefetch running
prefetch > "$LOGS/prefetch.log" 2>&1
status prefetch done "$?"

# Nothing starts until POST /go: Confidential AI must be stopped by then.
status go waiting
while [ ! -e /tmp/go ]; do sleep 3; done
gpu_free() {
  local used
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
  [[ "$used" =~ ^[0-9]+$ ]] && [ "$used" -lt 2000 ]
}
until gpu_free; do sleep 5; done
status go done 0

cd /vllm-workspace
export VLLM_WORKER_MULTIPROC_METHOD=spawn
# The image sets VLLM_GPU_SYNC_CHECK=error, a debug check that raises on any
# copy that may synchronise. In confidential-computing mode (this H100, not
# CI's B200) vLLM copies host to device from unpinned memory, so "error" kills
# the engine on the first request. "warn" logs it instead; no numeric effect.
export VLLM_GPU_SYNC_CHECK=warn
CI_TEST=tests/v1/determinism/test_batch_invariance.py

# The module the tests import, from the working directory pytest runs in.
WARMUP=$(python3 -c "import vllm.model_executor.warmup.qwen_triton_warmup as m; print(m.__file__)" 2>/dev/null)

run env bash -c 'nvidia-smi; python3 -c "import sys, vllm, torch, triton; print(sys.version); print(vllm.__version__, vllm.__file__); print(torch.__version__, torch.version.cuda, triton.__version__)"; pip list 2>/dev/null | grep -iE "^(vllm|torch|triton|flashinfer|deep|nvidia-cutlass)"; echo "warmup module: '"$WARMUP"'"; cat /vllm-workspace/.git/HEAD 2>/dev/null; git -C /vllm-workspace log --oneline -1 2>/dev/null'

# 1. The CI line, exactly. A hang (the Qwen GDN warmup hung on this H100 in
# confidential-computing mode before) ends after 40 minutes.
run ci-line timeout 40m env VLLM_TEST_MODEL=Qwen/Qwen3.5-0.8B pytest -v -s $CI_TEST -k 'bs1_vs_bsN or ragged_chunked_prefill or gdn'

nowarm() { # command...: with qwen_triton_warmup a no-op, restored after
  [ -n "$WARMUP" ] && [ -f "$WARMUP" ] || { echo "warmup module not found"; return 9; }
  # The image compiles bytecode at build: drop it, or the old code still runs.
  local pyc="$(dirname "$WARMUP")/__pycache__/qwen_triton_warmup.*.pyc"
  cp "$WARMUP" /tmp/qwen_triton_warmup.py
  printf '\n\ndef qwen_triton_warmup(runner, model_config):  # noqa: F811\n    return None\n' >> "$WARMUP"
  rm -f $pyc
  tail -3 "$WARMUP"
  "$@"
  local code=$?
  cp /tmp/qwen_triton_warmup.py "$WARMUP"
  rm -f $pyc
  return $code
}
BS1=(env VLLM_TEST_MODEL=Qwen/Qwen3.5-0.8B pytest -v -s $CI_TEST -k bs1_vs_bsN)
NODG=(env VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0)

# 2. bs1_vs_bsN without each difference from the earlier H100 image.
run bs1-nowarm nowarm timeout 30m "${BS1[@]}"
run bs1-nodg timeout 30m "${NODG[@]}" "${BS1[@]}"
run bs1-nowarm-nodg nowarm timeout 30m "${NODG[@]}" "${BS1[@]}"

status all done
wait
