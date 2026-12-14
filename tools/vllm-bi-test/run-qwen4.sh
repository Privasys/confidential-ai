#!/usr/bin/env bash
# Runs the Qwen4 batch-invariance kernel tests once, each step's output in
# /data/logs/<step>.log and its result in /data/logs/status.json, then keeps
# serving the logs. Runs beside Confidential AI: nothing here loads a model.
set -u
export HOME=/opt/home
mkdir -p "$HOME"
# tests/ imports tests.utils; the source copy of vllm/ was removed in the
# image, so `import vllm` resolves to the patched installed package.
export PYTHONPATH=/opt/vllm-src
export PYTHONSAFEPATH=1
# memcap.py (a pytest plugin in /opt/bi-test) caps each test process's CUDA
# memory. The GPU steps start only once the GPU is free (waitgpu), so the
# default cap is the whole card; set QWEN4_TEST_GPU_GIB to run beside an app.
export PYTHONPATH=$PYTHONPATH:/opt/bi-test
export PYTEST_ADDOPTS="-p memcap"
export QWEN4_TEST_GPU_GIB=${QWEN4_TEST_GPU_GIB:-200}
export HF_HOME=/opt/home/.cache/huggingface
M4=Qwen/Qwen4-35B-A3B-FP8
LOGS=/data/logs
mkdir -p "$LOGS"
python3 /opt/bi-test/serve.py "$LOGS" "${PORT:-8080}" &
STEPS=${STEPS:-"env prefetch waitgpu qsa-bi qsa-bi-nofix ple-bi qsa-ref bi-suite"}
SITE=/usr/local/lib/python3.12/dist-packages
cd /opt/vllm-src/tests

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
  case " $STEPS " in *" $step "*) ;; *) return ;; esac
  status "$step" running
  echo "\$ $*" > "$LOGS/$step.log"
  "$@" >> "$LOGS/$step.log" 2>&1
  status "$step" done "$?"
}

envinfo() {
  nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv
  python3 -c "import torch, vllm, triton; print('torch', torch.__version__, 'vllm', vllm.__version__, 'triton', triton.__version__, 'cuda', torch.cuda.is_available())"
  echo "tests from $(cat /opt/vllm-src/TESTS_COMMIT)"
}

# The weights first, without the GPU, so this can run beside Confidential AI:
# the revision production serves, weights and configs only (prefetch.py).
M4_REV=96ea0a8503cae69ab63ba4710bce595e50d2998e
prefetch() {
  python3 /opt/bi-test/prefetch.py "$M4" "$M4_REV" "$LOGS/m4-path"
}

# Nothing on the GPU until it is free: Confidential AI must be stopped by then.
waitgpu() {
  for _ in $(seq 1 360); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    echo "$(date -u +%H:%M:%S) GPU memory used: ${used} MiB"
    [ "${used:-99999}" -lt 4000 ] && return 0
    sleep 30
  done
  return 1
}

# The QSA test with the fix taken out of the installed package: it must FAIL,
# or the test does not see what it is for. The fix is restored afterwards.
qsa_nofix() {
  local a=$SITE/vllm/models/qwen4_exp/nvidia/ops/qsa.py
  local i=$SITE/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
  cp $a /tmp/qsa.py; cp $i /tmp/qsa_indexer.py
  python3 /opt/bi-test/nofix.py "$a" "$i" || return 9
  pytest -v -p no:cacheprovider models/qwen4_exp/test_qsa_batch_invariance.py
  local code=$?
  cp /tmp/qsa.py $a; cp /tmp/qsa_indexer.py $i
  # Inverted on purpose: a pass here means the test proves nothing.
  [ $code -ne 0 ]
}

run env envinfo
run prefetch prefetch
run waitgpu waitgpu
run qsa-bi pytest -v -p no:cacheprovider models/qwen4_exp/test_qsa_batch_invariance.py
run qsa-bi-nofix qsa_nofix
run ple-bi pytest -v -p no:cacheprovider models/qwen4_exp/test_ple.py -k batch_invariant
run qsa-ref pytest -v -p no:cacheprovider --timeout 1800 models/qwen4_exp/test_qsa_reference.py
run bi-suite env VLLM_TEST_MODEL="$(cat $LOGS/m4-path)" HF_HUB_OFFLINE=1 VLLM_GPU_MEMORY_UTILIZATION=0.85 pytest -v -s -p no:cacheprovider --timeout 3600 v1/determinism/test_batch_invariance.py
# Throughput on the same image: batch invariance with the GDN prefill on
# Triton/FLA (before vllm#74065), on FlashInfer (with it), and without batch
# invariance as the reference.
run bench-bi-triton bash /opt/bi-test/bench-qwen4.sh bi-triton --gdn-prefill-backend triton
run bench-bi-flashinfer bash /opt/bi-test/bench-qwen4.sh bi-flashinfer
run bench-nobi env VLLM_BATCH_INVARIANT=0 bash /opt/bi-test/bench-qwen4.sh nobi
# Cohere Transcribe 2 nano beside Confidential AI (no batch invariance).
run transcribe python3 /opt/bi-test/transcribe-check.py "$LOGS"
status all done
wait
