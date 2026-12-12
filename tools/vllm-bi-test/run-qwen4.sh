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
# memcap.py (a pytest plugin in /opt/bi-test) caps each test process at 3 GiB
# of CUDA memory, well inside what CAI leaves free on the H100.
export PYTHONPATH=$PYTHONPATH:/opt/bi-test
export PYTEST_ADDOPTS="-p memcap"
LOGS=/data/logs
mkdir -p "$LOGS"
python3 /opt/bi-test/serve.py "$LOGS" "${PORT:-8080}" &
STEPS=${STEPS:-"env qsa-bi qsa-bi-nofix ple-bi qsa-ref"}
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

# The QSA test with the fix taken out of the installed package: it must FAIL,
# or the test does not see what it is for. The fix is restored afterwards.
qsa_nofix() {
  local a=$SITE/vllm/models/qwen4_exp/nvidia/ops/qsa.py
  local i=$SITE/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
  cp $a /tmp/qsa.py; cp $i /tmp/qsa_indexer.py
  python3 - "$a" "$i" <<'PY'
import sys
a, i = sys.argv[1:3]
s = open(a).read()
old = "    if envs.VLLM_BATCH_INVARIANT:\n        # One split at a tile width fixed per mode"
assert old in s; open(a, "w").write(s.replace(old, "    if False:\n        # One split at a tile width fixed per mode", 1))
s = open(i).read()
old = "    if envs.VLLM_BATCH_INVARIANT:\n        _batch_invariant_topk("
assert old in s; open(i, "w").write(s.replace(old, "    if False:\n        _batch_invariant_topk(", 1))
print("fix removed from", a, "and", i)
PY
  pytest -v -p no:cacheprovider models/qwen4_exp/test_qsa_batch_invariance.py -k "row_is_batch_invariant or selection_is_batch_invariant"
  local code=$?
  cp /tmp/qsa.py $a; cp /tmp/qsa_indexer.py $i
  # Inverted on purpose: a pass here means the test proves nothing.
  [ $code -ne 0 ]
}

run env envinfo
run qsa-bi pytest -v -p no:cacheprovider models/qwen4_exp/test_qsa_batch_invariance.py
run qsa-bi-nofix qsa_nofix
run ple-bi pytest -v -p no:cacheprovider models/qwen4_exp/test_ple.py -k batch_invariant
run qsa-ref pytest -v -p no:cacheprovider --timeout 1800 models/qwen4_exp/test_qsa_reference.py
status all done
wait
