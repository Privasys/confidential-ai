#!/usr/bin/env bash
# gdn_only.sh <site-packages> on|off [align|noalign]: the installed vLLM with
# the GDN layers always on their batch-invariant kernels, whatever
# VLLM_BATCH_INVARIANT says. For measuring that part alone.
set -eu
V=$1/vllm
FILES="model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py v1/attention/backends/gdn_attn.py third_party/flash_linear_attention/ops/layernorm_guard.py"
for f in $FILES; do
  if [ "$2" = off ]; then cp "/tmp/gdn-only/$f" "$V/$f"; continue; fi
  mkdir -p "/tmp/gdn-only/$(dirname "$f")"
  cp "$V/$f" "/tmp/gdn-only/$f"
  sed -i 's/envs\.VLLM_BATCH_INVARIANT/True/g' "$V/$f"
done
if [ "$2" = on ]; then
  [ "$3" = align ] || sed -i 's/return FLA_CHUNK_SIZE if True else 1/return 1/' "$V/${FILES%% *}"
  grep -n "FLA_CHUNK_SIZE if True\|    return 1$" "$V/${FILES%% *}"
fi
