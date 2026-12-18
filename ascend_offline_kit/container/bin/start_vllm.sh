#!/usr/bin/env bash
# Start the vLLM-Ascend OpenAI-compatible server with the Ascend PyTorch
# profiler endpoints enabled.  Run inside the offline container.
#
# Environment overrides:
#   MODEL_PATH        default /models/Qwen3-30B-A3B
#   SERVED_MODEL_NAME default qwen3
#   PORT              default 8000
#   TP_SIZE           default 2
#   MAX_MODEL_LEN     default 32768
#   MAX_NUM_SEQS      default 16
#   CUDAGRAPH_MODE    default FULL_DECODE_ONLY (set NONE for no graph capture)
#   PROFILE_DIR       default /workspace/profiles
#
# Extra arguments after the defaults are appended verbatim to `vllm serve`.
set -euo pipefail

# shellcheck disable=SC1091
. /opt/ascend-kit/env.sh

MODEL_PATH="${MODEL_PATH:-/models/Qwen3-30B-A3B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3}"
PORT="${PORT:-8000}"
TP_SIZE="${TP_SIZE:-2}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
CUDAGRAPH_MODE="${CUDAGRAPH_MODE:-FULL_DECODE_ONLY}"
PROFILE_DIR="${PROFILE_DIR:-/workspace/profiles}"

if [ ! -f "${MODEL_PATH}/config.json" ]; then
  echo "ERROR: model config not found at ${MODEL_PATH}/config.json." >&2
  echo "       For the runtime image, mount the model at /models/Qwen3-30B-A3B." >&2
  echo "       For the inline-model image, verify /models/Qwen3-30B-A3B is present." >&2
  exit 2
fi

mkdir -p "${PROFILE_DIR}"

PROFILER_CONFIG="$(
  python3 - "${PROFILE_DIR}" <<'PY'
import json
import sys

print(json.dumps({
    "profiler": "torch",
    "torch_profiler_dir": sys.argv[1],
    "torch_profiler_with_stack": False,
}, ensure_ascii=False))
PY
)"

cmd=(
  vllm serve "${MODEL_PATH}"
  --host 127.0.0.1
  --port "${PORT}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --trust-remote-code
  --tensor-parallel-size "${TP_SIZE}"
  --distributed_executor_backend mp
  --dtype bfloat16
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --no-enable-prefix-caching
  --compilation-config "{\"cudagraph_mode\": \"${CUDAGRAPH_MODE}\"}"
  --profiler-config "${PROFILER_CONFIG}"
)

# Qwen3-30B-A3B is a MoE model.  The v0.30 Qwen tutorial requires expert
# parallelism across NPUs for the online MoE deployment.
if [ "${TP_SIZE}" -gt 1 ]; then
  cmd+=(--enable-expert-parallel)
fi

cmd+=("$@")

echo "Running: ${cmd[*]}"
exec "${cmd[@]}"
