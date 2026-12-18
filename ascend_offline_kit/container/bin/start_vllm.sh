#!/usr/bin/env bash
# Start the vLLM-Ascend v0.9.1 OpenAI-compatible server with the Ascend
# PyTorch profiler endpoints enabled.  Run inside the offline container.
#
# v0.9.1 is deliberately different from newer vLLM-Ascend releases:
#   * the profiler is enabled by VLLM_TORCH_PROFILER_DIR, not --profiler-config;
#   * the official Qwen3-30B-A3B tutorial uses VLLM_USE_V1=1 and TP >= 4 on
#     32 GB Atlas A2 cards;
#   * no expert-parallel / compilation-config flags are forced here.
#
# Environment overrides:
#   MODEL_PATH        default /models/Qwen3-30B-A3B
#   SERVED_MODEL_NAME default qwen3
#   PORT              default 8000
#   TP_SIZE           default 4 (required minimum for 32 GB A2)
#   MAX_MODEL_LEN     default 32768
#   MAX_NUM_SEQS      default 16
#   PROFILE_DIR       default /workspace/profiles
#
# Extra arguments after the defaults are appended verbatim to `vllm serve`.
set -euo pipefail

# shellcheck disable=SC1091
. /opt/ascend-kit/env.sh

MODEL_PATH="${MODEL_PATH:-/models/Qwen3-30B-A3B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3}"
PORT="${PORT:-8000}"
TP_SIZE="${TP_SIZE:-4}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
PROFILE_DIR="${PROFILE_DIR:-/workspace/profiles}"

if [ ! -f "${MODEL_PATH}/config.json" ]; then
  echo "ERROR: model config not found at ${MODEL_PATH}/config.json." >&2
  echo "       For the runtime image, mount the model at /models/Qwen3-30B-A3B." >&2
  echo "       For the inline-model image, verify /models/Qwen3-30B-A3B is present." >&2
  exit 2
fi

mkdir -p "${PROFILE_DIR}"

# vLLM-Ascend v0.9.1 enables both /start_profile and /stop_profile from this
# environment variable.  The Ascend worker uses torch_npu.profiler underneath.
export VLLM_TORCH_PROFILER_DIR="${PROFILE_DIR}"
export VLLM_USE_V1=1
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-max_split_size_mb:256}"

cmd=(
  vllm serve "${MODEL_PATH}"
  --host 127.0.0.1
  --port "${PORT}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --tensor-parallel-size "${TP_SIZE}"
  --dtype bfloat16
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --no-enable-prefix-caching
)

cmd+=("$@")

echo "Running: ${cmd[*]}"
echo "VLLM_TORCH_PROFILER_DIR=${VLLM_TORCH_PROFILER_DIR} VLLM_USE_V1=${VLLM_USE_V1} TP_SIZE=${TP_SIZE}"
exec "${cmd[@]}"
