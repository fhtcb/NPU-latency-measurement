#!/usr/bin/env bash
# Source this file inside the container before invoking torch_npu / vLLM.
# The base image already ships CANN, so no package installation is performed.

for env_script in \
  /usr/local/Ascend/ascend-toolkit/set_env.sh \
  /usr/local/Ascend/nnal/atb/set_env.sh; do
  if [ -f "${env_script}" ]; then
    set +u
    # shellcheck disable=SC1090
    . "${env_script}" >/dev/null 2>&1 || true
    set -u
  fi
done

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
# Qwen3 MoE on vLLM-Ascend v0.9.1 is documented with the V1 engine enabled.
export VLLM_USE_V1=1
