#!/usr/bin/env bash
# Offline target step 4: start vLLM-Ascend inside the existing container.
# Environment variables (if exported on the host) are forwarded:
#   TP_SIZE, MAX_MODEL_LEN, MAX_NUM_SEQS, SERVED_MODEL_NAME, PORT,
#   PROFILE_DIR, MODEL_PATH, CUDAGRAPH_MODE
# Extra arguments are appended to the `vllm serve` command.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
. "${SCRIPT_DIR}/_common.sh"

require_running_container

env_args=()
for name in TP_SIZE MAX_MODEL_LEN MAX_NUM_SEQS SERVED_MODEL_NAME PORT PROFILE_DIR MODEL_PATH CUDAGRAPH_MODE; do
  if [ -n "${!name:-}" ]; then
    env_args+=(-e "${name}=${!name}")
  fi
done

docker exec "${env_args[@]}" "${CONTAINER_NAME}" bash -c '
  set -euo pipefail
  mkdir -p /workspace/logs
  nohup /opt/ascend-kit/bin/start_vllm.sh "$@" > /workspace/logs/vllm.log 2>&1 < /dev/null &
  echo "launcher_pid=$!"
' _ "$@"

sleep 2
printf '\nEarly server log:\n'
docker exec "${CONTAINER_NAME}" tail -n 20 /workspace/logs/vllm.log 2>/dev/null || true
printf '\nServer launch requested. Follow readiness with:\n'
printf '  docker exec %s tail -f /workspace/logs/vllm.log\n' "${CONTAINER_NAME}"
printf 'When it is ready:\n'
printf '  bash scripts/14_capture_profile.sh\n'
printf '  bash scripts/15_analyze_profile.sh\n'
