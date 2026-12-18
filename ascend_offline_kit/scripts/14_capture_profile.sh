#!/usr/bin/env bash
# Offline target step 5: send one request while /start_profile ... /stop_profile
# are active.  This captures prefill + decode + scheduler work and is intended
# for kernel-discovery, NOT as the decode-only calibration dataset.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
. "${SCRIPT_DIR}/_common.sh"

require_running_container
docker exec "${CONTAINER_NAME}" bash -lc \
  'source /opt/ascend-kit/env.sh; python3 /opt/ascend-kit/bin/capture_service_profile.py "$@"' _ "$@"
