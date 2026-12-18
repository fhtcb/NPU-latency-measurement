#!/usr/bin/env bash
# Offline target step 3: verify imports, visible NPU count and a tiny NPU tensor.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
. "${SCRIPT_DIR}/_common.sh"

require_running_container
docker exec "${CONTAINER_NAME}" bash -lc \
  'source /opt/ascend-kit/env.sh; mkdir -p /workspace/reports; python3 /opt/ascend-kit/bin/env_check.py --tensor-smoke --output /workspace/reports/env_check.json'
printf '\nRuntime verification requested. JSON report: %s/reports/env_check.json\n' "$(host_work_dir)"
