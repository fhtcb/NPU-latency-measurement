#!/usr/bin/env bash
# Offline target step 6: run the official torch_npu analysis, then summarize
# kernel_details.csv and op_statistic.csv with the bundled stdlib-only parser.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
. "${SCRIPT_DIR}/_common.sh"

require_running_container
PROFILE_DIR="${PROFILE_DIR:-/workspace/profiles}"
docker exec "${CONTAINER_NAME}" bash -c \
  'source /opt/ascend-kit/env.sh; python3 /opt/ascend-kit/bin/analyze_profiles.py --input "$1"' _ "${PROFILE_DIR}"
docker exec "${CONTAINER_NAME}" bash -c \
  'source /opt/ascend-kit/env.sh; python3 /opt/ascend-kit/bin/summarize_profile.py --input "$1" --output /workspace/reports/profile-summary' _ "${PROFILE_DIR}"

host_work="$(host_work_dir)"
printf '\nRaw profile data directory (in container): %s\n' "${PROFILE_DIR}"
printf 'Summary (host path): %s/reports/profile-summary/summary.md\n' "${host_work}"
