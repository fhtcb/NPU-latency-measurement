#!/usr/bin/env bash
# Online-builder step: download the pinned model snapshot and verify it.
# This script needs Internet.  Do NOT copy its venv or cache into the target
# image; only the resulting model directory is transferred.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KIT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck disable=SC1091
. "${KIT_DIR}/versions.env"

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || { echo "ERROR: required command not found: $1" >&2; exit 1; }
}

need_cmd python3
PYTHON_BIN="${PYTHON_BIN:-python3}"
"${PYTHON_BIN}" - <<'PY'
import sys
if sys.version_info < (3, 10):
    raise SystemExit("ERROR: Python >= 3.10 is required for the ModelScope download environment")
PY

MODEL_ROOT="${MODEL_ROOT:-${KIT_DIR}/models}"
MODEL_DIR="${MODEL_ROOT}/${MODEL_DIR_NAME}"
VENV_DIR="${VENV_DIR:-${KIT_DIR}/.venv-modelscope}"

available_kb="$(df -Pk "${KIT_DIR}" | awk 'NR==2 {print $4}')"
required_kb="$(( (MODEL_REPO_BYTES + 10 * 1024 * 1024 * 1024 + 1023) / 1024 ))"
if [ -n "${available_kb}" ] && [ "${available_kb}" -lt "${required_kb}" ]; then
  echo "ERROR: not enough free space under ${KIT_DIR}." >&2
  echo "       available=$((available_kb / 1024 / 1024)) GiB, required at least $((required_kb / 1024 / 1024)) GiB" >&2
  exit 1
fi

mkdir -p "${MODEL_ROOT}"
if [ ! -x "${VENV_DIR}/bin/python" ]; then
  echo "Creating downloader venv at ${VENV_DIR}"
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
  "${VENV_DIR}/bin/python" -m pip install --upgrade pip
  "${VENV_DIR}/bin/python" -m pip install "modelscope==${MODELSCOPE_VERSION}"
fi

echo "Model:    ${MODEL_ID}"
echo "Revision: ${MODEL_REVISION}"
echo "Source:   ${MODEL_SOURCE_URL}"
echo "Local:    ${MODEL_DIR}"

"${VENV_DIR}/bin/python" - "${MODEL_ID}" "${MODEL_REVISION}" "${MODEL_DIR}" <<'PY'
import sys
from modelscope.hub.snapshot_download import snapshot_download

model_id, revision, local_dir = sys.argv[1:4]
result = snapshot_download(
    model_id=model_id,
    revision=revision,
    local_dir=local_dir,
)
print(f"snapshot_download returned: {result}")
PY

echo
echo "Verifying all published weight shards (reads ~57 GiB from disk)..."
"${PYTHON_BIN}" "${SCRIPT_DIR}/verify_model.py" \
  --model-dir "${MODEL_DIR}" \
  --manifest "${KIT_DIR}/model_manifest.json"

echo
echo "Model snapshot verified: ${MODEL_DIR}"
echo "Next: bash ${SCRIPT_DIR}/02_build_image.sh runtime"
