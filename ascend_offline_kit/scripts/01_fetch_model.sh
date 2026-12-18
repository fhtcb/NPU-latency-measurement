#!/usr/bin/env bash
# Online-builder step: download the pinned model snapshot and verify it.
# This script needs Internet.  Do NOT copy its venv or cache into the target
# image; only the resulting model directory is transferred.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KIT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck disable=SC1091
. "${KIT_DIR}/versions.env"

PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "${PYTHON_BIN}" ]; then
  # On Git Bash, python3 may resolve to a non-working WindowsApps stub.  Pick
  # the first interpreter that actually starts, preferring python3 on Linux.
  for candidate in python3 python; do
    if command -v "${candidate}" >/dev/null 2>&1 && "${candidate}" -c 'import sys' >/dev/null 2>&1; then
      PYTHON_BIN="${candidate}"
      break
    fi
  done
fi
if [ -z "${PYTHON_BIN}" ]; then
  echo "ERROR: no working python3/python found" >&2
  exit 1
fi
"${PYTHON_BIN}" - <<'PY'
import sys
if sys.version_info < (3, 10):
    raise SystemExit("ERROR: Python >= 3.10 is required for the ModelScope download environment")
PY

MODEL_ROOT="${MODEL_ROOT:-${KIT_DIR}/models}"
MODEL_DIR="${MODEL_ROOT}/${MODEL_DIR_NAME}"
VENV_DIR="${VENV_DIR:-${KIT_DIR}/.venv-modelscope}"

# Check the filesystem that will actually hold the 57 GiB snapshot, not the
# small source checkout.  This matters when the model lives on a data disk.
mkdir -p "${MODEL_ROOT}"
available_kb="$(df -Pk "${MODEL_ROOT}" | awk 'NR==2 {print $4}')"
required_kb="$(( (MODEL_REPO_BYTES + 10 * 1024 * 1024 * 1024 + 1023) / 1024 ))"
if [ -n "${available_kb}" ] && [ "${available_kb}" -lt "${required_kb}" ]; then
  echo "ERROR: not enough free space under ${MODEL_ROOT}." >&2
  echo "       available=$((available_kb / 1024 / 1024)) GiB, required at least $((required_kb / 1024 / 1024)) GiB" >&2
  exit 1
fi

# A venv has bin/python on Linux and Scripts/python.exe on Windows/Git Bash.
if [ -x "${VENV_DIR}/bin/python" ]; then
  VENV_PY="${VENV_DIR}/bin/python"
elif [ -x "${VENV_DIR}/Scripts/python.exe" ]; then
  VENV_PY="${VENV_DIR}/Scripts/python.exe"
else
  echo "Creating downloader venv at ${VENV_DIR}"
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
  if [ -x "${VENV_DIR}/Scripts/python.exe" ]; then
    VENV_PY="${VENV_DIR}/Scripts/python.exe"
  else
    VENV_PY="${VENV_DIR}/bin/python"
  fi
  "${VENV_PY}" -m pip install --upgrade pip
  "${VENV_PY}" -m pip install "modelscope==${MODELSCOPE_VERSION}"
fi

echo "Model:    ${MODEL_ID}"
echo "Revision: ${MODEL_REVISION}"
echo "Source:   ${MODEL_SOURCE_URL}"
echo "Local:    ${MODEL_DIR}"

"${VENV_PY}" - "${MODEL_ID}" "${MODEL_REVISION}" "${MODEL_DIR}" <<'PY'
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
