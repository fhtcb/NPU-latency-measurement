#!/usr/bin/env bash
# Online-builder step: package a Docker image and the pinned model into a
# self-contained offline directory with SHA-256 checksums.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KIT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck disable=SC1091
. "${KIT_DIR}/versions.env"

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || { echo "ERROR: required command not found: $1" >&2; exit 1; }
}

need_cmd docker
docker info >/dev/null 2>&1 || { echo "ERROR: Docker daemon is not usable by $(id -un)" >&2; exit 1; }

flavor="${1:-runtime}"
case "${flavor}" in
  runtime)
    image="${LOCAL_RUNTIME_IMAGE}"
    image_archive="images/vllm-ascend-runtime-${VLLM_ASCEND_VERSION}-${TARGET_PLATFORM#linux/}.tar.gz"
    ;;
  inline-model)
    image="${LOCAL_MODEL_IMAGE}"
    image_archive="images/vllm-ascend-model-${VLLM_ASCEND_VERSION}-${TARGET_PLATFORM#linux/}.tar.gz"
    ;;
  *)
    echo "Usage: bash $0 [runtime|inline-model]" >&2
    exit 2
    ;;
esac

arch="${TARGET_PLATFORM#linux/}"
bundle_dir="${BUNDLE_OUT:-${KIT_DIR}/dist/vllm-ascend-${VLLM_ASCEND_VERSION}-${arch}-${flavor}}"

if [ -e "${bundle_dir}" ]; then
  if [ -n "$(ls -A "${bundle_dir}" 2>/dev/null || true)" ]; then
    echo "ERROR: bundle directory already exists and is not empty: ${bundle_dir}" >&2
    echo "       Remove it manually or set BUNDLE_OUT to a fresh directory." >&2
    exit 1
  fi
else
  mkdir -p "${bundle_dir}"
fi

docker image inspect "${image}" >/dev/null 2>&1 \
  || { echo "ERROR: image ${image} not found; run 02_build_image.sh ${flavor} first" >&2; exit 1; }

actual_arch="$(docker image inspect --format '{{.Architecture}}' "${image}")"
[ "${actual_arch}" = "${arch}" ] \
  || { echo "ERROR: image architecture ${actual_arch} != expected ${arch}" >&2; exit 1; }

image_id="$(docker image inspect --format '{{.Id}}' "${image}")"
mkdir -p "${bundle_dir}/images" "${bundle_dir}/models"

echo "Exporting ${image} (${image_id}) to ${image_archive}"
if command -v pigz >/dev/null 2>&1; then
  docker save "${image}" | pigz -1 -c > "${bundle_dir}/${image_archive}.partial"
else
  docker save "${image}" | gzip -1 -c > "${bundle_dir}/${image_archive}.partial"
fi
mv "${bundle_dir}/${image_archive}.partial" "${bundle_dir}/${image_archive}"

model_archive=""
if [ "${flavor}" = "runtime" ]; then
  model_root="${MODEL_ROOT:-${KIT_DIR}/models}"
  model_dir="${model_root}/${MODEL_DIR_NAME}"
  [ -f "${model_dir}/config.json" ] \
    || { echo "ERROR: model directory ${model_dir} is incomplete; run 01_fetch_model.sh first (or set MODEL_ROOT)" >&2; exit 1; }
  model_archive="models/${MODEL_DIR_NAME}.tar"
  echo "Archiving model from ${model_root} (${MODEL_REPO_BYTES} bytes) to ${model_archive}"
  tar -C "${model_root}" -cf "${bundle_dir}/${model_archive}.partial" "${MODEL_DIR_NAME}"
  mv "${bundle_dir}/${model_archive}.partial" "${bundle_dir}/${model_archive}"
else
  echo "Inline-model flavor: weights are in the image; not creating a separate model archive."
fi

echo "Copying target-side scripts and documentation"
cp -a "${KIT_DIR}/scripts" "${bundle_dir}/scripts"
rm -rf "${bundle_dir}/scripts/__pycache__"
cp "${KIT_DIR}/README.md" "${bundle_dir}/README.md"
cp "${KIT_DIR}/TARGET_README.md" "${bundle_dir}/TARGET_README.md"
cp "${KIT_DIR}/VERSIONS.md" "${bundle_dir}/VERSIONS.md"
cp "${KIT_DIR}/model_manifest.json" "${bundle_dir}/model_manifest.json"
cp "${KIT_DIR}/versions.env" "${bundle_dir}/versions.env"
# Keep the non-weight build inputs with the bundle for auditability.
cp -a "${KIT_DIR}/container" "${bundle_dir}/container"
cp -a "${KIT_DIR}/docker" "${bundle_dir}/docker"
cp -a "${KIT_DIR}/tests" "${bundle_dir}/tests"
find "${bundle_dir}" -type d -name '__pycache__' -prune -exec rm -rf {} +

{
  cat "${KIT_DIR}/versions.env"
  cat <<EOF

# Export metadata (appended by 03_export_bundle.sh)
IMAGE_FLAVOR=${flavor}
IMAGE_ARCHIVE=${image_archive}
MODEL_ARCHIVE=${model_archive}
EXPORTED_IMAGE_ID=${image_id}
EOF
} > "${bundle_dir}/bundle.env"

(
  cd "${bundle_dir}"
  : > SHA256SUMS
  while IFS= read -r file; do
    sha256sum "${file}" >> SHA256SUMS
  done < <(find images models -type f | sort)
)

{
  printf 'Ascend offline bundle\n'
  printf 'created_at=%s\n' "$(date -Is)"
  printf 'flavor=%s\n' "${flavor}"
  printf 'target_platform=%s\n' "${TARGET_PLATFORM}"
  printf 'vllm_ascend=%s\n' "${VLLM_ASCEND_VERSION}"
  printf 'cann=%s\n' "${CANN_VERSION}"
  printf 'hdk_required=%s\n' "${HDK_REQUIRED}"
  printf 'image=%s\n' "${image}"
  printf 'image_id=%s\n' "${image_id}"
  printf 'image_archive=%s\n' "${image_archive}"
  printf 'model_archive=%s\n' "${model_archive}"
  printf 'model=%s\n' "${MODEL_ID}"
  printf 'model_revision=%s\n' "${MODEL_REVISION}"
  printf 'kit_version=%s\n' "${KIT_VERSION}"
} > "${bundle_dir}/BUNDLE_INFO.txt"

printf '\nBundle ready: %s\n' "${bundle_dir}"
printf 'Transfer the whole directory. On the target, run:\n'
printf '  bash scripts/00_inspect_target.sh\n'
printf '  bash scripts/10_load_target.sh\n'
printf '\nImage flavor: %s\n' "${flavor}"
du -sh "${bundle_dir}" 2>/dev/null || true
