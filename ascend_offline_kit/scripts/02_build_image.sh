#!/usr/bin/env bash
# Online-builder step.  Builds either:
#   runtime       official vLLM-Ascend image + profiling helpers (recommended)
#   inline-model  runtime image + Qwen3-30B-A3B weights in one image
# The build only uses COPY.  BuildKit/buildx is required.  A Docker host with
# network access is assumed; Linux and Windows Docker Desktop (x86_64 + buildx)
# can both assemble the arm64 image.  The running container must still be
# validated on the target Ascend host.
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
docker buildx version >/dev/null 2>&1 || { echo "ERROR: docker buildx is required" >&2; exit 1; }

flavor="${1:-runtime}"
case "${flavor}" in
  runtime|inline-model) ;;
  *) echo "Usage: bash $0 [runtime|inline-model]" >&2; exit 2 ;;
esac

case "${TARGET_PLATFORM}" in
  linux/arm64|linux/amd64) ;;
  *) echo "ERROR: unsupported TARGET_PLATFORM=${TARGET_PLATFORM}" >&2; exit 2 ;;
esac
arch="${TARGET_PLATFORM#linux/}"

mkdir -p "${KIT_DIR}/build"

echo "Kit lock: vLLM-Ascend ${VLLM_ASCEND_VERSION}, image base ${BASE_IMAGE_REF}"
echo "Target platform: ${TARGET_PLATFORM}"
echo "NOTE: base image and model must match the target host architecture."

buildx_args=(
  buildx build
  --platform "${TARGET_PLATFORM}"
  --load
  # Keep the exported image a single-platform manifest for simple offline
  # docker save/load across Docker versions.
  --provenance=false
)

if [ "${flavor}" = "runtime" ]; then
  image="${LOCAL_RUNTIME_IMAGE}"
  echo "Building runtime image: ${image}"
  docker "${buildx_args[@]}" \
    --build-arg "BASE_IMAGE=${BASE_IMAGE_REF}" \
    --build-arg "KIT_VERSION=${KIT_VERSION}" \
    --build-arg "VLLM_VERSION=${VLLM_VERSION}" \
    --build-arg "VLLM_ASCEND_VERSION=${VLLM_ASCEND_VERSION}" \
    --build-arg "CANN_VERSION=${CANN_VERSION}" \
    --tag "${image}" \
    --file "${KIT_DIR}/container/Dockerfile.runtime" \
    "${KIT_DIR}/container"
else
  image="${LOCAL_MODEL_IMAGE}"
  if ! docker image inspect "${LOCAL_RUNTIME_IMAGE}" >/dev/null 2>&1; then
    echo "Runtime image not present; building it first."
    bash "${SCRIPT_DIR}/02_build_image.sh" runtime
  fi

  model_dir="${KIT_DIR}/models/${MODEL_DIR_NAME}"
  [ -f "${model_dir}/model.safetensors.index.json" ] \
    || { echo "ERROR: model not found at ${model_dir}; run 01_fetch_model.sh first" >&2; exit 1; }
  shopt -s nullglob
  shards=("${model_dir}"/*.safetensors)
  shopt -u nullglob
  [ "${#shards[@]}" -eq 16 ] \
    || { echo "ERROR: expected 16 safetensors shards in ${model_dir}, found ${#shards[@]}" >&2; exit 1; }
  if [ "${VERIFY_WEIGHT_HASHES:-0}" = "1" ]; then
    python3 "${SCRIPT_DIR}/verify_model.py" --model-dir "${model_dir}" --manifest "${KIT_DIR}/model_manifest.json"
  fi

  echo "Building inline-model image: ${image}"
  echo "This sends ~57 GiB of model weights to BuildKit and creates a very large layer."
  docker "${buildx_args[@]}" \
    --build-arg "RUNTIME_IMAGE=${LOCAL_RUNTIME_IMAGE}" \
    --build-arg "KIT_VERSION=${KIT_VERSION}" \
    --build-arg "MODEL_ID=${MODEL_ID}" \
    --build-arg "MODEL_REVISION=${MODEL_REVISION}" \
    --tag "${image}" \
    --file "${KIT_DIR}/docker/Dockerfile.model" \
    "${KIT_DIR}/models"
fi

actual_arch="$(docker image inspect --format '{{.Architecture}}' "${image}")"
if [ "${actual_arch}" != "${arch}" ]; then
  echo "ERROR: built image architecture is ${actual_arch}, expected ${arch}" >&2
  exit 1
fi
image_id="$(docker image inspect --format '{{.Id}}' "${image}")"
printf 'Built %s\n  image id: %s\n  architecture: %s\n' "${image}" "${image_id}" "${actual_arch}"

{
  printf 'built_at=%s\n' "$(date -Is)"
  printf 'flavor=%s\n' "${flavor}"
  printf 'image=%s\n' "${image}"
  printf 'image_id=%s\n' "${image_id}"
  printf 'architecture=%s\n' "${actual_arch}"
  printf 'base_image=%s\n' "${BASE_IMAGE_REF}"
  printf 'vllm_ascend=%s\n' "${VLLM_ASCEND_VERSION}"
  printf 'cann=%s\n' "${CANN_VERSION}"
  printf 'target_platform=%s\n' "${TARGET_PLATFORM}"
  printf 'kit_version=%s\n' "${KIT_VERSION}"
} > "${KIT_DIR}/build/${flavor}-image.txt"
printf 'Build record: %s\n' "${KIT_DIR}/build/${flavor}-image.txt"
