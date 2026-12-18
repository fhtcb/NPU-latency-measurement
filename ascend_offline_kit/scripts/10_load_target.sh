#!/usr/bin/env bash
# Offline target step 1: verify the bundle, load the Docker image, and (for
# the runtime flavor) unpack the separate model archive.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
. "${SCRIPT_DIR}/_common.sh"

need_cmd docker
docker info >/dev/null 2>&1 || die "Docker daemon is not usable by $(id -un)"
[ -n "${IMAGE_ARCHIVE:-}" ] || die "IMAGE_ARCHIVE is not defined; run this from an exported bundle"
[ -f "${BUNDLE_DIR}/${IMAGE_ARCHIVE}" ] || die "image archive missing: ${BUNDLE_DIR}/${IMAGE_ARCHIVE}"

host_machine="$(uname -m)"
case "${host_machine}" in
  x86_64|amd64) host_platform="linux/amd64" ;;
  aarch64|arm64) host_platform="linux/arm64" ;;
  *) die "unsupported host architecture: ${host_machine}" ;;
esac
[ "${host_platform}" = "${TARGET_PLATFORM}" ] \
  || die "host platform ${host_platform} does not match image platform ${TARGET_PLATFORM}"

if [ "${VERIFY:-1}" = "1" ]; then
  need_cmd sha256sum
  echo "Verifying archive checksums. This reads the image and model archives once."
  (cd "${BUNDLE_DIR}" && sha256sum -c SHA256SUMS)
fi

echo "Loading image archive: ${IMAGE_ARCHIVE}"
docker load -i "${BUNDLE_DIR}/${IMAGE_ARCHIVE}"

if [ "${IMAGE_FLAVOR}" = "runtime" ]; then
  image="${LOCAL_RUNTIME_IMAGE}"
else
  image="${LOCAL_MODEL_IMAGE}"
fi

docker image inspect "${image}" >/dev/null 2>&1 || die "image ${image} is not present after docker load"
actual_arch="$(docker image inspect --format '{{.Architecture}}' "${image}")"
[ "${actual_arch}" = "${TARGET_PLATFORM#linux/}" ] \
  || die "loaded image architecture ${actual_arch} does not match ${TARGET_PLATFORM}"
loaded_id="$(docker image inspect --format '{{.Id}}' "${image}")"
if [ -n "${EXPORTED_IMAGE_ID:-}" ] && [ "${loaded_id}" != "${EXPORTED_IMAGE_ID}" ]; then
  die "loaded image id ${loaded_id} differs from the exported image id ${EXPORTED_IMAGE_ID}"
fi
printf 'Loaded image: %s (%s)\n' "${image}" "${loaded_id}"

if [ "${IMAGE_FLAVOR}" = "runtime" ]; then
  [ -n "${MODEL_ARCHIVE:-}" ] || die "MODEL_ARCHIVE is empty for the runtime flavor"
  [ -f "${BUNDLE_DIR}/${MODEL_ARCHIVE}" ] || die "model archive missing: ${BUNDLE_DIR}/${MODEL_ARCHIVE}"
  MODEL_ROOT="${MODEL_ROOT:-${BUNDLE_DIR}/unpacked/models}"
  model_target="${MODEL_ROOT}/${MODEL_DIR_NAME}"

  mkdir -p "${MODEL_ROOT}"
  if [ -e "${model_target}" ]; then
    if [ -f "${model_target}/config.json" ]; then
      echo "Model directory already exists; leaving it untouched: ${model_target}"
    else
      die "model path exists but is incomplete: ${model_target}; move it away and retry"
    fi
  else
    available_kb="$(df -Pk "${MODEL_ROOT}" | awk 'NR==2 {print $4}')"
    needed_kb="$(( (MODEL_REPO_BYTES + 1023) / 1024 ))"
    [ -n "${available_kb}" ] && [ "${available_kb}" -ge "${needed_kb}" ] \
      || die "not enough free space under ${MODEL_ROOT} for the extracted model (need about $((needed_kb / 1024 / 1024)) GiB)"
    echo "Extracting model to ${MODEL_ROOT}"
    tar -C "${MODEL_ROOT}" -xf "${BUNDLE_DIR}/${MODEL_ARCHIVE}"
  fi
  [ -f "${model_target}/config.json" ] || die "model extraction did not produce ${model_target}/config.json"

  if [ "${VERIFY_WEIGHTS:-0}" = "1" ]; then
    need_cmd python3
    python3 "${SCRIPT_DIR}/verify_model.py" \
      --model-dir "${model_target}" \
      --manifest "${BUNDLE_DIR}/model_manifest.json"
  fi
  echo "Model ready at: ${model_target}"
else
  echo "Inline-model image loaded; weights are inside the image at /models/${MODEL_DIR_NAME}."
fi

printf '\nLoad complete.\n'
printf 'Next (use NPU_DEVICES explicitly; choose the same count as your run):\n'
printf '  NPU_DEVICES=0 bash scripts/11_start_container.sh          # one card\n'
printf '  NPU_DEVICES=0,1 bash scripts/11_start_container.sh        # Qwen BF16, TP=2\n'
printf '  NPU_DEVICES=0,1,2,3 bash scripts/11_start_container.sh    # TP=4 if required\n'
