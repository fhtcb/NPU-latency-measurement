#!/usr/bin/env bash
# Offline target step 2: create a long-lived, least-privilege container.
# The host Ascend driver is bind-mounted read/write; the container does NOT
# receive --privileged.  NPU_DEVICES must be set explicitly to avoid taking
# cards from other users on a shared server.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
. "${SCRIPT_DIR}/_common.sh"

need_cmd docker
docker info >/dev/null 2>&1 || die "Docker daemon is not usable by $(id -un)"
: "${NPU_DEVICES:?Set NPU_DEVICES explicitly, e.g. NPU_DEVICES=0 or NPU_DEVICES=0,1}"
[[ "${NPU_DEVICES}" =~ ^[0-9]+(,[0-9]+)*$ ]] || die "NPU_DEVICES must look like 0 or 0,1,2,3"

if docker inspect "${CONTAINER_NAME}" >/dev/null 2>&1; then
  die "container ${CONTAINER_NAME} already exists; remove it (docker rm -f ${CONTAINER_NAME}) or choose another CONTAINER_NAME"
fi

if [ "${IMAGE_FLAVOR}" = "runtime" ]; then
  image="${LOCAL_RUNTIME_IMAGE}"
  MODEL_ROOT="${MODEL_ROOT:-${BUNDLE_DIR}/unpacked/models}"
  model_dir="${MODEL_ROOT}/${MODEL_DIR_NAME}"
  [ -f "${model_dir}/config.json" ] || die "model not found at ${model_dir}; run scripts/10_load_target.sh first"
else
  image="${LOCAL_MODEL_IMAGE}"
  model_dir=""
fi
docker image inspect "${image}" >/dev/null 2>&1 || die "image ${image} not found; run scripts/10_load_target.sh first"

DRIVER_DIR="${DRIVER_DIR:-/usr/local/Ascend/driver}"
[ -d "${DRIVER_DIR}" ] || die "Ascend driver directory not found: ${DRIVER_DIR}"
for dev_id in ${NPU_DEVICES//,/ }; do
  [ -e "/dev/davinci${dev_id}" ] || die "requested NPU device does not exist: /dev/davinci${dev_id}"
done

WORK_DIR="${WORK_DIR:-${BUNDLE_DIR}/work}"
mkdir -p "${WORK_DIR}/logs" "${WORK_DIR}/reports" "${WORK_DIR}/profiles"
SHM_SIZE="${SHM_SIZE:-64g}"

docker_args=(
  run -d
  --name "${CONTAINER_NAME}"
  --net=host
  --shm-size "${SHM_SIZE}"
  -e "ASCEND_RT_VISIBLE_DEVICES=${NPU_DEVICES}"
  -e "PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-max_split_size_mb:256}"
  -e "HF_HUB_OFFLINE=1"
  -e "TRANSFORMERS_OFFLINE=1"
  -v "${WORK_DIR}:/workspace"
  -v "${DRIVER_DIR}:${DRIVER_DIR}"
)

# Mount all visible /dev/davinciN nodes.  Selection for this process is done
# with ASCEND_RT_VISIBLE_DEVICES, as in the official vLLM-Ascend instructions.
shopt -s nullglob
davinci_nodes=(/dev/davinci[0-9]*)
shopt -u nullglob
[ "${#davinci_nodes[@]}" -gt 0 ] || die "no /dev/davinciN devices found"
for node in "${davinci_nodes[@]}"; do
  docker_args+=(--device "${node}")
done
for node in /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc /dev/svm0; do
  if [ -e "${node}" ]; then
    docker_args+=(--device "${node}")
  fi
done

for host_path in /usr/local/dcmi /etc/ascend_install.info; do
  if [ -e "${host_path}" ]; then
    docker_args+=(-v "${host_path}:${host_path}")
  fi
done
NPU_SMI_PATH="${NPU_SMI_PATH:-$(command -v npu-smi 2>/dev/null || true)}"
if [ -n "${NPU_SMI_PATH}" ] && [ -e "${NPU_SMI_PATH}" ]; then
  docker_args+=(-v "${NPU_SMI_PATH}:/usr/local/bin/npu-smi")
fi

if [ -n "${model_dir}" ]; then
  docker_args+=(-v "${model_dir}:/models/${MODEL_DIR_NAME}:ro")
fi

docker_args+=("${image}" sleep infinity)

printf 'Creating container %s with visible NPU ids %s\n' "${CONTAINER_NAME}" "${NPU_DEVICES}"
docker "${docker_args[@]}"
printf 'Container started.\n'
printf 'Verify runtime:  bash scripts/12_verify_container.sh\n'
printf 'Shell:           docker exec -it %s bash\n' "${CONTAINER_NAME}"
printf 'Work directory:  %s  (mounted at /workspace)\n' "${WORK_DIR}"
