#!/usr/bin/env bash
# Read-only inventory of the offline target host.  Run this BEFORE choosing
# or transferring an image.  Nothing here starts a container or changes host
# configuration.
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KIT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [ -f "${KIT_DIR}/versions.env" ]; then
  # shellcheck disable=SC1091
  . "${KIT_DIR}/versions.env"
fi

section() {
  printf '\n===== %s =====\n' "$1"
}

run() {
  printf '\n$ %s\n' "$*"
  "$@" 2>&1
  local rc=$?
  if [ "$rc" -ne 0 ]; then
    printf '[exit %s]\n' "$rc"
  fi
}

host_platform="unknown"
case "$(uname -m 2>/dev/null || true)" in
  x86_64|amd64) host_platform="linux/amd64" ;;
  aarch64|arm64) host_platform="linux/arm64" ;;
esac

printf 'Target inspection generated: %s\n' "$(date -Is 2>/dev/null || date)"
printf 'Kit reference: platform=%s, HDK=%s, CANN=%s, vLLM-Ascend=%s\n' \
  "${TARGET_PLATFORM:-unknown}" "${HDK_REQUIRED:-unknown}" "${CANN_VERSION:-unknown}" "${VLLM_ASCEND_VERSION:-unknown}"
printf 'Host platform guess: %s\n' "${host_platform}"

section "identity / OS"
run uname -a
run cat /etc/os-release
run lscpu
run free -h

section "disk and shared memory"
run df -h
printf '\n$ df -h /dev/shm\n'
df -h /dev/shm 2>&1 || true

section "effective user and groups"
run id
run groups

section "docker"
if command -v docker >/dev/null 2>&1; then
  run docker version
  if docker info >/dev/null 2>&1; then
    printf '\n$ docker info (selected fields)\n'
    docker info --format 'OSType={{.OSType}} Architecture={{.Architecture}} ServerVersion={{.ServerVersion}} StorageDriver={{.Driver}} CgroupDriver={{.CgroupDriver}}' 2>&1 || true
    docker_root="$(docker info --format '{{.DockerRootDir}}' 2>/dev/null || true)"
    if [ -n "${docker_root}" ]; then
      printf 'DockerRootDir=%s\n' "${docker_root}"
      df -h "${docker_root}" 2>&1 || true
    fi
    run docker images
    run docker ps -a
    run docker info --format 'Runtimes={{json .Runtimes}}'
  else
    printf '\nDocker CLI exists but the daemon is not usable by %s. Check group membership, socket permissions, or whether Docker is allowed in this environment.\n' "$(id -un)"
  fi
else
  printf '\nDocker CLI not found.\n'
fi

section "Ascend driver / firmware / host toolkit"
for f in /usr/local/Ascend/driver/version.info /etc/ascend_install.info; do
  if [ -f "$f" ]; then
    printf '\n$ cat %s\n' "$f"
    cat "$f" 2>&1 || true
  else
    printf '\n[missing] %s\n' "$f"
  fi
done
if [ -d /usr/local/Ascend ]; then
  printf '\n$ ls -1 /usr/local/Ascend\n'
  ls -1 /usr/local/Ascend 2>&1 || true
else
  printf '\n[missing] /usr/local/Ascend\n'
fi

section "npu-smi"
if command -v npu-smi >/dev/null 2>&1; then
  printf 'npu-smi path: %s\n' "$(command -v npu-smi)"
  run npu-smi info
  run npu-smi info -l
  run npu-smi info -t board -i 0
else
  printf '\nnpu-smi not found in PATH.\n'
fi

section "NPU character devices"
shopt -s nullglob
davinci_devs=(/dev/davinci[0-9]*)
printf 'davinci device count: %s\n' "${#davinci_devs[@]}"
printf '%s\n' "${davinci_devs[@]}"
for dev in /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc; do
  if [ -e "$dev" ]; then
    printf 'present: %s\n' "$dev"
  else
    printf 'missing: %s\n' "$dev"
  fi
done

section "driver mount candidates"
for p in /usr/local/Ascend/driver /usr/local/dcmi /usr/local/bin/npu-smi /usr/local/sbin /etc/ascend_install.info; do
  if [ -e "$p" ]; then
    printf 'present: %s\n' "$p"
  else
    printf 'missing: %s\n' "$p"
  fi
done

section "host-side tools (optional)"
for tool in python3 tar sha256sum gzip jq; do
  if command -v "$tool" >/dev/null 2>&1; then
    printf '%s: %s\n' "$tool" "$(command -v "$tool")"
  else
    printf '%s: MISSING\n' "$tool"
  fi
done

section "kit compatibility notes"
printf -- '- Reference driver/HDK: %s\n' "${HDK_REQUIRED:-unknown}"
printf -- '- Reference container CANN: %s\n' "${CANN_VERSION:-unknown}"
printf -- '- Required image platform for this host: %s\n' "${host_platform}"
printf -- '- Required image platform in versions.env: %s\n' "${TARGET_PLATFORM:-unknown}"
printf -- '- Qwen3-30B-A3B BF16 in the v0.9.1 tutorial requires TP>=2 on 64 GB A2 cards and TP>=4 on 32 GB A2 cards.\n'
printf -- '- If the HDK line differs from the reference, do not mix this image with it. Select a complete\n'
printf -- '  vLLM-Ascend release matching the host HDK first (the current v0.9.1 lock targets HDK 25.0.RC1).\n'
printf -- '- Paste the output of this script (and the HDK line) before locking a production image.\n'
