#!/bin/bash
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
export ROCM_PATH
export PATH="${ROCM_PATH}/bin:${PATH}"
# amdclang++ loads libLLVM from lib/llvm/lib; it must win over any other ROCm
# install left in the inherited LD_LIBRARY_PATH.
export LD_LIBRARY_PATH="${ROCM_PATH}/lib/llvm/lib:${ROCM_PATH}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

BUILD="${ROOT}/build"
BUILD_LOG="${BUILD}/build.log"
BIN="${BUILD}/cgroup_memory_exhaustion_workload"
LIMIT=$((32 * 1024 * 1024 * 1024))
CG_NAME="cgroup_memory_exhaustion_gpu_hang"

# v1 caps memory+swap together, so both files carry the same value. v2 has no
# combined counter: memory.max caps memory and memory.swap.max=0 denies the
# swap escape that would otherwise keep usage below the cap.
if [[ "$(stat -fc %T /sys/fs/cgroup 2>/dev/null)" == "cgroup2fs" ]]; then
  CG="/sys/fs/cgroup/${CG_NAME}"
  CG_LIMIT_FILES=(memory.max memory.swap.max)
  CG_LIMIT_VALUES=("${LIMIT}" 0)
  CG_UNLIMITED=(max max)
else
  CG="/sys/fs/cgroup/memory/${CG_NAME}"
  CG_LIMIT_FILES=(memory.limit_in_bytes memory.memsw.limit_in_bytes)
  CG_LIMIT_VALUES=("${LIMIT}" "${LIMIT}")
  CG_UNLIMITED=(9223372036854771712 9223372036854771712)
fi
RESULT="${ROOT}/cgroup_memory_exhaustion_gpu_hang_result.txt"
RUN_USER="$(id -un)"
RUN_TIMEOUT=300
RULE_EQ="$(printf '%80s' '' | tr ' ' '=')"
LABEL_WIDTH=60

status_line() {
  local label="$1"
  local outcome="$2"
  local dots=$((LABEL_WIDTH - ${#label}))
  if (( dots < 2 )); then
    dots=2
  fi
  printf '%s %s %s\n' "${label}" "$(printf '%*s' "${dots}" '' | tr ' ' '.')" "${outcome}"
}

reap_cgroup() {
  if [[ ! -d "${CG}" ]]; then
    return 1
  fi
  local pids
  pids="$(cat "${CG}/cgroup.procs" 2>/dev/null || true)"
  if [[ -n "${pids}" ]]; then
    local i
    for i in "${!CG_LIMIT_FILES[@]}"; do
      echo "${CG_UNLIMITED[${i}]}" | sudo tee "${CG}/${CG_LIMIT_FILES[${i}]}" >/dev/null || true
    done
    sleep 0.5
    sudo kill -9 ${pids} 2>/dev/null || true
    sleep 0.2
  fi
  sudo rmdir "${CG}" 2>/dev/null || true
  return 0
}

trap 'reap_cgroup || true' EXIT

detect_gpu_targets() {
  local arch=""
  local tool
  for tool in \
      "${ROCM_PATH}/bin/rocm_agent_enumerator" \
      rocm_agent_enumerator \
      "${ROCM_PATH}/llvm/bin/amdgpu-arch" \
      "${ROCM_PATH}/lib/llvm/bin/amdgpu-arch" \
      amdgpu-arch; do
    if [[ -x "${tool}" ]] || command -v "${tool}" >/dev/null 2>&1; then
      arch="$("${tool}" 2>/dev/null \
        | grep -E '^gfx[0-9a-fA-F]+' | grep -v '^gfx000$' | head -n 1 || true)"
      if [[ -n "${arch}" ]]; then
        printf '%s\n' "${arch}"
        return 0
      fi
    fi
  done
  if [[ -x "${ROCM_PATH}/bin/rocminfo" ]] || command -v rocminfo >/dev/null 2>&1; then
    arch="$(rocminfo 2>/dev/null | grep -oE 'gfx[0-9a-fA-F]+' | grep -v '^gfx000$' | head -n 1 || true)"
    if [[ -n "${arch}" ]]; then
      printf '%s\n' "${arch}"
      return 0
    fi
  fi
  return 1
}

if [[ -z "${GPU_TARGETS:-}" ]]; then
  GPU_TARGETS="$(detect_gpu_targets || true)"
fi
if [[ -z "${GPU_TARGETS:-}" ]]; then
  echo "ERROR: GPU_TARGETS not set and auto-detection failed." >&2
  echo "  Set GPU_TARGETS=gfxNNN or ensure rocm_agent_enumerator/amdgpu-arch is on PATH." >&2
  exit 2
fi

echo "${RULE_EQ}"
echo " SYSTEM TEST | Cgroup memory exhaustion GPU hang detection"
echo "${RULE_EQ}"
echo " ROCm   : ${ROCM_PATH}"
echo " Arch   : ${GPU_TARGETS}"
echo " Target : ${CG} (32 GiB cap)"
echo

reap_cgroup || true

CMAKE_ARGS=(-S "${ROOT}" -B "${BUILD}" -DROCM_PATH="${ROCM_PATH}" -DGPU_TARGETS="${GPU_TARGETS}")

if cmake "${CMAKE_ARGS[@]}" >"${BUILD_LOG}" 2>&1 &&
   cmake --build "${BUILD}" -j "$(nproc)" >>"${BUILD_LOG}" 2>&1; then
  status_line "[BUILD] cgroup_memory_exhaustion_workload (${GPU_TARGETS})" "OK"
else
  cat "${BUILD_LOG}"
  status_line "[BUILD] cgroup_memory_exhaustion_workload (${GPU_TARGETS})" "FAILED"
  exit 2
fi

sudo mkdir -p "${CG}"
for i in "${!CG_LIMIT_FILES[@]}"; do
  echo "${CG_LIMIT_VALUES[${i}]}" | sudo tee "${CG}/${CG_LIMIT_FILES[${i}]}" >/dev/null
done
status_line "[CGROUP] ${CG}" "OK (limit 32 GiB)"
rm -f "${RESULT}"

echo
echo "[RUN] workload as ${RUN_USER}, timeout ${RUN_TIMEOUT} s"

set +e
timeout --foreground "${RUN_TIMEOUT}" \
  sudo env \
    CG_PROCS="${CG}/cgroup.procs" \
    TARGET_USER="${RUN_USER}" \
    ROCM_PATH="${ROCM_PATH}" \
    LD_LIBRARY_PATH="${ROCM_PATH}/lib" \
    WORKLOAD="${BIN}" \
    RESULT_PATH="${RESULT}" \
    bash -c 'echo $$ >"$CG_PROCS" && exec runuser -u "$TARGET_USER" -- env ROCM_PATH="$ROCM_PATH" LD_LIBRARY_PATH="$LD_LIBRARY_PATH" "$WORKLOAD" "$RESULT_PATH"'
workload_status=$?
set -e

echo
if reap_cgroup; then
  status_line "[CLEANUP] remove cgroup" "OK"
fi

case "${workload_status}" in
  0) verdict="PASS" ;;
  1) verdict="FAIL" ;;
  2) verdict="ERROR" ;;
  *)
    echo "worker exited with status ${workload_status} before writing a result"
    verdict="FAIL"
    workload_status=1
    ;;
esac

echo "${RULE_EQ}"
echo " OVERALL: ${verdict} (exit ${workload_status})"
echo " Result file: ${RESULT}"
echo "${RULE_EQ}"
exit "${workload_status}"
