#!/usr/bin/env bash
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
set -euo pipefail
shopt -s nullglob

reports=$1
mkdir "$reports"
reports=$(realpath "$reports")
rocm=$(realpath -e /opt/rocm)
amd_smi="$rocm/bin/amd-smi"
test -x "$amd_smi"
test -c /dev/kfd && test -c /dev/dri/renderD128

# Use the pinned image from e2e-tests.yml on a dedicated runner.
image='ghcr.io/rocm/no_rocm_image_ubuntu24_04@sha256:4150afe4759d14822f0e3f8930e1124f26e11f68b5c7b91ec9a02b20b1ebbb98'
attributes=(/sys/bus/pci/devices/*/current_compute_partition)
if (( ${#attributes[@]} != 8 )); then
    echo "Expected eight GPUs with compute partition controls, found ${#attributes[@]}."
    exit 1
fi

read_compute_modes() {
    awk '{ count[$1]++ } END { for (mode in count) print mode, count[mode] }' "${attributes[@]}" | sort
}

read_memory_modes() {
    local attr memory mode
    for attr in "${attributes[@]}"; do
        memory="${attr%/*}/current_memory_partition"
        mode=$(cat "$memory") || return
        printf '%s %s\n' "$memory" "$mode"
    done
}

drm_major=$(stat -c %t /dev/dri/renderD128)
docker_args=(
    --ipc host --device /dev/kfd --group-add video --group-add render
    --group-add 110 --ulimit memlock=-1:-1 --security-opt seccomp=unconfined --user 0:0
    --mount type=bind,source=/dev/dri,target=/dev/dri
    --device-cgroup-rule "c $((16#$drm_major)):* rw"
    --mount "type=bind,source=$rocm,target=/opt/rocm,readonly"
    --mount "type=bind,source=$PWD,target=/source,readonly"
    --mount "type=bind,source=$reports,target=/reports"
)
for attr in "${attributes[@]}"; do
    target=$(realpath -e "$attr")
    docker_args+=(--mount "type=bind,source=$target,target=$target")
done

docker pull "$image"
"$amd_smi" version | tee "$reports/rocm-version.txt"
timeout 30 "$amd_smi" process > "$reports/process-before.log"
if [[ $(grep -c 'No running processes detected' "$reports/process-before.log") != 8 ]]; then
    echo "AMD SMI did not report all eight GPUs idle."
    exit 1
fi
if [[ $(read_compute_modes) != 'SPX 8' ]]; then
    echo "Expected the reserved host to start in SPX on all eight GPUs."
    exit 1
fi
read_memory_modes > "$reports/memory-before.txt"

(
    prior=
    while true; do
        modes=$(read_compute_modes) || modes=unavailable
        if [[ "$modes" != "$prior" ]]; then
            printf '%s %s\n' "$(date -u +%FT%TZ)" "$(printf '%s\n' "$modes" | paste -sd, -)"
            prior=$modes
        fi
        sleep 0.5
    done
) > "$reports/topology.log" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT

status=0
docker run --rm -i "${docker_args[@]}" --entrypoint /bin/bash "$image" -s <<'CONTAINER' 2>&1 | tee "$reports/pytest.log" || status=$?
set -euo pipefail
export ROCM_PATH=/opt/rocm
export PATH="/opt/rocm/bin:$PATH"
export LD_LIBRARY_PATH="/opt/rocm/lib:${LD_LIBRARY_PATH:-}"

findmnt -n -T /sys -o TARGET,OPTIONS
for attr in /sys/bus/pci/devices/*/current_compute_partition; do
    findmnt -n -T "$(realpath -e "$attr")" -o TARGET,OPTIONS
done

apt-get update -qq
apt-get install -y --no-install-recommends make pciutils autoconf automake libtool pkg-config g++ flex libdrm-dev libnuma-dev python3-venv git
mkdir /tmp/checkout
git -c safe.directory=/source -C /source archive HEAD | tar -xf - -C /tmp/checkout
cd /tmp/checkout
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -q -r requirements.txt

timeout --signal=INT --foreground 18m pytest tests/e2e/media/rocdecode_one_stream_per_gpu \
    --rock-dir=/opt/rocm --gpu-arch=gfx950 --gpu-state-mutations=allow \
    -k 'spx-default or dpx-default or cpx-default' -v -ra --tb=short \
    --junitxml=/reports/results.xml
CONTAINER

compute=$(read_compute_modes)
printf '%s\n' "$compute" > "$reports/compute-after.txt"
read_memory_modes > "$reports/memory-after.txt"
cat "$reports/topology.log"
checks=0
if ! grep -q ' DPX 8$' "$reports/topology.log" || ! grep -q ' CPX 8$' "$reports/topology.log"; then
    echo 'Partition verification failed. Sysfs did not show DPX and CPX across all eight GPUs.'
    checks=1
fi
if [[ "$compute" != 'SPX 8' ]] || ! cmp -s "$reports/memory-before.txt" "$reports/memory-after.txt"; then
    echo 'Partition verification failed. The final compute or memory mode differs from the starting state.'
    checks=1
fi
if (( checks != 0 )); then
    exit "$checks"
fi
echo 'Partition verification passed. All eight GPUs entered DPX and CPX, then restored SPX with the original memory modes.'
exit "$status"
