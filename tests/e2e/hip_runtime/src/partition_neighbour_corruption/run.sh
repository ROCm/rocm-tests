#!/usr/bin/env bash
# One physical GPU, two neighbouring partitions.
# Tenant A migrates managed memory larger than its HBM. Tenant B keeps a
# device sentinel and a GEMM loop. The original compute mode, and the original
# memory mode when this run changed it, are restored on exit.
#
# Exit 0 PASS, 1 FAIL, 2 BLOCKED.
set -u
set -o pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
GPU=0
MODE=CPX
MEMORY=""
NEIGHBOUR=next
CYCLES=2
OVERSUBSCRIBE=1.5
SENTINEL_MB=2048
QUIET_S=30
STALL_S=60
SKIP_RESTORE=0
ROCM_PATH="${ROCM_PATH:-}"
# Used VRAM on Tenant A's partition must return to the pre-A sample plus this
# slack. The managed allocation is 1.5x partition HBM, so a missed reclaim is
# many GiB, not a few hundred MiB of driver noise. The sample may take a
# moment to fall after the process exits.
RECLAIM_TOLERANCE_MB=1024
RECLAIM_WAIT_S=60
# Upper bound on Tenant A's runtime, so a hung migration fails instead of
# running forever. Empty means derive it from the allocation once that is
# known: floor + cycles * GiB * per-GiB-per-cycle. The per-GiB value is a
# provisional placeholder until it is calibrated from a clean run.
A_TIMEOUT_S=""
A_TIMEOUT_FLOOR_S=900
A_TIMEOUT_PER_GIB_S=60

usage() {
    cat <<EOF
Usage: sudo $0 [options]

  --gpu N                 Physical GPU index, ordered by PCI address (default 0)
  --mode MODE             Compute mode: SPX, DPX, TPX, QPX, or CPX (default CPX)
  --memory MODE           Memory mode: NPS1, NPS2, or NPS4. Omit to leave NPS unchanged.
  --neighbour next|cross  Tenant B's partition. next is the following PCI function.
                          cross is two functions away (default next)
  --cycles N              Migration cycles for tenant A (default 2)
  --oversubscribe F       Managed allocation as a multiple of partition HBM (default 1.5)
  --sentinel-mb N         Tenant B device sentinel size (default 2048)
  --quiet-seconds N       How long B must stay healthy after A exits (default 30)
  --stall-seconds N       Max gap between B heartbeats (default 60)
  --a-timeout-seconds N   Max wall time for Tenant A. On expiry A is SIGKILLed
                          and the run FAILs. Default: 900 + cycles * GiB * 60
  --skip-restore          Leave the GPU in the requested compute and memory modes
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu) GPU="$2"; shift 2 ;;
        --mode) MODE=$(echo "$2" | tr '[:lower:]' '[:upper:]'); shift 2 ;;
        --memory) MEMORY=$(echo "$2" | tr '[:lower:]' '[:upper:]'); shift 2 ;;
        --neighbour) NEIGHBOUR=$(echo "$2" | tr '[:upper:]' '[:lower:]'); shift 2 ;;
        --cycles) CYCLES="$2"; shift 2 ;;
        --oversubscribe) OVERSUBSCRIBE="$2"; shift 2 ;;
        --sentinel-mb) SENTINEL_MB="$2"; shift 2 ;;
        --quiet-seconds) QUIET_S="$2"; shift 2 ;;
        --stall-seconds) STALL_S="$2"; shift 2 ;;
        --a-timeout-seconds) A_TIMEOUT_S="$2"; shift 2 ;;
        --skip-restore) SKIP_RESTORE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
    esac
done

RESULT=2
REASON="did not finish"
MODE_CHANGED=0
MEM_CHANGED=0
MEMORY_STAGED=0
ORIG_MODE=""
ORIG_MEM=""
CLEANED=0
B_PID=""
A_PID=""
RESULTS_DIR=""
AMD_SMI=""
TARGET_BDF0=""
WATCHDOG_PID=""
A_VRAM_BEFORE=""
A_VRAM_AFTER=""

log() { printf '%s\n' "$*" | tee -a "${RESULTS_DIR:-/tmp}/run.log"; }

block() { RESULT=2; REASON="$*"; log "BLOCKED: $*"; exit 2; }
fail()  { RESULT=1; REASON="$*"; log "FAIL: $*"; exit 1; }

# Partition switch and restore. reclaim.sh sources the same file so a killed
# run puts back both the compute mode and the memory mode.
# shellcheck source=partition_lib.sh
source "$SCRIPT_DIR/partition_lib.sh"

find_rocm() {
    if [[ -n "$ROCM_PATH" && -x "$ROCM_PATH/bin/amd-smi" ]]; then
        return
    fi
    local cand
    for cand in /opt/rocm /opt/rocm-*; do
        if [[ -x "$cand/bin/amd-smi" ]]; then
            ROCM_PATH=$cand
            return
        fi
    done
    ROCM_PATH=""
}

amdsmi_ids_for_target() {
    "$AMD_SMI" list 2>/dev/null | awk -v p="$(printf '%s' "$TARGET_PREFIX" | tr '[:upper:]' '[:lower:]')" '
        /^GPU:/ { g = $2 }
        /BDF:/ {
            b = tolower($2)
            sub(/\.[0-9a-fA-F]+$/, "", b)
            if (b == p) print g
        }
    '
}

gpu_pids_on_target() {
    local ids
    ids=$(amdsmi_ids_for_target)
    [[ -n "$ids" ]] || return 0
    # Every function of this PCI device, not only function 0. In CPX/DPX the
    # neighbor partition is a different amd-smi GPU id.
    "$AMD_SMI" process --json 2>/dev/null | python3 -c '
import json, sys
targets = set()
for arg in sys.argv[1:]:
    try:
        targets.add(int(arg))
    except ValueError:
        pass
try:
    data = json.load(sys.stdin)
except Exception:
    sys.exit(0)
if not isinstance(data, list):
    sys.exit(0)
for block in data:
    if not isinstance(block, dict):
        continue
    try:
        gid = int(block.get("gpu", -1))
    except (TypeError, ValueError):
        continue
    if gid not in targets:
        continue
    for entry in block.get("process_list") or []:
        if not isinstance(entry, dict):
            continue
        info = entry.get("process_info")
        if isinstance(info, dict) and info.get("pid"):
            name = info.get("name") or info.get("process_name") or ""
            print(gid, info["pid"], name)
' $ids
}

list_devices() {
    env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES \
        "$SCRIPT_DIR/build/tenant_b" --mode list_devices
}

read_parts() {
    local attempt
    PARTS=()
    for attempt in 1 2 3 4 5 6; do
        mapfile -t PARTS < <(list_devices | awk -v p="$TARGET_PREFIX" '{
            delete v
            for (i = 2; i <= NF; i++) { split($i, kv, "="); v[kv[1]] = kv[2] }
            b = v["bdf"]; sub(/\.[0-9a-fA-F]+$/, "", b)
            if (tolower(b) == tolower(p)) print v["index"], tolower(v["bdf"]), v["mem_mb"]
        }' | sort -k2)
        [[ ${#PARTS[@]} -ge 2 ]] && return 0
        sleep 5
    done
    return 0
}

hb_field() {
    local file=$1 key=$2
    [[ -f "$file" ]] || return 0
    awk -v k="$key" '{
        for (i = 1; i <= NF; i++) {
            split($i, a, "=")
            if (a[1] == k) { print a[2]; exit }
        }
    }' "$file"
}

# Used VRAM on one PCI function, in bytes. Prints one integer on stdout.
# Returns 2 when amd-smi fails or the payload has no unit-qualified used_vram.
read_vram_used() {
    local bdf=$1 label=$2 id rc=0 out bytes
    id=$(amdsmi_id_for_bdf "$bdf")
    if [[ -z "$id" ]]; then
        echo "amd-smi does not list $bdf" >>"$RESULTS_DIR/run.log"
        return 2
    fi
    out=$("$AMD_SMI" metric --gpu "$id" --mem-usage --json 2>&1) || rc=$?
    printf '%s\n' "$out" >"$RESULTS_DIR/vram_${label}.json"
    if [[ "$rc" -ne 0 ]]; then
        echo "amd-smi metric --mem-usage --gpu $id failed (${rc})" >>"$RESULTS_DIR/run.log"
        return 2
    fi
    rc=0
    bytes=$(printf '%s' "$out" | python3 "$SCRIPT_DIR/vram_used.py" "$id") || rc=$?
    if [[ "$rc" -ne 0 || -z "$bytes" ]]; then
        echo "could not parse used VRAM for amd-smi gpu $id ($bdf)" >>"$RESULTS_DIR/run.log"
        return 2
    fi
    printf '%s\n' "$bytes"
}

start_watchdog() {
    if command -v setsid >/dev/null 2>&1; then
        setsid "$SCRIPT_DIR/reclaim.sh" "$RESULTS_DIR" "$$" \
            >>"$RESULTS_DIR/reclaim.log" 2>&1 &
    else
        nohup "$SCRIPT_DIR/reclaim.sh" "$RESULTS_DIR" "$$" \
            >>"$RESULTS_DIR/reclaim.log" 2>&1 &
    fi
    WATCHDOG_PID=$!
    disown "$WATCHDOG_PID" 2>/dev/null || true
    log "Watchdog pid $WATCHDOG_PID"
}

on_exit() {
    local status=$?
    [[ "$CLEANED" == 1 ]] && return
    CLEANED=1
    if [[ -n "$A_PID" ]]; then
        kill -TERM "$A_PID" 2>/dev/null || true
        wait "$A_PID" 2>/dev/null || true
    fi
    if [[ -n "$B_PID" ]]; then
        kill -TERM "$B_PID" 2>/dev/null || true
        wait "$B_PID" 2>/dev/null || true
    fi
    local restored_ok=1
    if [[ "$SKIP_RESTORE" -eq 0 && -n "$ORIG_MODE" && ( "$MODE_CHANGED" -eq 1 || "$MEM_CHANGED" -eq 1 ) ]]; then
        sleep 2
        if ! restore_partitions; then
            restored_ok=0
            [[ "$status" -eq 0 ]] && status=1
            if [[ "$MEM_CHANGED" -eq 1 ]]; then
                REASON="could not restore $ORIG_MODE / $ORIG_MEM"
            else
                REASON="could not restore $ORIG_MODE"
            fi
        fi
    fi
    # cleanup.done tells the watchdog the runner finished the restore itself.
    # Leave it absent when restore failed so the watchdog tries again.
    if [[ "$restored_ok" -eq 1 && -n "$RESULTS_DIR" ]]; then
        : >"$RESULTS_DIR/cleanup.done"
        if [[ -n "$WATCHDOG_PID" ]]; then
            kill "$WATCHDOG_PID" 2>/dev/null || true
        fi
    fi
    if [[ -n "$RESULTS_DIR" ]]; then
        RESULT=$status
        case "$status" in
            0) OVERALL=pass ;;
            2) OVERALL=blocked ;;
            *) OVERALL=fail ;;
        esac
        REASON="$REASON" OVERALL="$OVERALL" RESULT_CODE="$status" \
            MODE="$MODE" MEMORY="$MEMORY" NEIGHBOUR="$NEIGHBOUR" \
            GPU="$GPU" ORIG_MODE="$ORIG_MODE" ORIG_MEM="$ORIG_MEM" \
            A_VRAM_BEFORE="$A_VRAM_BEFORE" A_VRAM_AFTER="$A_VRAM_AFTER" \
            RECLAIM_TOLERANCE_MB="$RECLAIM_TOLERANCE_MB" \
            python3 - <<'PY' >"$RESULTS_DIR/summary.json"
import json, os
def opt_int(name):
    raw = os.environ.get(name, "")
    return int(raw) if raw else None
print(json.dumps({
    "overall_result": os.environ.get("OVERALL", ""),
    "exit_code": int(os.environ.get("RESULT_CODE", "1")),
    "reason": os.environ.get("REASON", ""),
    "mode": os.environ.get("MODE", ""),
    "memory": os.environ.get("MEMORY", ""),
    "neighbour": os.environ.get("NEIGHBOUR", ""),
    "gpu": os.environ.get("GPU", ""),
    "original_mode": os.environ.get("ORIG_MODE", ""),
    "original_memory": os.environ.get("ORIG_MEM", ""),
    "vram_before_bytes": opt_int("A_VRAM_BEFORE"),
    "vram_after_bytes": opt_int("A_VRAM_AFTER"),
    "vram_tolerance_mib": opt_int("RECLAIM_TOLERANCE_MB"),
}, indent=2))
PY
        log "OVERALL: $(echo "$OVERALL" | tr '[:lower:]' '[:upper:]')"
        log "Summary: $RESULTS_DIR/summary.json"
    fi
    exit "$status"
}
trap on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

[[ "$(id -u)" -eq 0 ]] || block "Must run as root (sudo $0)"
case "$MODE" in
    SPX|DPX|TPX|QPX|CPX) ;;
    *) block "--mode must be SPX, DPX, TPX, QPX, or CPX" ;;
esac
case "$MEMORY" in
    ""|NPS1|NPS2|NPS4) ;;
    *) block "--memory must be NPS1, NPS2, or NPS4" ;;
esac
case "$NEIGHBOUR" in
    next|cross) ;;
    *) block "--neighbour must be next or cross" ;;
esac
if [[ -n "$A_TIMEOUT_S" ]] && ! [[ "$A_TIMEOUT_S" =~ ^[1-9][0-9]*$ ]]; then
    block "--a-timeout-seconds must be a positive integer"
fi
if [[ -n "$MEMORY" ]] && ! pair_ok "$MODE" "$MEMORY"; then
    block "$MODE + $MEMORY is not a supported MI300X/MI325X partition pair"
fi
[[ -x "$SCRIPT_DIR/build/tenant_a" && -x "$SCRIPT_DIR/build/tenant_b" ]] \
    || block "Build first: cmake -S $SCRIPT_DIR -B $SCRIPT_DIR/build && cmake --build $SCRIPT_DIR/build -j"

find_rocm
[[ -n "$ROCM_PATH" ]] || block "amd-smi not found. Set ROCM_PATH."
AMD_SMI="$ROCM_PATH/bin/amd-smi"
ROCMINFO="$ROCM_PATH/bin/rocminfo"
export PATH="$ROCM_PATH/bin:$PATH"
export LD_LIBRARY_PATH="${ROCM_PATH}/lib:${ROCM_PATH}/lib64:${LD_LIBRARY_PATH:-}"

STAMP=$(date -u +%Y%m%dT%H%M%SZ)
RESULTS_DIR="$SCRIPT_DIR/results/$STAMP"
mkdir -p "$RESULTS_DIR"
log "Results: $RESULTS_DIR"

mapfile -t PHYS < <(list_devices | sed -n 's/.* bdf=\([0-9a-fA-F:]*\)\.[0-9a-fA-F]* .*/\1/p' \
    | tr '[:upper:]' '[:lower:]' | sort -u)
[[ ${#PHYS[@]} -gt 0 ]] || block "tenant_b --mode list_devices saw no GPUs"
[[ "$GPU" -lt ${#PHYS[@]} ]] || block "--gpu $GPU out of range (${#PHYS[@]} physical GPUs)"
TARGET_PREFIX="${PHYS[$GPU]}"
TARGET_BDF0="${TARGET_PREFIX}.0"
log "Target GPU $GPU PCI prefix $TARGET_PREFIX"

[[ -n "$(amdsmi_id)" ]] || block "amd-smi does not list $TARGET_BDF0"
ORIG_MODE=$(partition_field ACCELERATOR_PARTITION || true)
[[ -n "$ORIG_MODE" ]] || block "Could not read ACCELERATOR_PARTITION for $TARGET_BDF0"
ORIG_MEM=$(partition_field MEMORY_PARTITION || true)
[[ -n "$ORIG_MEM" ]] || block "Could not read MEMORY_PARTITION for $TARGET_BDF0"
log "Current compute mode: $ORIG_MODE"
log "Current memory mode: $ORIG_MEM"
publish_reclaim_env
start_watchdog

BUSY=$(gpu_pids_on_target || true)
if [[ -n "$BUSY" ]]; then
    log "$BUSY"
    block "Target GPU has running processes. Partition changes need it idle."
fi

need_switch=0
[[ "$ORIG_MODE" != "$MODE" ]] && need_switch=1
if [[ -n "$MEMORY" && "$MEMORY" != "$ORIG_MEM" ]]; then
    need_switch=1
    host_is_idle || block "A memory-partition change reloads amdgpu and needs every GPU idle"
fi
if [[ "$need_switch" -eq 1 ]]; then
    log "Switching $TARGET_PREFIX to compute $MODE${MEMORY:+ memory $MEMORY}"
    apply_partitions "$MODE" "$MEMORY" \
        || block "amd-smi could not switch $TARGET_PREFIX to $MODE${MEMORY:+ / $MEMORY} (see amdsmi_set.log)"
else
    log "Already in $MODE${MEMORY:+ / $MEMORY}"
fi

read_parts
[[ ${#PARTS[@]} -ge 2 ]] || block "$MODE on $TARGET_PREFIX produced ${#PARTS[@]} partition(s); need 2 neighbours"

A_LINE=${PARTS[0]}
A_IDX=${A_LINE%% *}
A_BDF=$(echo "$A_LINE" | awk '{print $2}')
A_FN=${A_BDF##*.}
B_LINE=""
if [[ "$NEIGHBOUR" == "next" ]]; then
    B_LINE=${PARTS[1]}
else
    WANT=$(printf '%x' $((16#$A_FN + 2)))
    for line in "${PARTS[@]}"; do
        bdf=$(echo "$line" | awk '{print $2}')
        fn=$(printf '%x' $((16#${bdf##*.})))
        if [[ "$fn" == "$WANT" ]]; then
            B_LINE=$line
            break
        fi
    done
    [[ -n "$B_LINE" ]] || block "--neighbour cross found no partition at function .$WANT on $TARGET_PREFIX"
fi
B_IDX=${B_LINE%% *}
B_BDF=$(echo "$B_LINE" | awk '{print $2}')
log "Neighbour policy: $NEIGHBOUR"
log "Tenant A HIP $A_IDX $A_BDF"
log "Tenant B HIP $B_IDX $B_BDF"

XNACK_OUT=$RESULTS_DIR/xnack.txt
env -u ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES="$A_IDX" HSA_XNACK=1 \
    "$ROCMINFO" >"$XNACK_OUT" 2>&1 || block "rocminfo failed on partition $A_IDX"
grep -q 'xnack+' "$XNACK_OUT" || block "HSA_XNACK=1 did not enable xnack+ on $A_BDF"

REPORT=$RESULTS_DIR/tenant_a_report.txt
env -u ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES="$A_IDX" HSA_XNACK=1 \
    "$SCRIPT_DIR/build/tenant_a" --report-size --oversubscribe "$OVERSUBSCRIBE" \
    >"$REPORT" 2>"$RESULTS_DIR/tenant_a_report.err" || block "tenant_a --report-size failed"
ALLOC=$(awk '{ for (i = 1; i <= NF; i++) if ($i ~ /^ALLOC_BYTES=/) { split($i, a, "="); print a[2] } }' "$REPORT")
[[ -n "$ALLOC" ]] || block "tenant_a did not report ALLOC_BYTES"
AVAIL_KB=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
NEED_KB=$(( (ALLOC / 1024) + 8 * 1024 * 1024 ))
log "Tenant A will allocate $ALLOC bytes; MemAvailable ${AVAIL_KB} kB"
if [[ "$AVAIL_KB" -lt "$NEED_KB" ]]; then
    block "Host MemAvailable is below the managed allocation plus 8 GiB reserve"
fi
if [[ -z "$A_TIMEOUT_S" ]]; then
    A_TIMEOUT_S=$(( A_TIMEOUT_FLOOR_S + CYCLES * (ALLOC / 1073741824) * A_TIMEOUT_PER_GIB_S ))
fi
log "Tenant A timeout ${A_TIMEOUT_S}s"

DMESG_SINCE=$(date '+%Y-%m-%d %H:%M:%S')
HB=$RESULTS_DIR/tenant_b.heartbeat
: >"$RESULTS_DIR/tenant_b.log"

log "Starting tenant B"
env -u ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES="$B_IDX" HSA_XNACK=0 \
    "$SCRIPT_DIR/build/tenant_b" --mode run --sentinel-mb "$SENTINEL_MB" --heartbeat "$HB" \
    >"$RESULTS_DIR/tenant_b.log" 2>"$RESULTS_DIR/tenant_b.err" &
B_PID=$!
echo "$B_PID" >"$RESULTS_DIR/tenant_b.pid"

ready=0
for _ in $(seq 1 90); do
    if ! kill -0 "$B_PID" 2>/dev/null; then
        fail "Tenant B exited before its first good heartbeat. See tenant_b.log"
    fi
    mis=$(hb_field "$HB" mismatches || true)
    gemm=$(hb_field "$HB" gemm_mismatches || true)
    iter=$(hb_field "$HB" iter || true)
    if [[ -n "$iter" && "$mis" == "0" && "$gemm" == "0" ]]; then
        ready=1
        break
    fi
    sleep 2
done
[[ "$ready" -eq 1 ]] || fail "Tenant B did not report a clean heartbeat within 180s"
log "Tenant B ready at iter=$iter"
B_BDF_GOT=$(awk -F= '/^DEVICE_BDF=/ {print tolower($2); exit}' "$RESULTS_DIR/tenant_b.log" | tr -d '[:space:]')
[[ "$B_BDF_GOT" == "$B_BDF" ]] || fail "Tenant B ran on $B_BDF_GOT, expected $B_BDF"

A_VRAM_BEFORE=$(read_vram_used "$A_BDF" before) \
    || block "could not read used VRAM on $A_BDF before Tenant A (see vram_before.json)"
log "VRAM used on $A_BDF before Tenant A: $A_VRAM_BEFORE bytes"

log "Starting tenant A for $CYCLES cycles"
env -u ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES="$A_IDX" HSA_XNACK=1 \
    "$SCRIPT_DIR/build/tenant_a" --cycles "$CYCLES" --oversubscribe "$OVERSUBSCRIBE" \
    >"$RESULTS_DIR/tenant_a.log" 2>"$RESULTS_DIR/tenant_a.err" &
A_PID=$!
A_START=$(date +%s)
echo "$A_PID" >"$RESULTS_DIR/tenant_a.pid"

last_iter=$iter
last_progress=$(date +%s)
while kill -0 "$A_PID" 2>/dev/null; do
    if ! kill -0 "$B_PID" 2>/dev/null; then
        fail "Tenant B exited while Tenant A was still migrating"
    fi
    mis=$(hb_field "$HB" mismatches || true)
    gemm=$(hb_field "$HB" gemm_mismatches || true)
    iter=$(hb_field "$HB" iter || true)
    [[ "$mis" == "0" && "$gemm" == "0" ]] \
        || fail "Tenant B during migration: sentinel mismatches=${mis:-missing} gemm_mismatches=${gemm:-missing}"
    now=$(date +%s)
    if [[ -n "$iter" && "$iter" -gt "$last_iter" ]]; then
        last_iter=$iter
        last_progress=$now
    fi
    if (( now - last_progress > STALL_S )); then
        fail "Tenant B made no progress for ${STALL_S}s (iter=$last_iter)"
    fi
    if (( now - A_START > A_TIMEOUT_S )); then
        # Tenant A hung while B stayed healthy. The stall check only covers B,
        # so this is the bound on A itself.
        kill -KILL "$A_PID" 2>/dev/null || true
        # Bounded wait. A process stuck in a kernel or GPU wait may not die on
        # SIGKILL right away, and an unbounded wait would defeat the timeout.
        for _ in $(seq 1 15); do
            kill -0 "$A_PID" 2>/dev/null || break
            sleep 1
        done
        A_PID=""
        "$AMD_SMI" process --json >"$RESULTS_DIR/amdsmi_process_a_timeout.json" 2>&1 || true
        dmesg -T --since "$DMESG_SINCE" >"$RESULTS_DIR/dmesg_a_timeout.txt" 2>&1 \
            || dmesg -T >"$RESULTS_DIR/dmesg_a_timeout.txt" 2>&1 || true
        fail "Tenant A did not finish within ${A_TIMEOUT_S}s (B last iter=$last_iter). Killed. See dmesg_a_timeout.txt and amdsmi_process_a_timeout.json"
    fi
    sleep 2
done
wait "$A_PID"
A_STATUS=$?
A_PID=""
[[ "$A_STATUS" -eq 0 ]] || fail "Tenant A exited $A_STATUS. See tenant_a.log"
grep -q "^PASS tenant_a cycles=$CYCLES$" "$RESULTS_DIR/tenant_a.log" \
    || fail "Tenant A did not complete $CYCLES clean cycles"
CYCLES_SEEN=$(grep -c '^CYCLE ' "$RESULTS_DIR/tenant_a.log" || true)
CLEAN_SEEN=$(grep -c '^CYCLE .*cpu_mismatches=0 gpu_mismatches=0' "$RESULTS_DIR/tenant_a.log" || true)
[[ "$CYCLES_SEEN" -eq "$CYCLES" && "$CLEAN_SEEN" -eq "$CYCLES" ]] \
    || fail "Expected $CYCLES clean cycles, saw $CYCLES_SEEN CYCLE lines and $CLEAN_SEEN clean"
A_BDF_GOT=$(awk -F= '/^DEVICE_BDF=/ {print tolower($2); exit}' "$RESULTS_DIR/tenant_a.log" | tr -d '[:space:]')
[[ "$A_BDF_GOT" == "$A_BDF" ]] || fail "Tenant A ran on $A_BDF_GOT, expected $A_BDF"
log "Tenant A finished $CYCLES cycles on $A_BDF_GOT"

sleep 5
proc_rc=0
proc_out=$("$AMD_SMI" process --json 2>&1) || proc_rc=$?
printf '%s\n' "$proc_out" >"$RESULTS_DIR/amdsmi_process_after_a.txt"
if [[ "$proc_rc" -ne 0 || -z "$proc_out" ]]; then
    block "amd-smi process query failed (${proc_rc}) after Tenant A exited"
fi
if grep -q 'tenant_a' <<<"$proc_out"; then
    fail "tenant_a is still visible in amd-smi process after exit"
fi
log "Tenant A is gone from amd-smi process"
log "Waiting up to ${RECLAIM_WAIT_S}s for VRAM on $A_BDF to recover"
vram_limit=$((A_VRAM_BEFORE + RECLAIM_TOLERANCE_MB * 1024 * 1024))
reclaim_deadline=$(( $(date +%s) + RECLAIM_WAIT_S ))
reclaim_ok=0
while (( $(date +%s) < reclaim_deadline )); do
    if ! kill -0 "$B_PID" 2>/dev/null; then
        fail "Tenant B exited while waiting for Tenant A's VRAM to recover"
    fi
    mis=$(hb_field "$HB" mismatches || true)
    gemm=$(hb_field "$HB" gemm_mismatches || true)
    [[ "$mis" == "0" && "$gemm" == "0" ]] \
        || fail "Tenant B while VRAM was recovering: sentinel mismatches=${mis:-missing} gemm_mismatches=${gemm:-missing}"
    A_VRAM_AFTER=$(read_vram_used "$A_BDF" after) \
        || block "could not read used VRAM on $A_BDF after Tenant A exited (see vram_after.json)"
    log "VRAM used on $A_BDF after Tenant A: $A_VRAM_AFTER bytes"
    if [[ "$A_VRAM_AFTER" -le "$vram_limit" ]]; then
        reclaim_ok=1
        break
    fi
    sleep 5
done
if [[ "$reclaim_ok" -ne 1 ]]; then
    fail "VRAM on $A_BDF did not recover within ${RECLAIM_WAIT_S}s: before=$A_VRAM_BEFORE after=$A_VRAM_AFTER tolerance=${RECLAIM_TOLERANCE_MB}MiB"
fi
log "VRAM on $A_BDF is within ${RECLAIM_TOLERANCE_MB} MiB of the pre-A sample"

log "Quiet window ${QUIET_S}s"
quiet_deadline=$(( $(date +%s) + QUIET_S ))
while (( $(date +%s) < quiet_deadline )); do
    if ! kill -0 "$B_PID" 2>/dev/null; then
        fail "Tenant B exited during the quiet window"
    fi
    mis=$(hb_field "$HB" mismatches || true)
    gemm=$(hb_field "$HB" gemm_mismatches || true)
    iter=$(hb_field "$HB" iter || true)
    [[ "$mis" == "0" && "$gemm" == "0" ]] \
        || fail "Tenant B after Tenant A exited: sentinel mismatches=${mis:-missing} gemm_mismatches=${gemm:-missing}"
    now=$(date +%s)
    if [[ -n "$iter" && "$iter" -gt "$last_iter" ]]; then
        last_iter=$iter
        last_progress=$now
    fi
    if (( now - last_progress > STALL_S )); then
        fail "Tenant B stalled after Tenant A exited"
    fi
    sleep 2
done

log "Stopping tenant B"
kill -TERM "$B_PID" 2>/dev/null || true
wait "$B_PID"
B_STATUS=$?
B_PID=""
[[ "$B_STATUS" -eq 0 ]] || fail "Tenant B exited $B_STATUS after SIGTERM"
grep -Eq '^PASS tenant_b .*mismatches=0 gemm_mismatches=0' "$RESULTS_DIR/tenant_b.log" \
    || fail "Tenant B did not pass its final sentinel and GEMM checks"

dmesg_ok=0
if dmesg -T --since "$DMESG_SINCE" >"$RESULTS_DIR/dmesg.txt" 2>"$RESULTS_DIR/dmesg.err"; then
    dmesg_ok=1
elif dmesg -T >"$RESULTS_DIR/dmesg.txt" 2>>"$RESULTS_DIR/dmesg.err"; then
    dmesg_ok=1
    log "dmesg --since failed; checked the full ring buffer"
fi
if [[ "$dmesg_ok" -ne 1 ]]; then
    block "dmesg collection failed (see dmesg.err)"
fi
if grep -Ei 'GPU reset|ring .*timeout|queue timeout|Queue hang|kfd:.*[Ff]ault|Guilty|MES failed|HWS hang' \
        "$RESULTS_DIR/dmesg.txt" >"$RESULTS_DIR/dmesg_hits.txt"; then
    fail "dmesg shows a KFD fault, GPU reset, or queue timeout (see dmesg_hits.txt)"
fi
log "dmesg window has no KFD fault, GPU reset, or queue timeout"

RESULT=0
REASON="tenant A completed $CYCLES migration cycles; VRAM on $A_BDF recovered within ${RECLAIM_TOLERANCE_MB} MiB; tenant B sentinel and GEMM stayed correct"
log "PASS: $REASON"
exit 0
