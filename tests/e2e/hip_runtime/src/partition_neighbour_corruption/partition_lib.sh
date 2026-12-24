# Shared by run.sh and reclaim.sh. A killed runner restores both the compute
# mode and the memory mode through the same path the runner uses on exit.
# Callers define log() and set AMD_SMI, TARGET_BDF0, RESULTS_DIR, ORIG_MODE,
# ORIG_MEM, SKIP_RESTORE, MODE_CHANGED, and MEM_CHANGED.

# MI300X / MI325X pairs. The memory-partition count cannot exceed the
# compute-partition count, and NPS2 is only legal with DPX.
pair_ok() {
    case "$1:$2" in
        SPX:NPS1|DPX:NPS1|DPX:NPS2|TPX:NPS1|QPX:NPS1|QPX:NPS4|CPX:NPS1|CPX:NPS4)
            return 0 ;;
        *) return 1 ;;
    esac
}

publish_reclaim_env() {
    [[ -n "${RESULTS_DIR:-}" && -n "${ORIG_MODE:-}" ]] || return 0
    local tmp="$RESULTS_DIR/reclaim.env.tmp"
    cat >"$tmp" <<EOF
AMD_SMI=${AMD_SMI}
TARGET_BDF0=${TARGET_BDF0}
ORIG_MODE=${ORIG_MODE}
ORIG_MEM=${ORIG_MEM}
SKIP_RESTORE=${SKIP_RESTORE}
MODE_CHANGED=${MODE_CHANGED}
MEM_CHANGED=${MEM_CHANGED}
MEMORY_STAGED=${MEMORY_STAGED:-0}
EOF
    mv -f "$tmp" "$RESULTS_DIR/reclaim.env"
}

amdsmi_id_for_bdf() {
    "$AMD_SMI" list 2>/dev/null | awk -v b="$1" '
        /^GPU:/ { g = $2 }
        /BDF:/ { if (tolower($2) == tolower(b)) { print g; exit } }
    '
}

amdsmi_id() {
    amdsmi_id_for_bdf "$TARGET_BDF0"
}

partition_field() {
    local id
    id=$(amdsmi_id)
    [[ -n "$id" ]] || return 1
    "$AMD_SMI" static --gpu "$id" --partition 2>/dev/null \
        | awk -F: -v k="$1" '$1 ~ "^[ \t]*" k "$" { gsub(/[ \t]/, "", $2); print $2; exit }'
}

set_mode() {
    local id attempt
    # The flag is on disk before amd-smi runs, so a kill during the switch
    # still tells the watchdog which mode to put back.
    publish_reclaim_env
    for attempt in 1 2 3 4 5 6; do
        id=$(amdsmi_id)
        if [[ -z "$id" ]]; then
            echo "amd-smi does not list $TARGET_BDF0" >>"$RESULTS_DIR/amdsmi_set.log"
            return 1
        fi
        echo "--- $(date +%H:%M:%S) switch to $1 attempt $attempt" >>"$RESULTS_DIR/amdsmi_set.log"
        "$AMD_SMI" set --gpu "$id" --compute-partition "$1" >>"$RESULTS_DIR/amdsmi_set.log" 2>&1
        sleep 5
        [[ "$(partition_field ACCELERATOR_PARTITION)" == "$1" ]] && return 0
        sleep 10
    done
    return 1
}

kfd_is_held() {
    if command -v lsof >/dev/null 2>&1 && lsof /dev/kfd >/dev/null 2>&1; then
        return 0
    fi
    [[ -d /sys/class/kfd/kfd/proc ]] || return 1
    local proc
    for proc in /sys/class/kfd/kfd/proc/*; do
        [[ -e "$proc" ]] || continue
        return 0
    done
    return 1
}

show_kfd_holders() {
    command -v lsof >/dev/null 2>&1 && lsof /dev/kfd 2>/dev/null || true
    [[ -d /sys/class/kfd/kfd/proc ]] || return 0
    local proc pid comm
    for proc in /sys/class/kfd/kfd/proc/*; do
        [[ -e "$proc" ]] || continue
        pid=${proc##*/}
        comm=$(tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null || true)
        echo "kfd proc $pid ${comm:-unknown}"
    done
}

host_is_idle() {
    local busy
    busy=$("$AMD_SMI" process 2>/dev/null | grep 'PID:' || true)
    if [[ -n "$busy" ]]; then
        printf '%s\n' "$busy" | tee -a "$RESULTS_DIR/run.log"
        return 1
    fi
    if kfd_is_held; then
        show_kfd_holders | tee -a "$RESULTS_DIR/run.log" || true
        return 1
    fi
    return 0
}

reload_amdgpu() {
    host_is_idle || return 1
    log "Reloading amdgpu so the memory partition takes effect"
    {
        echo "--- $(date +%H:%M:%S) modprobe -r amdgpu && modprobe amdgpu"
        modprobe -r amdgpu && modprobe amdgpu
    } >>"$RESULTS_DIR/amdsmi_set.log" 2>&1 || return 1
    sleep 8
    return 0
}

set_memory() {
    local mode=$1 id current attempt attempt_log
    MEM_CHANGED=1
    # Set before amd-smi runs, so a kill during the stage step leaves the
    # watchdog a flag telling it a memory change may be pending.
    MEMORY_STAGED=1
    publish_reclaim_env
    id=$(amdsmi_id || true)
    attempt_log="$RESULTS_DIR/memory_set_${mode}.log"
    {
        echo "--- $(date +%H:%M:%S) memory $mode id ${id:-missing}"
        if [[ -n "$id" ]]; then
            printf 'Y\nY\n' | "$AMD_SMI" set --gpu "$id" --memory-partition "$mode"
        fi
    } >"$attempt_log" 2>&1 || true
    cat "$attempt_log" >>"$RESULTS_DIR/amdsmi_set.log"
    sleep 2
    current=$(partition_field MEMORY_PARTITION || true)
    if [[ "$current" == "$mode" ]]; then
        MEMORY_STAGED=0
        publish_reclaim_env
        log "Memory partition is $mode"
        return 0
    fi
    # Keep MEMORY_STAGED=1 on failure. A restore then costs one extra reload
    # at most and cannot miss a change that amd-smi did accept.
    if ! grep -q "Successfully set memory partition to $mode" "$attempt_log"; then
        log "amd-smi did not accept memory partition $mode"
        return 1
    fi
    log "Memory partition $mode is staged. Live mode is still ${current:-unknown}."
    reload_amdgpu || return 1
    for attempt in 1 2 3 4 5 6; do
        current=$(partition_field MEMORY_PARTITION || true)
        if [[ "$current" == "$mode" ]]; then
            MEMORY_STAGED=0
            publish_reclaim_env
            log "Memory partition is $mode after amdgpu reload"
            return 0
        fi
        sleep 5
    done
    log "After amdgpu reload, memory partition is ${current:-unknown}, expected $mode"
    return 1
}

# Reach target_compute and target_memory. An empty target_memory leaves NPS alone.
# Memory is moved through NPS1 when the current pair cannot host the target,
# because NPS4 cannot be cleared by switching straight to SPX or DPX.
apply_partitions() {
    local target_c=$1 target_m=$2
    local current_c current_m
    current_c=$(partition_field ACCELERATOR_PARTITION || true)
    current_m=$(partition_field MEMORY_PARTITION || true)
    [[ -n "$current_c" && -n "$current_m" ]] || return 1
    if [[ -z "$target_m" ]]; then
        [[ "$current_c" == "$target_c" ]] && return 0
        MODE_CHANGED=1
        set_mode "$target_c" || return 1
        return 0
    fi
    [[ "$current_c" == "$target_c" && "$current_m" == "$target_m" ]] && return 0
    if ! pair_ok "$target_c" "$current_m" && [[ "$current_m" != "NPS1" ]]; then
        log "Memory $current_m cannot host $target_c. Moving to NPS1 first."
        set_memory NPS1 || return 1
        current_c=$(partition_field ACCELERATOR_PARTITION || true)
        current_m=$(partition_field MEMORY_PARTITION || true)
    fi
    if ! pair_ok "$current_c" "$target_m"; then
        log "Compute $current_c cannot host $target_m. Setting $target_c first."
        MODE_CHANGED=1
        set_mode "$target_c" || return 1
        current_c=$target_c
    fi
    if [[ "$current_m" != "$target_m" ]]; then
        set_memory "$target_m" || return 1
        current_c=$(partition_field ACCELERATOR_PARTITION || true)
        current_m=$(partition_field MEMORY_PARTITION || true)
    fi
    if [[ "$current_c" != "$target_c" ]]; then
        MODE_CHANGED=1
        set_mode "$target_c" || return 1
    fi
    current_c=$(partition_field ACCELERATOR_PARTITION || true)
    current_m=$(partition_field MEMORY_PARTITION || true)
    [[ "$current_c" == "$target_c" && "$current_m" == "$target_m" ]]
}

# A staged memory change is invisible to partition_field, which reads the live
# mode. So when MEMORY_STAGED=1, re-issue the original mode and reload amdgpu
# unconditionally, then confirm the live mode matches before clearing the flag.
restore_staged_memory() {
    local id current attempt log_file="$RESULTS_DIR/memory_restore.log"
    [[ -n "${ORIG_MEM:-}" ]] || return 1
    id=$(amdsmi_id || true)
    [[ -n "$id" ]] || return 1
    log "Memory $ORIG_MEM may still be staged. Re-issuing it and reloading amdgpu."
    {
        echo "--- $(date +%H:%M:%S) restore staged memory $ORIG_MEM id $id"
        printf 'Y\nY\n' | "$AMD_SMI" set --gpu "$id" --memory-partition "$ORIG_MEM"
    } >"$log_file" 2>&1 || true
    cat "$log_file" >>"$RESULTS_DIR/amdsmi_set.log"
    grep -q "Successfully set memory partition to $ORIG_MEM" "$log_file" || return 1
    reload_amdgpu || return 1
    for attempt in 1 2 3 4 5 6; do
        current=$(partition_field MEMORY_PARTITION || true)
        if [[ "$current" == "$ORIG_MEM" ]]; then
            MEMORY_STAGED=0
            publish_reclaim_env
            log "Staged memory cleared; live memory partition is $ORIG_MEM"
            return 0
        fi
        sleep 5
    done
    log "After amdgpu reload, memory partition is ${current:-unknown}, expected $ORIG_MEM"
    return 1
}

restore_partitions() {
    if [[ "${MEMORY_STAGED:-0}" -eq 1 ]]; then
        restore_staged_memory || { log "FAIL: could not clear staged memory $ORIG_MEM on $TARGET_BDF0"; return 1; }
    fi
    if [[ "$MEM_CHANGED" -eq 1 ]]; then
        if apply_partitions "$ORIG_MODE" "$ORIG_MEM"; then
            log "Restored compute $ORIG_MODE and memory $ORIG_MEM"
            return 0
        fi
        log "FAIL: could not restore $ORIG_MODE / $ORIG_MEM on $TARGET_BDF0"
        return 1
    fi
    if set_mode "$ORIG_MODE"; then
        log "Restored compute partition to $ORIG_MODE"
        return 0
    fi
    log "FAIL: could not restore $ORIG_MODE on $TARGET_BDF0"
    return 1
}
