#!/usr/bin/env bash
# Separate session from run.sh. If the runner is killed or left stopped,
# SIGKILL the tenants and restore the original compute and memory modes.
set -u

RESULTS_DIR=${1:?}
RUNNER_PID=${2:?}
POLL_S=5
STOPPED_LIMIT=10
DEAD_GRACE=15
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

AMD_SMI=""
TARGET_BDF0=""
ORIG_MODE=""
ORIG_MEM=""
SKIP_RESTORE=1
MODE_CHANGED=0
MEM_CHANGED=0
MEMORY_STAGED=0

log() { printf '%s\n' "$*" >>"$RESULTS_DIR/reclaim.log"; }

# shellcheck source=partition_lib.sh
source "$SCRIPT_DIR/partition_lib.sh"

read_env() {
    [[ -f "$RESULTS_DIR/reclaim.env" ]] || return 0
    local k v
    while IFS='=' read -r k v; do
        case "$k" in
            AMD_SMI) AMD_SMI=$v ;;
            TARGET_BDF0) TARGET_BDF0=$v ;;
            ORIG_MODE) ORIG_MODE=$v ;;
            ORIG_MEM) ORIG_MEM=$v ;;
            SKIP_RESTORE) SKIP_RESTORE=$v ;;
            MODE_CHANGED) MODE_CHANGED=$v ;;
            MEM_CHANGED) MEM_CHANGED=$v ;;
            MEMORY_STAGED) MEMORY_STAGED=$v ;;
        esac
    done <"$RESULTS_DIR/reclaim.env"
}

proc_state() {
    [[ -r "/proc/$1/status" ]] || return 1
    awk '/^State:/ { print $2; exit }' "/proc/$1/status"
}

stopped_for=0
while true; do
    if [[ ! -d "/proc/$RUNNER_PID" ]]; then
        sleep "$DEAD_GRACE"
        [[ -f "$RESULTS_DIR/cleanup.done" ]] && exit 0
        break
    fi
    st=$(proc_state "$RUNNER_PID" || true)
    case "$st" in
        T*|t*)
            stopped_for=$((stopped_for + POLL_S))
            if (( stopped_for >= STOPPED_LIMIT )); then
                break
            fi
            ;;
        *)
            stopped_for=0
            ;;
    esac
    sleep "$POLL_S"
done

read_env
declare -a pids=()
for f in tenant_a.pid tenant_b.pid; do
    [[ -f "$RESULTS_DIR/$f" ]] || continue
    p=$(tr -d '[:space:]' <"$RESULTS_DIR/$f")
    [[ -n "$p" ]] && pids+=("$p")
done
if [[ -d "/proc/$RUNNER_PID" ]]; then
    while read -r child; do
        # $$ is this watchdog. It stays a child of the runner when setsid execs
        # in place, and it must not SIGKILL itself before the restore.
        [[ -n "$child" && "$child" != "$$" ]] && pids+=("$child")
    done < <(pgrep -P "$RUNNER_PID" || true)
    pids+=("$RUNNER_PID")
fi

for p in "${pids[@]+"${pids[@]}"}"; do
    kill -CONT "$p" 2>/dev/null || true
done
sleep 1
for p in "${pids[@]+"${pids[@]}"}"; do
    kill -KILL "$p" 2>/dev/null || true
done

log "reaped $(date -u +%Y-%m-%dT%H:%M:%SZ) runner=$RUNNER_PID"
if [[ "$SKIP_RESTORE" -eq 0 && -n "$AMD_SMI" && -n "$TARGET_BDF0" && -n "$ORIG_MODE" \
      && ( "$MODE_CHANGED" -eq 1 || "$MEM_CHANGED" -eq 1 ) ]]; then
    if [[ "$MEM_CHANGED" -eq 1 && -z "$ORIG_MEM" ]]; then
        log "memory mode changed but ORIG_MEM is empty; partition not restored"
        exit 1
    fi
    # Bounded retry. A failed restore leaves cleanup.done absent, and the
    # runner's own exit handler has no further attempt after a kill.
    restored=0
    for attempt in 1 2 3; do
        sleep 2
        if restore_partitions; then
            restored=1
            break
        fi
        log "restore attempt $attempt failed; retrying"
        sleep 10
    done
    [[ "$restored" -eq 1 ]] || { log "FAIL: partitions not restored after 3 attempts"; exit 1; }
else
    log "restore skipped (skip=$SKIP_RESTORE changed=$MODE_CHANGED mem_changed=$MEM_CHANGED mode=$ORIG_MODE mem=$ORIG_MEM)"
fi

exit 0
