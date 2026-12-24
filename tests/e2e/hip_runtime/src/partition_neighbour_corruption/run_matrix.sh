#!/usr/bin/env bash
# Sweep the MI300X/MI325X neighbour pairs. Each cell is one run.sh invocation,
# and each cell restores the original compute and memory mode before the next.
# Exit 1 if any cell failed. Otherwise exit 2 if any cell was blocked.
# Exit 0 only when every cell exited 0. A blocked cell must not hide a failure.
set -u
set -o pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
GPU=0
CYCLES=2
EXTRA=()

# Failure outranks blocked. fail=1 blocked=1 exits 1, not 2.
aggregate_status() {
    local fail=$1 blocked=$2
    if [[ "$fail" -gt 0 ]]; then
        return 1
    fi
    if [[ "$blocked" -gt 0 ]]; then
        return 2
    fi
    return 0
}

self_check_matrix() {
    local rc
    aggregate_status 1 1; rc=$?
    [[ "$rc" -eq 1 ]] || return 1
    aggregate_status 0 1; rc=$?
    [[ "$rc" -eq 2 ]] || return 1
    aggregate_status 0 0; rc=$?
    [[ "$rc" -eq 0 ]] || return 1
    aggregate_status 4 3; rc=$?
    [[ "$rc" -eq 1 ]] || return 1
    echo "self_check: PASS"
}

usage() {
    cat <<EOF
Usage: sudo $0 [options] [-- extra run.sh args]

  --gpu N       Physical GPU index, ordered by PCI address (default 0)
  --cycles N    Migration cycles for every cell (default 2)

Cells, in order:
  CPX NPS1 next
  CPX NPS4 next
  CPX NPS4 cross
  DPX NPS1 next
  DPX NPS2 next
  QPX NPS1 next
  QPX NPS4 next

next pins Tenant B to the following PCI function. cross pins Tenant B two
functions away, which on CPX+NPS4 is the next memory quadrant.
A blocked or failed cell does not stop the sweep.
Exit 1 if any cell failed. Otherwise exit 2 if any cell was blocked.
Exit 0 only when every cell exited 0.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu) GPU="$2"; shift 2 ;;
        --cycles) CYCLES="$2"; shift 2 ;;
        --self-check) self_check_matrix; exit $? ;;
        --) shift; EXTRA=("$@"); break ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
    esac
done

[[ "$(id -u)" -eq 0 ]] || { echo "Must run as root (sudo $0)" >&2; exit 2; }
[[ -x "$SCRIPT_DIR/run.sh" ]] || { echo "Missing $SCRIPT_DIR/run.sh" >&2; exit 2; }

STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT="$SCRIPT_DIR/results/matrix-$STAMP"
mkdir -p "$OUT"
SUMMARY="$OUT/summary.txt"
: >"$SUMMARY"

cells=(
    "CPX NPS1 next"
    "CPX NPS4 next"
    "CPX NPS4 cross"
    "DPX NPS1 next"
    "DPX NPS2 next"
    "QPX NPS1 next"
    "QPX NPS4 next"
)

pass=0
fail=0
blocked=0

for cell in "${cells[@]}"; do
    read -r mode memory neighbour <<<"$cell"
    echo "=== $mode $memory $neighbour ===" | tee -a "$SUMMARY"
    logf="$OUT/${mode}_${memory}_${neighbour}.log"
    "$SCRIPT_DIR/run.sh" --gpu "$GPU" --cycles "$CYCLES" \
        --mode "$mode" --memory "$memory" --neighbour "$neighbour" \
        ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee "$logf"
    rc=${PIPESTATUS[0]}
    results_path=$(grep -m1 '^Results: ' "$logf" | awk '{print $2}' || true)
    printf '%s %s %s exit=%s results=%s\n' \
        "$mode" "$memory" "$neighbour" "$rc" "${results_path:-}" | tee -a "$SUMMARY"
    case "$rc" in
        0) pass=$((pass + 1)) ;;
        2) blocked=$((blocked + 1)) ;;
        *) fail=$((fail + 1)) ;;
    esac
done

printf 'pass=%s fail=%s blocked=%s\n' "$pass" "$fail" "$blocked" | tee -a "$SUMMARY"
aggregate_status "$fail" "$blocked"
exit $?
