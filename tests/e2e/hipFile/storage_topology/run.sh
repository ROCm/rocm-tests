#!/usr/bin/env bash
# Run this suite; console output, JUnit XML and the report land in results/<timestamp>/.
# Set HF_RESULTS to put them elsewhere, HF_EVIDENCE=1 to also refresh logs/reference-run.txt
# (only from a full run, see evidence_refusal below; HF_EVIDENCE_FORCE=1 refreshes it anyway).
#
# The scenarios that build block stacks wipe NVMe drives, so they need two arguments (or their
# environment equivalents). Without them the run stops with an error (pytest exit code 4)
# before any test runs, because a run that skipped every scenario would look like a pass:
#   --hf-allow-destructive            HFTEST_ALLOW_DESTRUCTIVE=1
#   --hf-nvme-devices S1,S2,...       HFTEST_NVME_DEVICES=S1,S2,...
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
common="$(cd ../common && pwd -P)"
results="${HF_RESULTS:-results/$(date +%Y%m%d-%H%M%S)}"
mkdir -p "${results}"

# Print a banner when a mandatory argument is missing. pytest then stops the run with exit code 4
# (conftest.py, pytest_collection_modifyitems); --help and --collect-only are not affected.
missing_args_warning() {
    local want_help=0 have_allow=0 have_devices=0 args=("$@") i a v
    [[ "${HFTEST_ALLOW_DESTRUCTIVE:-}" == "1" ]] && have_allow=1
    v="${HFTEST_NVME_DEVICES:-}"
    [[ -n "${v//[[:space:],]/}" ]] && have_devices=1
    for ((i = 0; i < ${#args[@]}; i++)); do
        a="${args[i]}"
        case "${a}" in
        -h | --help | --co | --collect-only | --version) want_help=1 ;;
        --hf-allow-destructive) have_allow=1 ;;
        --hf-nvme-devices=*)
            v="${a#*=}"
            [[ -n "${v//[[:space:],]/}" ]] && have_devices=1
            ;;
        --hf-nvme-devices)
            v="${args[i + 1]:-}"
            [[ -n "${v//[[:space:],]/}" && "${v}" != -* ]] && have_devices=1
            ;;
        esac
    done
    ((want_help)) && return 0
    ((have_allow && have_devices)) && return 0
    cat <<'EOF'
==============================================================================
ERROR: mandatory arguments are missing. Every scenario needs NVMe drives, so the
run will stop with a non-zero exit code before any test runs.

EOF
    ((have_allow)) || cat <<'EOF'
  missing  --hf-allow-destructive
           Confirms that the drives you list may be WIPED (partitioned, formatted,
           discarded). Environment equivalent: HFTEST_ALLOW_DESTRUCTIVE=1

EOF
    ((have_devices)) || cat <<'EOF'
  missing  --hf-nvme-devices <serial1>,<serial2>,...
           The only drives the suite may destroy: blank NVMe namespaces, given as
           controller serial numbers (stable across reboots) or kernel names such as
           nvme1n1. Environment equivalent: HFTEST_NVME_DEVICES=<serial1>,<serial2>

EOF
    cat <<'EOF'
How to choose the drives:
  lsblk -d -o NAME,SERIAL,MODEL,SIZE,MOUNTPOINTS     # candidates and their serials
  sudo wipefs --no-act /dev/<name>                   # no output = no signatures
  Use only drives that hold no data. Drives with partitions, mounts, signatures or
  data are refused by the safety gate. How many are needed:
    1 drive: ext4, XFS, raw block, dm-crypt, NVMe-oF    2: LVM, MD RAID1
    3: LVM raid5, MD RAID0 / RAID5                      4: LVM raid10, MD RAID10 / RAID6

Example (whole suite):
  ./run.sh --hf-allow-destructive --hf-nvme-devices <serial1>,<serial2>,<serial3>,<serial4>

Also needed: passwordless sudo. See README.md, section "How to run".
==============================================================================
EOF
}

: >"${results}/console.txt"
missing_args_warning "$@" 2>&1 | tee -a "${results}/console.txt"

# Why this run must not replace logs/reference-run.txt (one reason per line; exit 1), or exit 0.
# The reference run is the whole suite on all four drives, so a run qualifies only if pytest ended
# with 0 or 1 (1 is expected: the reported defects fail on purpose), every collected test ran,
# none ended in a setup or teardown error, and none was skipped, except for the two host
# conditions that no drive count can fix (HF-STO-13 for want of an RDMA port, MD linear on a
# kernel without the md linear personality). That rules out -k / -m / node-id selections, runs
# with fewer than four drives, runs whose drives were all refused and runs in which everything
# was skipped.
evidence_refusal() {
    local rc="$1" collected
    if ((rc != 0 && rc != 1)); then
        echo "pytest exited with ${rc}"
        return 1
    fi
    collected=$(PYTHONPATH="${common}${PYTHONPATH:+:${PYTHONPATH}}" python3 -m pytest -c run.ini \
        -p hftest.plugin --collect-only -q 2>/dev/null | grep -c '::' || true)
    python3 - "${results}/results.json" "${collected}" <<'PY'
import json
import sys

tests = json.load(open(sys.argv[1]))["tests"]
collected = int(sys.argv[2])
HOST_SKIPS = ("RDMA", "md linear personality")
why = []
if len(tests) != collected:
    why.append(f"{len(tests)} of the {collected} collected tests ran")
for nodeid, t in sorted(tests.items()):
    name = nodeid.split("::")[-1]
    reason = t.get("skip_reason") or ""
    if t.get("outcome") == "skipped" and not any(k in reason for k in HOST_SKIPS):
        why.append(f"{name} was skipped: {reason[:120]}")
    bad = [r for r in t["regressions"] if r.startswith(("Setup failed", "Teardown failed"))]
    if t.get("outcome") == "error" or bad:
        why.append(f"{name} ended in an error: {(bad or ['error'])[0][:120]}")
print("\n".join(why))
sys.exit(1 if why else 0)
PY
}

set +e
# Load the plugin that defines the --hf-* options up front: pytest loads conftest.py only from
# the directories of existing path arguments, and HF_RESULTS or --hf-scratch can be outside.
PYTHONPATH="${common}${PYTHONPATH:+:${PYTHONPATH}}" python3 -m pytest -c run.ini -p hftest.plugin \
    --hf-results "${results}" --junitxml "${results}/junit.xml" "$@" 2>&1 |
    tee -a "${results}/console.txt"
rc=${PIPESTATUS[0]}
set -e
if [[ "${HF_EVIDENCE:-0}" == "1" ]]; then
    # A run that stopped before any test (missing arguments, exit code 4) has no summary.md; do
    # not replace the committed reference run with its error output.
    if [[ ! -f "${results}/summary.md" ]]; then
        echo "HF_EVIDENCE=1: no summary.md in ${results}; logs/reference-run.txt left unchanged." >&2
    elif [[ "${HF_EVIDENCE_FORCE:-0}" != "1" ]] && ! why=$(evidence_refusal "${rc}"); then
        {
            echo "HF_EVIDENCE=1: this run is not a full reference run, so logs/reference-run.txt is"
            echo "left unchanged (HF_EVIDENCE_FORCE=1 refreshes it anyway):"
            echo "  - ${why//$'\n'/$'\n'  - }"
        } >&2
    else
        PYTHONPATH="${common}" python3 -m hftest.evidence "${results}" logs
    fi
fi
exit "${rc}"
