#!/usr/bin/env bash
# Run this suite; console output, JUnit XML and the report land in results/<timestamp>/.
# Set HF_RESULTS to put them elsewhere, HF_EVIDENCE=1 to also refresh logs/reference-run.txt
# (only from a full run, see evidence_refusal below; HF_EVIDENCE_FORCE=1 refreshes it anyway).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
common="$(cd ../common && pwd -P)"
results="${HF_RESULTS:-results/$(date +%Y%m%d-%H%M%S)}"
mkdir -p "${results}"

# Why this run must not replace logs/reference-run.txt (one reason per line; exit 1), or exit 0.
# The reference run is the whole suite on claimed NVMe namespaces, so a run qualifies only if
# pytest ended with 0 or 1 (1 is expected: the reported defects fail on purpose), every collected
# test ran, none ended in a setup or teardown error, and none was skipped. That rules out -k / -m
# / node-id selections, emulated runs (HF-MC-03 needs a claimed namespace) and runs on hosts
# without the GPUs or drives a scenario needs.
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
why = []
if len(tests) != collected:
    why.append(f"{len(tests)} of the {collected} collected tests ran")
for nodeid, t in sorted(tests.items()):
    name = nodeid.split("::")[-1]
    if t.get("outcome") == "skipped":
        why.append(f"{name} was skipped: {(t.get('skip_reason') or '')[:120]}")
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
    tee "${results}/console.txt"
rc=${PIPESTATUS[0]}
set -e
if [[ "${HF_EVIDENCE:-0}" == "1" ]]; then
    # A run that stopped before any test has no summary.md; keep the committed reference run.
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
