#!/usr/bin/env bash
# Run this suite; console output, JUnit XML and the report land in results/<timestamp>/.
# Set HF_RESULTS to put them elsewhere, HF_EVIDENCE=1 to also refresh logs/reference-run.txt.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
common="$(cd ../common && pwd -P)"
results="${HF_RESULTS:-results/$(date +%Y%m%d-%H%M%S)}"
mkdir -p "${results}"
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
    if [[ -f "${results}/summary.md" ]]; then
        rm -rf logs && PYTHONPATH="${common}" python3 -m hftest.evidence "${results}" logs
    else
        echo "HF_EVIDENCE=1: no summary.md in ${results}; logs/ left unchanged." >&2
    fi
fi
exit "${rc}"
