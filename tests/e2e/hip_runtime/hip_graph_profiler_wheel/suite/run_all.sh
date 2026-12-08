#!/usr/bin/env bash
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Runner for ROCm Graph + Profiling Deadlock Detection Tests
#
# Usage:
#   ./run_all.sh                       # Run all tests
#   ./run_all.sh --tier1               # Run Tier-1 blocker tests only
#   ./run_all.sh -k "TestSignal"       # Run specific test class/pattern
#   ./run_all.sh --html=report.html    # Generate HTML report (requires pytest-html)

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export PROFILING="${PROFILING:-1}"
export USE_GRAPH="${USE_GRAPH:-1}"
export HIP_LAUNCH_BLOCKING="${HIP_LAUNCH_BLOCKING:-0}"
export ROCBLAS_USE_HIPBLASLT="${ROCBLAS_USE_HIPBLASLT:-1}"
export MIOPEN_FIND_MODE="${MIOPEN_FIND_MODE:-3}"
export MIOPEN_FIND_ENFORCE="${MIOPEN_FIND_ENFORCE:-3}"

TIER1_TESTS=(
    "test_graph_profiling.py::TestGraphReplayUnderProfiling::test_graph_replay_completes_with_profiling"
    "test_graph_profiling.py::TestProfilerGraphBlocker::test_exact_repro_config_bfloat16"
    "test_e2e_pipeline.py::TestE2EPipeline::test_full_training_pipeline_with_graph_and_profiling"
)

TEST_FILES=(
    test_graph_profiling.py
    test_fusion_toggles.py
    test_high_freq_capture.py
    test_signal_dependency_stress.py
    test_batch_backend_variants.py
    test_capture_abort_watchdog.py
    test_e2e_pipeline.py
)

if [[ "${1:-}" == "--tier1" ]]; then
    shift
    echo "=== Running Tier-1 Blocker Tests ==="
    pytest -v --tb=long "${TIER1_TESTS[@]}" "$@"
elif [[ $# -gt 0 ]]; then
    echo "=== Running tests with custom args ==="
    pytest -v --tb=long "$@"
else
    echo "=== Running Full Test Suite ==="
    echo ""
    echo "hip_graph_profiler_stability"
    echo "Coverage:"
    echo "  Graph Replay Under Profiling"
    echo "  Fusion Toggle Combinations"
    echo "  High-Frequency Capture/Re-capture"
    echo "  Signal Dependency Cycle Detection"
    echo "  Signal Pool Size Stress"
    echo "  PyTorch Profiler + Graphs (Tier-1 Blocker)"
    echo "  Profile Markers Under Heavy Batch Fusion"
    echo "  Batch Size Sensitivity"
    echo "  FlashAttention / Aiter Backend Variants"
    echo "  End-to-End Vendor Benchmarking Pipeline"
    echo "  Capture Abort with Profiling Active"
    echo "  Forced Timeouts & Watchdogs"
    echo ""

    TOTAL_PASS=0
    TOTAL_FAIL=0
    FAILED_FILES=()

    for tf in "${TEST_FILES[@]}"; do
        echo "────────────────────────────────────────────────────────"
        echo ">>> $tf"
        echo "────────────────────────────────────────────────────────"
        if pytest -v --tb=long "$tf"; then
            TOTAL_PASS=$((TOTAL_PASS + 1))
        else
            TOTAL_FAIL=$((TOTAL_FAIL + 1))
            FAILED_FILES+=("$tf")
        fi
        echo ""
    done

    echo "============================================================"
    echo "=== Test Run Complete ==="
    echo "  Files passed : $TOTAL_PASS / ${#TEST_FILES[@]}"
    if [[ $TOTAL_FAIL -gt 0 ]]; then
        echo "  Files failed : $TOTAL_FAIL"
        for f in "${FAILED_FILES[@]}"; do echo "    - $f"; done
        exit 1
    fi
    echo "  All files passed."
fi
