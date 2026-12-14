# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_kernel_selection_table.py -- roc-optiq Kernel Selection Table validation.

Validates the Kernel Selection Table in the Kernel Details view:
    1.  (STEP A) Mandatory columns (Name, Duration, Invocations) present and
                 sorted by Duration descending by default; at least one kernel
                 row exists after loading a .db.
    2.  (STEP B) Add Metric: SetExternalQuery injects a GPU metric as a new
                 column; MetricColumnCount increases by exactly 1.
    3.  (STEP C) Name LIKE filter via SetQuery narrows rows so that all displayed
                 names match the pattern.
    4.  (STEP D) Numeric column filter via SetQuery with 6 supported operators
                 (>, >=, <, =, <=, !=) keeps only rows satisfying the predicate.
    5.  (STEP E) Combined filter (Name LIKE AND numeric) applies as logical AND;
                 result count <= each individual filter result count.
    6.  (STEP F) Duration sort ascending then descending — both directions
                 confirmed via KernelMetricTableTestPeer.
    7.  (STEP G) Kernel selection propagates to all four views: Memory Chart,
                 System Speed-of-Light, Kernel Roofline, and Table View all
                 update when a different kernel is selected.
    8.  (STEP H) Hide / restore table: m_show_kernel_table flag toggles and
                 restores (eye icon behaviour).
    9.  (STEP I) Bar chart toggle: global show/hide and per-column toggle both
                 work via m_bar_chart_columns.
    10. (STEP J) Hover clipped kernel name: kernel name data non-empty and
                 TABLE_TOOLTIP_MAX_WIDTH defined (tooltip path confirmed).
    11. (STEP K) Right-click copy: CellMenuTarget set correctly and
                 COPY_DATA_NOTIFICATION string defined (clipboard path).

Requires ROCm >= 7.14.0.  On older ROCm the test is skipped.

Pass criteria: binary exits 0 AND all 8 step rows are present in stdout AND
the OVERALL row reports PASS.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/roc_optiq/:
    hw.gpu, layer.runtime, ci.nightly, e2e.stack, os.linux

Explicit markers:
    runtime.medium

Run command:
    pytest tests/e2e/roc_optiq/test_kernel_selection_table.py -v --gpu-arch gfx942 \\
        -m "hw.gpu and ci.nightly"
"""

from __future__ import annotations

import logging
import os
import re
import shlex

from packaging.version import Version
import pytest

from tests.e2e.roc_optiq.test_tooltip_column import (
    _ensure_profile_app,
    _generate_compute_db,
    _run_ui_test,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_TEST_BINARY_NAME = "roc-optiq-tests"
_TEST_FILTER = "compute_kernel_selection_table_validation"
_WORKLOAD_NAME = "roc_optiq_workload"
_EXPECTED_STEP_COUNT = 11  # STEP A, B, C, D, E, F, G, H, I, J, K
_MIN_ROCM_VERSION = "7.14.0"

# ---------------------------------------------------------------------------
# Test function
# ---------------------------------------------------------------------------


@pytest.mark.runtime.medium  # type: ignore[attr-defined]
def test_kernel_selection_table_validation(
    target_executor,
    roc_optiq_build: dict,
    framework_config,
    request,
    tmp_path,
):
    """Validate roc-optiq Kernel Selection Table in Kernel Details.

    Steps:
        A. Mandatory columns (Name, Duration, Invocations) present; default sort
           is Duration descending; at least one kernel row exists.
        B. Add Metric: SetExternalQuery increases MetricColumnCount by 1.
        C. Name LIKE filter via SetQuery narrows rows correctly.
        D. Numeric Duration filter with 6 operators (>, >=, <, =, <=, !=).
        E. Combined AND filter result <= each individual filter result.
        F. Duration sort ascending then descending — both directions confirmed.
        G. SelectKernel() propagates to Memory Chart, SoL, Kernel Roofline, and
           Table View (all 4 views update).
        H. m_show_kernel_table flag toggles and restores (eye icon).
        I. Bar chart global show/hide and per-column toggle both work.
        J. Kernel name data non-empty for hover-clipped-name tooltip.
        K. CellMenuTarget set for right-click copy; COPY_DATA_NOTIFICATION defined.

    Skipped on ROCm < 7.14.0.  All 11 steps must PASS and the binary must exit 0.
    """
    build_timeout = float(framework_config.therock.build_timeout_secs)
    work_dir = str(tmp_path / "roc_optiq_work")
    build_dir = roc_optiq_build["build_dir"]
    # Resolve ROCm path: fixture dict (if set) → --rock-dir CLI → ROCK_DIR env → /opt/rocm
    rocm_dir = (
        roc_optiq_build.get("rocm_dir")
        or request.config.getoption("--rock-dir", default=None)
        or os.environ.get("ROCK_DIR")
        or os.environ.get("ROCM_TEST_THEROCK_ROCK_DIR")
        or framework_config.therock.rock_dir
        or "/opt/rocm"
    )

    # --- ROCm version gate ---
    # Parse the version from the rocm_dir path, e.g. /opt/rocm-10.2.0 → "10.2.0".
    # If the path carries no version suffix, skip the gate (let the run proceed).
    version_match = re.search(r"rocm[-_](\d+\.\d+\.\d+)", rocm_dir)
    if version_match:
        detected_version = version_match.group(1)
        if Version(detected_version) < Version(_MIN_ROCM_VERSION):
            pytest.skip(
                f"roc_optiq kernel_selection_table test requires ROCm >= {_MIN_ROCM_VERSION}; "
                f"detected {detected_version} from path '{rocm_dir}'. Skipping."
            )

    work_dir_q = shlex.quote(work_dir)
    mkdir_result = target_executor.run(f"mkdir -p {work_dir_q}", timeout=15.0)
    assert mkdir_result.ok, (
        f"roc_optiq: failed to create work directory (exit={mkdir_result.exit_code}):\n"
        f"{mkdir_result.stderr[:500]}"
    )

    # --- Build the HIP profile target app ---
    logger.info("roc_optiq: building HIP profile app (ROCm: %s)", rocm_dir)
    app_path = _ensure_profile_app(target_executor, work_dir, rocm_dir, build_timeout)
    app_cmd = shlex.quote(app_path)

    # --- Generate rocprof-compute .db file ---
    logger.info("roc_optiq: generating rocprof-compute database")
    db_file = _generate_compute_db(
        target_executor,
        workload_name=_WORKLOAD_NAME,
        app_cmd=app_cmd,
        work_dir=work_dir,
        rocm_dir=rocm_dir,
        build_timeout=build_timeout,
    )

    # --- Run the headless UI test binary ---
    logger.info("roc_optiq: running headless UI validation (filter=%s)", _TEST_FILTER)
    ui_result = _run_ui_test(
        target_executor,
        build_dir=build_dir,
        db_file=db_file,
        test_filter=_TEST_FILTER,
        work_dir=work_dir,
        ui_timeout=600.0,
    )

    stdout = ui_result["stdout"]
    exit_code = ui_result["exit_code"]

    # Filter binary output: drop [roc-optiq-log] [debug] lines (noisy widget
    # teardown) and blank lines, keeping only TEST output, step tables, and
    # the OVERALL summary.
    debug_line_re = re.compile(r"\[roc-optiq-log\]")
    filtered_lines = [
        line for line in stdout.splitlines()
        if line.strip() and not debug_line_re.search(line)
    ]
    logger.info(
        "roc-optiq-tests results:\n%s",
        "\n".join(filtered_lines),
    )

    # --- Assert binary exit code ---
    assert exit_code == 0, (
        f"roc-optiq-tests exited with code {exit_code}.\n"
        f"stdout (last 3000 chars):\n{stdout[-3000:]}\n"
        f"stderr:\n{ui_result['stderr'][-500:]}"
    )

    # --- Enforce step count before asserting OVERALL ---
    step_re = re.compile(r"\|\s*(Step\s+[A-K])\s*\|([^|]+)\|\s*(PASS|FAIL)\s*\|", re.IGNORECASE)
    step_results = [(m.group(1).strip(), m.group(3).strip()) for m in step_re.finditer(stdout)]
    if len(step_results) != _EXPECTED_STEP_COUNT:
        pytest.fail(
            f"roc-optiq kernel_selection_table: expected {_EXPECTED_STEP_COUNT} step rows "
            f"in output, got {len(step_results)} — binary may have crashed or not printed "
            f"all results.\nstdout (last 3000 chars):\n{stdout[-3000:]}"
        )

    # --- Primary assertion: OVERALL row in the C++ summary table must be PASS ---
    overall_pass_re = re.compile(r"\|\s*OVERALL\s*\|[^|]*\|\s*PASS\s*\|", re.IGNORECASE)
    overall_fail_re = re.compile(r"\|\s*OVERALL\s*\|[^|]*\|\s*FAIL\s*\|", re.IGNORECASE)

    if overall_fail_re.search(stdout):
        pytest.fail(
            f"roc-optiq Kernel Selection Table validation OVERALL FAILED.\n"
            f"Step results: {', '.join(f'{s}: {r}' for s, r in step_results)}\n"
            f"stdout (last 3000 chars):\n{stdout[-3000:]}"
        )

    assert overall_pass_re.search(stdout), (
        f"roc-optiq-tests: OVERALL PASS line not found in output — "
        f"binary may have crashed or not printed results.\n"
        f"stdout (last 3000 chars):\n{stdout[-3000:]}"
    )

    logger.info(
        "roc_optiq: OVERALL PASS — all Step A/B/C/D/E/F/G/H/I/J/K Kernel Selection "
        "Table validations passed"
    )
