# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_table_view.py -- roc-optiq Table View full-coverage validation.

Validates:
    1. (STEP 1-2) All 15 expected category tabs are present in Table View.
    2. (STEP 3)   Metric pin: select a metric checkbox, confirm it is pinned,
                  confirm pinning persists while scrolling, unpin restores count.
    3. (STEP 4)   Header sticky on scroll: a category with many rows scrolls
                  while the frozen header row stays visible.
    4. (STEP 5)   Send metric to Kernel Details: SetExternalQuery adds a column
                  to the Kernel Details metric table.

Pass criteria: binary exits 0 AND the OVERALL row in the C++ summary table
reports PASS (Steps 1-5 all PASS).

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/roc_optiq/:
    hw.gpu, layer.runtime, ci.comprehensive, e2e.stack, os.linux

Explicit markers:
    runtime.medium

Run command:
    pytest tests/e2e/roc_optiq/test_table_view.py -v --gpu-arch <gfxid> \\
        -m hw.gpu --tier=comprehensive
"""

from __future__ import annotations

import logging
import os
import re
import shlex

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
_TEST_FILTER = "compute_table_view_full_coverage"
_WORKLOAD_NAME = "roc_optiq_workload"
_EXPECTED_STEP_COUNT = 5  # STEP 1-5 (numeric labels)

# ---------------------------------------------------------------------------
# Test function
# ---------------------------------------------------------------------------


@pytest.mark.runtime.medium  # type: ignore[attr-defined]
def test_table_view_full_coverage(
    target_executor,
    roc_optiq_build: dict,
    framework_config,
    request,
    tmp_path,
):
    """Validate roc-optiq Table View: category tabs, metric pin, scroll, send-to-KD.

    Steps:
        1-2. All 15 expected category tabs present in Table View.
        3.   Metric pin persists while scrolling and can be undone.
        4.   Header stays visible (frozen) while the category body scrolls.
        5.   Send Metric to Kernel Details adds a column to the KD table.

    All five steps must PASS and the binary must exit 0.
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

    work_dir_q = shlex.quote(work_dir)
    mkdir_result = target_executor.run(f"mkdir -p {work_dir_q}", timeout=15.0)
    assert mkdir_result.ok, (
        f"roc_optiq: failed to create work directory (exit={mkdir_result.exit_code}):\n" f"{mkdir_result.stderr[:500]}"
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
    filtered_lines = [line for line in stdout.splitlines() if line.strip() and not debug_line_re.search(line)]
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
    step_re = re.compile(r"\|\s*(Steps?\s+[\d\-]+)\s*\|([^|]+)\|\s*(PASS|FAIL)\s*\|", re.IGNORECASE)
    step_results = [(m.group(1).strip(), m.group(3).strip()) for m in step_re.finditer(stdout)]
    if len(step_results) != _EXPECTED_STEP_COUNT:
        pytest.fail(
            f"roc-optiq Table View: expected {_EXPECTED_STEP_COUNT} step rows in output, "
            f"got {len(step_results)} — binary may have crashed or not printed all results.\n"
            f"stdout (last 3000 chars):\n{stdout[-3000:]}"
        )

    # --- Primary assertion: OVERALL row in the C++ summary table must be PASS ---
    overall_pass_re = re.compile(r"\|\s*OVERALL\s*\|[^|]*\|\s*PASS\s*\|", re.IGNORECASE)
    overall_fail_re = re.compile(r"\|\s*OVERALL\s*\|[^|]*\|\s*FAIL\s*\|", re.IGNORECASE)

    if overall_fail_re.search(stdout):
        pytest.fail(
            f"roc-optiq Table View full-coverage OVERALL FAILED.\n"
            f"Step results: {', '.join(f'{s}: {r}' for s, r in step_results)}\n"
            f"stdout (last 3000 chars):\n{stdout[-3000:]}"
        )

    assert overall_pass_re.search(stdout), (
        f"roc-optiq-tests: OVERALL PASS line not found in output — "
        f"binary may have crashed or not printed results.\n"
        f"stdout (last 3000 chars):\n{stdout[-3000:]}"
    )

    logger.info("roc_optiq: OVERALL PASS — all Step 1-5 Table View validations passed")
