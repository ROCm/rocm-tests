# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_kernel_sol.py -- roc-optiq Kernel Details kernel-level Speed-of-Light table validation.

Validates:
    1. (STEP A) Kernel SoL columns present (value columns: Average, Peak, optional
                Percent-of-Peak; Unit is framework-provided) AND values are
                kernel-scoped (source_type == Kernel, not workload aggregate).
    2. (STEP B) Percent-of-Peak identifies the limiting subsystem for the selected
                kernel (compute vs memory — Peak reference + both metric families).
    3. (STEP C) Metric names carry tooltip descriptions.
    4. (STEP D) Copy places the cell value on the clipboard and shows a
                copy-confirmation toast.
    5. (STEP E) Table refreshes when a different kernel is selected (values change).

Requires ROCm >= 7.14.0.  On older ROCm the test is skipped.

Pass criteria: binary exits 0 AND the OVERALL row in the C++ summary table
reports PASS (Steps A-E all PASS).

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/roc_optiq/:
    hw.gpu, layer.runtime, ci.nightly, e2e.stack, os.linux

Explicit markers:
    runtime.medium

Run command:
    pytest tests/e2e/roc_optiq/test_kernel_sol.py -v --gpu-arch gfx942 \\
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
_TEST_FILTER = "compute_kernel_sol_table_validation"
_WORKLOAD_NAME = "roc_optiq_workload"
_EXPECTED_STEP_COUNT = 5  # STEP A, B, C, D, E
_MIN_ROCM_VERSION = "7.14.0"

# Kernel SoL requires HBM bandwidth metrics; RDNA (gfx1xxx) has no HBM.
_SUPPORTED_ARCH_PREFIXES = ("gfx94", "gfx95")


def _check_arch(gpu_arch: str | None) -> None:
    """Skip when gpu_arch is set and not in the supported (datacenter) set."""
    if gpu_arch and not gpu_arch.startswith(_SUPPORTED_ARCH_PREFIXES):
        pytest.skip(
            f"roc_optiq kernel_sol test requires HBM-equipped GPU "
            f"(gfx94x/gfx95x); {gpu_arch} has no HBM column. Skipping."
        )


# ---------------------------------------------------------------------------
# Test function
# ---------------------------------------------------------------------------


@pytest.mark.runtime.medium  # type: ignore[attr-defined]
def test_kernel_sol_table_validation(
    target_executor,
    roc_optiq_build: dict,
    framework_config,
    gpu_arch,
    request,
    tmp_path,
):
    """Validate roc-optiq Kernel Details kernel-level System Speed-of-Light table.

    Steps:
        A. Kernel SoL columns present and values are per-kernel (not aggregate).
        B. Percent-of-Peak identifies whether THIS kernel is compute- or memory-bound.
        C. Metric names carry tooltip descriptions.
        D. Copy places the cell value on the clipboard and shows a confirmation toast.
        E. Table refreshes (values change) when a different kernel is selected.

    Skipped on ROCm < 7.14.0.  All five steps must PASS and the binary must exit 0.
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
                f"roc_optiq kernel_sol test requires ROCm >= {_MIN_ROCM_VERSION}; "
                f"detected {detected_version} from path '{rocm_dir}'. Skipping."
            )

    # --- GPU architecture gate ---
    _check_arch(gpu_arch)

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
    # teardown) and blank lines, keeping only TEST5 output, step tables, and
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

    # --- Primary assertion: OVERALL row in the C++ summary table must be PASS ---
    overall_pass_re = re.compile(r"\|\s*OVERALL\s*\|[^|]*\|\s*PASS\s*\|", re.IGNORECASE)
    overall_fail_re = re.compile(r"\|\s*OVERALL\s*\|[^|]*\|\s*FAIL\s*\|", re.IGNORECASE)

    if overall_fail_re.search(stdout):
        step_results = []
        for m in re.finditer(r"\|\s*(Step\s+[A-E])\s*\|([^|]+)\|\s*(PASS|FAIL)\s*\|", stdout, re.IGNORECASE):
            step_results.append(f"{m.group(1).strip()}: {m.group(3).strip()}")
        pytest.fail(
            f"roc-optiq Kernel SoL table validation OVERALL FAILED.\n"
            f"Step results: {', '.join(step_results) or 'none parsed'}\n"
            f"stdout (last 3000 chars):\n{stdout[-3000:]}"
        )

    assert overall_pass_re.search(stdout), (
        f"roc-optiq-tests: OVERALL PASS line not found in output — "
        f"binary may have crashed or not printed results.\n"
        f"stdout (last 3000 chars):\n{stdout[-3000:]}"
    )

    logger.info("roc_optiq: OVERALL PASS — all Step A/B/C/D/E Kernel SoL validations passed")
