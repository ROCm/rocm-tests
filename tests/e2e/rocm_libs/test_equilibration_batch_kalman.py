# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_equilibration_batch_kalman.py -- rocSOLVER equilibration / batch / Kalman workflows.

Binary: tests/e2e/rocm_libs/src/equilibration_batch_kalman.cpp

Validates three integrated rocSOLVER + rocBLAS workflows in one binary:
    1. Matrix equilibration and scaling (GETRF + GETRS, double precision).
    2. Asynchronous batched Cholesky across multiple HIP streams (ZPOTRF).
    3. Kalman filter update cycle (DGEMM + DPOTRF + DTRSM).

PASS: exit 0 and all three success lines in the output, with none of the failure or
crash patterns below anywhere in stdout/stderr.
"""

import re

import pytest

from tests.e2e.rocm_libs._workload import solver_workload

_PASS_MARKERS = (
    "Equilibration workflow completed successfully!",
    "Async batch processing completed successfully!",
    "Kalman filter update completed successfully!",
)
# Case-sensitive.
_FAIL_PATTERNS = ("FAILED", "Error", "ERROR", "Aborted", "failed!")
# Case-insensitive.
_CRASH_PATTERNS = ("core dumped", "Aborted", "Segmentation fault", "No such file or directory", "EXIT_CODE=134")


@pytest.mark.os.both
@pytest.mark.runtime.medium
def test_equilibration_batch_kalman(
    target_executor,
    binary_cmd,
    equilibration_batch_kalman_binary: str,
    rocblas_library_guard,
    workload_scale: str,
    gpu_arch: str | None,
):
    """Validate the rocSOLVER equilibration/batch/Kalman triple workflow."""
    wl = solver_workload("equilibration_batch_kalman", workload_scale, gpu_arch)
    result = target_executor.run(
        binary_cmd(equilibration_batch_kalman_binary, wl.args),
        timeout=wl.timeout,
    )
    output = f"{result.stdout}\n{result.stderr}"
    detail = f"exit={result.exit_code}\nstdout: {result.stdout[:3000]}\nstderr: {result.stderr[:800]}"

    assert result.ok, f"equilibration_batch_kalman failed ({detail})"
    for pattern in _FAIL_PATTERNS:
        assert not re.search(pattern, output), f"failure pattern {pattern!r} in output ({detail})"
    for pattern in _CRASH_PATTERNS:
        assert not re.search(pattern, output, re.IGNORECASE), f"crash pattern {pattern!r} in output ({detail})"
    for marker in _PASS_MARKERS:
        assert marker in output, f"expected {marker!r} in output ({detail})"
