# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_small_sliding_contact_trsv.py -- rocBLAS strided-batched TRSV big-batch smoke.

Validates 100,000 independent 3x3 triangular systems via rocBLAS STRSV (smoke: N=3, batch=100K).
Binary: tests/e2e/rocm_libs/src/small_sliding_contact.cpp
Checks: "PASSED" in stdout.
"""

import os

import pytest


@pytest.mark.os.both
@pytest.mark.ci.standard
@pytest.mark.runtime.fast
def test_small_sliding_contact_trsv(
    target_executor,
    ld_path: dict,
    small_sliding_contact_binary: str,
    rocblas_library_guard,
):
    """Validate rocBLAS big-batch STRSV for contact mechanics (N=3, batch=100K)."""
    if os.name == "nt":
        # cmd.exe: no ``env`` command and no LD_LIBRARY_PATH. The runtime DLLs are
        # copied next to the binary by the build, and the SDK ``bin`` is on PATH.
        command = f'"{small_sliding_contact_binary}" 3 100000'
    else:
        ld = ld_path["LD_LIBRARY_PATH"]
        command = f"env LD_LIBRARY_PATH={ld} {small_sliding_contact_binary} 3 100000"
    result = target_executor.run(command, timeout=300.0)
    assert result.ok, (
        f"small_sliding_contact_trsv failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    assert "PASSED" in result.stdout, f"Expected 'PASSED' in stdout:\n{result.stdout[:2000]}"
