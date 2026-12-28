# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_rocwmma_hiprtc.py — rocWMMA hipRTC GEMM sample validation.

Validates:
    1. The rocWMMA ``hipRTC_gemm`` sample compiles its GEMM kernel at runtime
       through hipRTC and runs it to completion, reporting "Finished!".
"""

from __future__ import annotations

import logging
import pathlib

import pytest

logger = logging.getLogger(__name__)

_PASS_MARKER = "Finished!"


@pytest.mark.os.both
@pytest.mark.runtime.medium
def test_rocwmma_hiprtc(
    target_executor,
    hiprtc_gemm_binary: str,
    rock_dir: str,
    binary_cmd,
):
    """Run the hipRTC GEMM sample and require its completion marker."""
    binary = pathlib.Path(hiprtc_gemm_binary)
    # Run from the binary's directory, as before.
    cmd = binary_cmd(str(binary), cwd=str(binary.parent), env={"ROCM_PATH": rock_dir})

    logger.info("Running rocWMMA hipRTC sample: %s", cmd)
    result = target_executor.run(cmd, timeout=600.0)

    # Checked before the marker, because the sample prints it and only then
    # tears down the hipRTC module and the HIP runtime. A crash in that teardown
    # leaves the marker on stdout, so asserting on the marker alone passes; and
    # reporting such a run as "did not report Finished!" would point at the
    # wrong thing.
    assert result.ok, (
        f"{binary.name} exited {result.exit_code}:\n" f"stdout: {result.stdout[-2000:]}\nstderr: {result.stderr[-500:]}"
    )

    assert _PASS_MARKER in result.stdout, (
        f"{binary.name} did not report '{_PASS_MARKER}' (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[-2000:]}\nstderr: {result.stderr[-500:]}"
    )
