# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""hipInfo.exe validation tests for Windows ROCm installations.

Validates:
    1. hipInfo.exe executes successfully on Windows with TheRock ROCm installation.
    2. All required GPU information fields are present in hipInfo output:
       - memInfo.total (total GPU memory)
       - memInfo.free (free GPU memory)
       - gcnArchName (GPU architecture name)
       - Name (GPU device name)
       - computeMode (GPU compute mode)
    3. hipInfo.exe produces non-empty output.

Markers:
    hw.gpu, ci.quick, layer.runtime, os.windows, runtime.fast

Platform:
    Windows-only test. Automatically skipped on Linux via os.windows marker
    and os_plugin which checks the platform at collection time.
"""

from __future__ import annotations

import logging
import pathlib

import pytest

logger = logging.getLogger(__name__)

_REQUIRED_KEYS = [
    "memInfo.total:",
    "memInfo.free:",
    "gcnArchName:",
    "Name:",
    "computeMode:",
]


@pytest.mark.hw.gpu
@pytest.mark.ci.quick
@pytest.mark.layer.runtime
@pytest.mark.os.windows
@pytest.mark.runtime.fast
def test_hipinfo(target_executor, rock_dir: str) -> None:
    """Validate hipInfo.exe execution and output on Windows.

    Verifies that hipInfo.exe:
    1. Executes successfully from the TheRock/ROCm installation
    2. Produces non-empty output (at least 100 characters)
    3. Contains all required GPU information fields

    Args:
        target_executor: Executor for running commands on the GPU node.
        rock_dir: Path to TheRock/ROCm installation (e.g., C:\\Program Files\\AMD\\ROCm).
    """
    if not rock_dir:
        pytest.fail(
            "rock_dir (--rock-dir) is required for this test. "
            "Set it to the TheRock/ROCm installation path (e.g., C:\\Program Files\\AMD\\ROCm)."
        )

    hipinfo_path = pathlib.Path(rock_dir) / "bin" / "hipInfo.exe"
    logger.info("Running hipInfo.exe from %s", hipinfo_path)

    # Quoted because target_executor.run() hands this string to a shell — an
    # unquoted path containing spaces (e.g. "C:\Program Files\...") can
    # silently resolve to the wrong executable if hipinfo_path doesn't exist,
    # instead of failing with a clear "not found" error.
    result = target_executor.run(f'"{hipinfo_path}"', timeout=30.0)

    assert result.ok, (
        f"hipInfo.exe failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\n"
        f"stderr: {result.stderr[:500]}"
    )

    assert result.stdout, "hipInfo.exe produced no output"
    assert len(result.stdout) > 100, (
        f"hipInfo.exe produced insufficient output (length={len(result.stdout)}). " f"Output:\n{result.stdout}"
    )

    missing_keys = [key for key in _REQUIRED_KEYS if key not in result.stdout]

    if missing_keys:
        pytest.fail(
            f"hipInfo.exe output missing required fields: {missing_keys}\n"
            f"Output excerpt (first 1500 chars):\n{result.stdout[:1500]}"
        )

    logger.info("hipInfo output validation passed (size=%d bytes)", len(result.stdout))
