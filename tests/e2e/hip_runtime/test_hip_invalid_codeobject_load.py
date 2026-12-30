# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""
test_hip_invalid_codeobject_load.py -- HIP code object loading error path regression.

Validates the HIP runtime handles invalid code objects gracefully without crashes
or memory corruption. Three sub-tests, run in one process in this order:

* LoadNonexistentFile_ReturnsFileNotFound — hipModuleLoad on a nonexistent file
  returns hipErrorFileNotFound, not a segfault.
* RepeatedFailedLoads_ReturnConsistentError_NoCrashOnCleanup — 1000 consecutive
  failed hipModuleLoad calls return the same error, and hipDeviceReset afterwards
  completes without memory corruption or crash.
* ArchSpecificKernelFile_LoadsSuccessfully — A real .hsaco from hipBLASLt
  (``library/`` or ``library/<arch>/``) loads on the current GPU architecture;
  skipped when the hipBLASLt library folder is absent.

A case passes when the binary prints ``[PASS] <case>`` and is skipped when it
prints ``[SKIP]``. A non-zero exit with no failed case (a crash or a cleanup
failure after the last case) fails every case; otherwise the failed case
explains the exit and only it fails.

Binary compiled via CMake from:
    tests/e2e/hip_runtime/src/hip_invalid_codeobject_load_test.cpp

This test exercises HIP driver error paths (no GPU compute), so e2e.stack from
the profile is technically loose — the test is a driver-level regression test.
runtime.fast is declared explicitly.
"""

import pytest

_CASES = [
    "LoadNonexistentFile_ReturnsFileNotFound",
    "RepeatedFailedLoads_ReturnConsistentError_NoCrashOnCleanup",
    "ArchSpecificKernelFile_LoadsSuccessfully",
]


def _case_failed(run: dict, case: str) -> bool:
    lines = run["cases"].get(case)
    return lines is None or not any(line == f"[PASS] {case}" or line.startswith("[SKIP]") for line in lines)


@pytest.mark.os.both
@pytest.mark.runtime.fast
@pytest.mark.parametrize("case", _CASES)
def test_hip_invalid_codeobject_load(hip_invalid_codeobject_load_run: dict, case: str):
    """Validate HIP graceful error handling for invalid code object operations."""
    run = hip_invalid_codeobject_load_run
    failures = "\n".join(run["failures"]) or "no FAIL: detail in stderr"
    if run["exit_code"] != 0 and not any(_case_failed(run, name) for name in _CASES):
        pytest.fail(
            f"binary exited {run['exit_code']} although no case failed (crash or cleanup failure)\n"
            f"stderr failures:\n{failures}",
            pytrace=False,
        )
    lines = run["cases"].get(case)
    if lines is None:
        pytest.fail(f"{case} did not run", pytrace=False)
    if f"[PASS] {case}" in lines:
        return
    skip = next((line for line in lines if line.startswith("[SKIP]")), None)
    if skip:
        pytest.skip(skip)
    pytest.fail(f"{case} did not pass:\n" + "\n".join(lines) + f"\nstderr failures:\n{failures}", pytrace=False)
