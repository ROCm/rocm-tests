# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""ROCm APIs must report bad input and a missing GPU with a status, not crash or end the process.

1. ``test_invalid_argument_contract[<case>]``: ``src/invalid_argument_check.cpp`` calls one API with an invalid
   argument, in its own process. ``poisson_negative`` (``rocrand_generate_poisson`` with lambda -1) is rejected today
   and is the control. The other cases:

   - ``vmem_map_offset``: ``hsa_amd_vmem_map`` with a non-zero offset.
   - ``vmem_partial_access``: ``hsa_amd_vmem_set_access`` on part of a mapping.
   - ``poisson_nan`` and ``poisson_inf``: ``rocrand_generate_poisson`` with a non-finite lambda.
   - ``pooling_stride``: MIOpen max pooling with stride 0.
   - ``fft_length_overflow``: ``rocfft_plan_create`` with lengths whose product overflows ``size_t``.
   - ``matmul_leading_dim``: hipBLASLt with a leading dimension below the row count.
   - ``comm_init_zero``: ``ncclCommInitAll`` with zero devices.

   Pass requires exit 0 and ``REJECTED``: the call returned an error, or handled the argument correctly. Silent
   acceptance, a crash or a hang fails.
2. ``test_library_create_without_gpu[hipblaslt|rocrand|hiprand]``: ``src/no_gpu_library_check.cpp`` creates and
   destroys a library object with every GPU hidden from the runtime. The calls must return a status (any status);
   the library must not end the process.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/rocm_libs/:
    hw.gpu, layer.math_lib, ci.nightly, e2e.stack, os.linux
These tests override the cadence to ci.weekly.
"""

from __future__ import annotations

import shlex

import pytest

_TIMEOUT = 90.0
_CASES = (
    "poisson_negative",
    "vmem_map_offset",
    "vmem_partial_access",
    "poisson_nan",
    "poisson_inf",
    "pooling_stride",
    "fft_length_overflow",
    "matmul_leading_dim",
    "comm_init_zero",
)


def _run(target_executor, ld_path: dict, cmd: str, prefix: str = ""):
    """Run ``cmd`` with core files disabled and a 60 s limit; return the result and its combined output."""
    env = f"env {prefix}LD_LIBRARY_PATH={shlex.quote(ld_path['LD_LIBRARY_PATH'])}"
    result = target_executor.run(f"bash -c {shlex.quote(f'ulimit -c 0; {env} timeout 60 {cmd}')}", timeout=_TIMEOUT)
    return result, ((result.stdout or "") + "\n" + (result.stderr or ""))[-1500:]


@pytest.mark.ci.weekly
@pytest.mark.runtime.fast
@pytest.mark.parametrize("case", _CASES)
def test_invalid_argument_contract(target_executor, ld_path: dict, case: str, invalid_argument_check_binary: str):
    """Call one API with an invalid argument and require a clean error."""
    result, text = _run(target_executor, ld_path, f"{shlex.quote(invalid_argument_check_binary)} {case}")
    assert result.exit_code != 124, f"{case}: the call did not return within 60 s:\n{text}"
    assert result.exit_code in (
        0,
        1,
    ), f"{case}: the process crashed or could not set up (exit={result.exit_code}):\n{text}"
    assert result.ok, f"{case}: the invalid argument was accepted instead of rejected:\n{text}"
    assert "REJECTED" in (result.stdout or ""), f"{case}: the program printed no verdict:\n{text}"


@pytest.mark.ci.weekly
@pytest.mark.runtime.fast
@pytest.mark.parametrize("library", ["hipblaslt", "rocrand", "hiprand"])
def test_library_create_without_gpu(target_executor, ld_path: dict, library: str, no_gpu_library_check_binary: str):
    """Create and destroy a library object with no visible GPU; the calls must return."""
    # No visible GPU is the case under test: an out-of-range index hides every GPU, overriding the reservation.
    hidden = "-u HIP_VISIBLE_DEVICES -u GPU_DEVICE_ORDINAL ROCR_VISIBLE_DEVICES=999 "
    result, text = _run(target_executor, ld_path, f"{shlex.quote(no_gpu_library_check_binary)} {library}", hidden)
    assert "visible_devices=0" in text, f"{library}: the GPUs were not hidden, so the case did not run:\n{text}"
    assert result.exit_code < 128, f"{library}: the process was killed by signal {result.exit_code - 128}:\n{text}"
    assert (
        "RETURNED" in text
    ), f"{library}: the library ended the process (exit {result.exit_code}) instead of returning a status:\n{text}"
