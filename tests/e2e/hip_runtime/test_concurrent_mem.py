# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""
test_concurrent_mem.py -- concurrent hipMalloc/hipMemset/hipFree soak, run through ctest.

Four host threads each call hipMalloc (5 MiB), hipMemset and hipFree in a loop for 60 seconds on
one GPU. After the threads finish, the program fails when free VRAM is more than 256 MiB below
its starting value, then runs a one-byte kernel whose byte must increase by 1. Any HIP error
also fails the run. The built GPU architecture must match the installed device.

Binary compiled from:
    tests/e2e/hip_runtime/src/concurrent_mem.cc

The steps are the same as a manual run:

    1. Configure: cmake -S <src> -B <build> -DGPU_ARCH=<gfx arch> -DBUILD_CONCURRENT_MEM_TEST=ON ...
    2. Build:     cmake --build <build> --target concurrent_mem
    3. Run:       ctest --test-dir <build> [-C Debug] -R rocm_concurrent_mem_test --output-on-failure

Steps 1 and 2 are done by the ``concurrent_mem_binary`` fixture; step 3 is this test. ``-C Debug``
is only needed on Windows, where Visual Studio is a multi-config generator.

Pass criteria:
    - ctest reports ``100% tests passed, 0 tests failed out of 1``.

The run takes about 60 seconds; the run time is not asserted, only bounded by the executor timeout.

Free VRAM is device-wide and noisy: the measured shortfall varied by roughly +/-170 MiB between
runs, so the 256 MiB limit only catches large leaks.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/hip_runtime/:
    hw.gpu, layer.runtime, ci.nightly, e2e.stack, os.linux

Explicit markers:
    os.both  (overrides the profile's os.linux)
    runtime.fast  (about 60 s, under the 5 minute bound)
"""

import os

import pytest

_CTEST_NAME = "rocm_concurrent_mem_test"
_SOAK_SECONDS = 60
# Soak length plus startup and the final kernel check.
_TIMEOUT_SECS = _SOAK_SECONDS + 120
_ALL_PASSED = "100% tests passed, 0 tests failed out of 1"


@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_concurrent_mem(target_executor, binary_cmd, concurrent_mem_binary: str, _concurrent_mem_build_dir: str):
    """Run the 60 s concurrent hipMalloc soak through ctest and check its pass criteria."""
    config = " -C Debug" if os.name == "nt" else ""
    result = target_executor.run(
        binary_cmd(
            "ctest",
            args=f'--test-dir "{_concurrent_mem_build_dir}"{config} -R {_CTEST_NAME} --output-on-failure',
        ),
        timeout=_TIMEOUT_SECS,
    )
    detail = f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:1000]}"
    assert result.ok, f"ctest failed (exit={result.exit_code}):\n{detail}"
    assert _ALL_PASSED in result.stdout, f"'{_ALL_PASSED}' not found:\n{detail}"
