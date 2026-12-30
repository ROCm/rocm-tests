# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""
test_pageable_h2d_integrity.py -- host-to-device copies must deliver the source data.

Two processes per GPU, four threads each, copy 2-8 MiB host buffers with
``hipMemcpyAsync`` while source pages are released and refilled. A kernel checks every
32-bit word on the GPU. Each process opens every GPU on the node.

Each test runs in three modes:

- ``default``: the HIP runtime pins the source pages for each copy above 1 MiB.
- ``staged``: ``GPU_PINNED_MIN_XFER_SIZE=4096`` (MiB) makes it copy through its own
  staging buffers instead.
- ``pinned``: the source is ``hipHostMalloc`` memory, whose pages never move. This is the
  control: if it fails too, the cause is not page movement.

``test_pageable_h2d_memory_pressure`` also fills host memory until about 24 GB is available,
which can disturb anything else on the node. It runs only with
``ROCM_TEST_WORKLOAD_SCALE=full`` and needs a node that nobody else is using. It skips as
inconclusive when the kernel migrated too few pages to exercise the copy path.

Binary compiled from:
    tests/e2e/hip_runtime/src/pageable_h2d_integrity.cpp

Output binary:
    output/test-binaries/hip_runtime/pageable_h2d_integrity/pageable_h2d_integrity

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/hip_runtime/:
    layer.runtime, ci.nightly, e2e.stack, os.linux

Explicit markers:
    hw.multi_gpu + gpu_count("all"), runtime.*, ci.weekly on the memory-pressure test
"""

from __future__ import annotations

import pytest

_EXIT_INCONCLUSIVE = 3
_SMOKE_SECS = 60
_PRESSURE_SECS = 420
_PRESSURE_FREE_GB = 24
# Longer than the binary's own limits for start-up and draining (180 s each) and, under
# pressure, for filling host memory (600 s), so that it reports the error itself.
_SMOKE_OVERHEAD_SECS = 420.0
_PRESSURE_OVERHEAD_SECS = 1200.0

_MODES = [
    pytest.param("pageable", {}, id="default"),
    pytest.param("pageable", {"GPU_PINNED_MIN_XFER_SIZE": "4096"}, id="staged"),
    pytest.param("pinned", {}, id="pinned"),
]


def _check(result) -> None:
    """Fail on a corrupted copy or an error; skip when the run proves nothing."""
    detail = f"exit={result.exit_code}\nstdout: {result.stdout[-3000:]}\nstderr: {result.stderr[-1000:]}"
    if result.exit_code == _EXIT_INCONCLUSIVE:
        pytest.skip(f"inconclusive, too few host pages migrated:\n{detail}")
    assert "RESULT FAIL" not in result.stdout, f"the GPU received wrong data:\n{detail}"
    assert result.ok, f"pageable_h2d_integrity did not complete:\n{detail}"
    assert "RESULT PASS" in result.stdout, f"no RESULT PASS in output:\n{detail}"


@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count("all")
@pytest.mark.runtime.fast
@pytest.mark.parametrize(("source", "env"), _MODES)
def test_pageable_h2d_concurrent(
    target_executor, binary_cmd, pageable_h2d_integrity_binary: str, source: str, env: dict
):
    """Concurrent copies stay correct while threads release and refill their source pages."""
    command = binary_cmd(pageable_h2d_integrity_binary, args=f"--source {source} --seconds {_SMOKE_SECS}", env=env)
    _check(target_executor.run(command, timeout=_SMOKE_SECS + _SMOKE_OVERHEAD_SECS))


@pytest.mark.ci.weekly
@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count("all")
@pytest.mark.runtime.medium
@pytest.mark.parametrize(("source", "env"), _MODES)
def test_pageable_h2d_memory_pressure(
    target_executor, binary_cmd, pageable_h2d_integrity_binary: str, workload_scale: str, source: str, env: dict
):
    """Concurrent copies stay correct while the kernel compacts and migrates host pages."""
    if workload_scale != "full":
        pytest.skip("fills host memory; set ROCM_TEST_WORKLOAD_SCALE=full on a node nobody else is using")
    args = f"--source {source} --seconds {_PRESSURE_SECS} --free-gb {_PRESSURE_FREE_GB}"
    command = binary_cmd(pageable_h2d_integrity_binary, args=args, env=env)
    _check(target_executor.run(command, timeout=_PRESSURE_SECS + _PRESSURE_OVERHEAD_SECS))
