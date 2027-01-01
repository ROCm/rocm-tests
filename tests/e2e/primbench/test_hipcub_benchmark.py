# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""hipCUB benchmarks: the prebuilt ``benchmark_hipcub_*`` executables.

The default run covers a small set (one device-wide, one block-wide and one
warp-wide benchmark). Set ``PRIMBENCH_FULL_SWEEP=1`` to run every installed
``benchmark_hipcub_*`` executable.
"""

from __future__ import annotations

import pytest

from framework.common.helpers import executor_log_file
from tests.e2e.primbench import _primbench as pb

_DEFAULT = (
    "benchmark_hipcub_device_reduce",
    "benchmark_hipcub_device_scan",
    "benchmark_hipcub_block_reduce",
    "benchmark_hipcub_warp_reduce",
)


@pytest.mark.os.both
@pytest.mark.runtime.medium
def test_hipcub_benchmark(target_executor, binary_cmd, bench_bin_dir, request, framework_config):
    """Run the hipCUB benchmark executables and require each to exit 0 with result rows."""
    names = pb.discover(bench_bin_dir, "benchmark_hipcub_") if pb.full_sweep() else list(_DEFAULT)
    console_log = executor_log_file(framework_config.framework.artifact_dir, request.node.name, request.node.nodeid)
    pb.run_benchmarks(
        names,
        label="hipCUB",
        bin_dir=bench_bin_dir,
        target_executor=target_executor,
        binary_cmd=binary_cmd,
        out_dir=console_log.parent / f"{console_log.stem}_csv",
        console_log=console_log,
    )
