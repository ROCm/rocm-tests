# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""rocThrust benchmarks: the prebuilt ``benchmark_thrust_*`` executables.

The default run covers a small set (reduce, sort, copy and fill). Set
``PRIMBENCH_FULL_SWEEP=1`` to run every installed ``benchmark_thrust_*``
executable.
"""

from __future__ import annotations

import pytest

from framework.common.helpers import executor_log_file
from tests.e2e.primbench import _primbench as pb

_DEFAULT = (
    "benchmark_thrust_reduce_basic",
    "benchmark_thrust_sort_keys",
    "benchmark_thrust_copy_basic",
    "benchmark_thrust_fill_basic",
)


@pytest.mark.os.both
@pytest.mark.runtime.medium
def test_rocthrust_benchmark(target_executor, binary_cmd, bench_bin_dir, request, framework_config):
    """Run the rocThrust benchmark executables and require each to exit 0 with result rows."""
    names = pb.discover(bench_bin_dir, "benchmark_thrust_") if pb.full_sweep() else list(_DEFAULT)
    console_log = executor_log_file(framework_config.framework.artifact_dir, request.node.name, request.node.nodeid)
    pb.run_benchmarks(
        names,
        label="rocThrust",
        bin_dir=bench_bin_dir,
        target_executor=target_executor,
        binary_cmd=binary_cmd,
        out_dir=console_log.parent / f"{console_log.stem}_csv",
        console_log=console_log,
    )
