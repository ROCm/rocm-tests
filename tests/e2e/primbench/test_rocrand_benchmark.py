# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""rocRAND benchmarks: ``benchmark_host_api`` (generate) and ``benchmark_device_api`` (kernel).

The host benchmark times the host API generators and the device benchmark times
the device API kernels. Each test runs one executable with its default
settings and requires exit 0 and result rows.
"""

from __future__ import annotations

import pytest

from framework.common.helpers import executor_log_file
from tests.e2e.primbench import _primbench as pb


def _run(label, name, target_executor, binary_cmd, bench_bin_dir, request, framework_config):
    console_log = executor_log_file(framework_config.framework.artifact_dir, request.node.name, request.node.nodeid)
    pb.run_benchmarks(
        [name],
        label=label,
        bin_dir=bench_bin_dir,
        target_executor=target_executor,
        binary_cmd=binary_cmd,
        out_dir=console_log.parent / f"{console_log.stem}_csv",
        console_log=console_log,
    )


@pytest.mark.os.both
@pytest.mark.runtime.medium
def test_rocrand_host_api_benchmark(target_executor, binary_cmd, bench_bin_dir, request, framework_config):
    """Run benchmark_host_api, which times the rocRAND host API generators."""
    _run(
        "rocRAND host API", "benchmark_host_api", target_executor, binary_cmd, bench_bin_dir, request, framework_config
    )


@pytest.mark.os.both
@pytest.mark.runtime.medium
def test_rocrand_device_api_benchmark(target_executor, binary_cmd, bench_bin_dir, request, framework_config):
    """Run benchmark_device_api, which times the rocRAND device API kernels."""
    _run(
        "rocRAND device API",
        "benchmark_device_api",
        target_executor,
        binary_cmd,
        bench_bin_dir,
        request,
        framework_config,
    )
