# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""RCCL unroll-factor performance matrix.

The first-party binary discovers the unroll factors librccl exports, probes which
ones this GPU can run, benchmarks ``all_reduce_perf`` with each forced factor, and
self-checks its embedded 10%/20% tolerance rules. Each ``[RUN ]`` sub-test must end
in ``[PASS]`` or ``[SKIP]``; no extra performance threshold is added in Python.
"""

import os

import pytest

from tests.e2e.rccl._workload import all_reduce_perf_env, unroll_subtest_verdict


@pytest.mark.hw.gpu
@pytest.mark.runtime.medium
def test_rccl_unroll_perf_matrix(
    target_executor,
    ld_path: dict,
    rock_dir: str,
    require_rccl,
    rccl_unroll_all_reduce_perf: str,
    rccl_unroll_perf_matrix_binary: str,
):
    """rccl_unroll_perf_matrix_test: every started sub-test must pass or skip."""
    env = all_reduce_perf_env(
        rock_dir=rock_dir,
        ld_library_path=ld_path["LD_LIBRARY_PATH"],
        all_reduce_perf=rccl_unroll_all_reduce_perf,
        rccl_lib=os.path.join(rock_dir, "lib", "librccl.so"),
    )
    result = target_executor.run(f"{env} {rccl_unroll_perf_matrix_binary}", timeout=1800)
    output = f"{result.stdout}\n{result.stderr}"
    verdict, detail = unroll_subtest_verdict(output, result.exit_code)
    if verdict == "skip":
        pytest.skip(f"rccl_unroll_perf_matrix_test: all sub-tests skipped ({detail})")
    assert verdict == "pass", (
        f"rccl_unroll_perf_matrix_test failed ({detail}, exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:3000]}\nstderr: {result.stderr[:1000]}"
    )
