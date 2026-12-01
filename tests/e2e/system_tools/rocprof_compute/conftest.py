# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""conftest.py -- Fixtures for tests/e2e/system_tools/rocprof_compute/.

Builds the two HIP workload binaries and resolves the rocprof-compute binary
path once per session so individual test functions can focus on profiling logic.
"""

from __future__ import annotations

import logging
import pytest

logger = logging.getLogger("rocm.test")

_PROBE_TIMEOUT = 60.0


@pytest.fixture(scope="session")
def mem_stream_binary(compile_binary: object) -> str:
    """Compile the memory-bound streaming workload; return path to binary."""
    return compile_binary(  # type: ignore[call-arg]
        src="tests/e2e/system_tools/rocprof_compute/workloads/mem_stream.hip",
        output_name="mem_stream",
        subdir="rocprof_compute",
    )


@pytest.fixture(scope="session")
def fma_chain_binary(compile_binary: object) -> str:
    """Compile the compute-bound FMA-chain workload; return path to binary."""
    return compile_binary(  # type: ignore[call-arg]
        src="tests/e2e/system_tools/rocprof_compute/workloads/fma_chain.hip",
        output_name="fma_chain",
        subdir="rocprof_compute",
    )


@pytest.fixture(scope="session")
def rocprof_compute_binary(target_executor: object) -> str:  # type: ignore[type-arg]
    """Resolve the rocprof-compute binary on the target node.

    Skips the entire session when the tool is absent — a missing rocprof-compute
    is an infrastructure gap, not a test failure.
    """
    result = target_executor.run("command -v rocprof-compute", timeout=_PROBE_TIMEOUT)  # type: ignore[union-attr]
    resolved = (result.stdout or "").strip().splitlines()
    if result.ok and resolved:
        binary = resolved[-1].strip()
        logger.info("rocprof_compute_binary: resolved at %s", binary)
        return binary
    pytest.skip("rocprof-compute not found on PATH — install rocprofiler-compute to run this suite")
