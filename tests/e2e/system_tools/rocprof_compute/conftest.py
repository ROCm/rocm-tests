# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""conftest.py -- Fixtures for tests/e2e/system_tools/rocprof_compute/.

Builds the two HIP workload binaries once per session and resolves
rocprof-compute on each test's target node so test functions can focus on
profiling logic.
"""

from __future__ import annotations

import logging
import shlex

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


def _install_rocprof_compute_deps(target_executor: object, rock_dir: str) -> None:  # type: ignore[type-arg]
    """Install rocprofiler-compute analyze dependencies on the target node."""
    if not rock_dir:
        logger.warning("rocprof_compute_binary: rock_dir not set, skipping dependency install")
        return

    req_file = f"{rock_dir.rstrip('/')}/libexec/rocprofiler-compute/requirements.txt"
    logger.info("rocprof_compute_binary: installing dependencies from %s", req_file)

    result = target_executor.run(  # type: ignore[union-attr]
        f"python3 -m pip install -q -r {shlex.quote(req_file)}",
        timeout=600,
    )
    if result.ok:
        logger.info("rocprof_compute_binary: dependencies installed successfully")
    else:
        pytest.fail(
            "rocprof_compute_binary: dependency install failed\n"
            f"stdout:\n{result.stdout or ''}\n"
            f"stderr:\n{result.stderr or ''}"
        )


@pytest.fixture(scope="session")
def rocprof_compute_binary(target_executor: object, rock_dir: str) -> str:  # type: ignore[type-arg]
    """Resolve the rocprof-compute binary on the target node.

    Prefers `{rock_dir}/bin/rocprof-compute` so the binary matches the ROCm
    installation being tested. Falls back to rocprof-compute on PATH.
    Fails the test when the mandatory tool is absent. Installs analyze dependencies.
    """
    if rock_dir:
        candidate = shlex.quote(f"{rock_dir.rstrip('/')}/bin/rocprof-compute")
        result = target_executor.run(f"test -x {candidate}", timeout=_PROBE_TIMEOUT)  # type: ignore[union-attr]
        if result.ok:
            logger.info("rocprof_compute_binary: resolved at %s", candidate)
            _install_rocprof_compute_deps(target_executor, rock_dir)
            return candidate

    result = target_executor.run("command -v rocprof-compute", timeout=_PROBE_TIMEOUT)  # type: ignore[union-attr]
    resolved = (result.stdout or "").strip().splitlines()
    if result.ok and resolved:
        binary = shlex.quote(resolved[-1].strip())
        logger.info("rocprof_compute_binary: resolved at %s", binary)
        _install_rocprof_compute_deps(target_executor, rock_dir)
        return binary

    pytest.fail(f"rocprof-compute not found under {rock_dir}/bin or on PATH")
