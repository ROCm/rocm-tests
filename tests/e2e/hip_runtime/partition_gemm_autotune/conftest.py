# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""conftest.py -- fixtures for the partition GEMM autotune tests.

``pga_run`` runs one driver command, ``pga_workdir`` is a node scratch directory.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
import shlex
from typing import Any

import pytest

from tests.e2e.hip_runtime.partition_gemm_autotune._helpers import has_compute_partitioning, stage_tools


@pytest.fixture
def require_partitioning(target_executor) -> None:
    """Skip when the node's GPUs report no compute partition: there is nothing to switch."""
    if not has_compute_partitioning(target_executor):
        pytest.skip("no current_compute_partition on this node; it cannot switch compute modes")


@pytest.fixture
def pga_run(request: pytest.FixtureRequest, target_executor, rock_dir: str | None, ld_path: dict) -> Callable[..., Any]:
    """Return ``run(subcommand, *args, timeout=...)`` that runs one driver command on the GPU node."""
    request.getfixturevalue("require_torch_tunableop")  # provisions PyTorch, skips without TunableOp
    torch_python = request.getfixturevalue("torch_python")
    tools = stage_tools(target_executor)
    rocm = shlex.quote(rock_dir or "/opt/rocm")
    ld = shlex.quote(ld_path["LD_LIBRARY_PATH"])

    def _run(subcommand: str, *args: str, timeout: float):
        argv = " ".join(shlex.quote(a) for a in (subcommand, *args))
        driver = shlex.quote(f"{tools}/driver.py")
        return target_executor.run(
            f"env ROCM_PATH={rocm} LD_LIBRARY_PATH={ld} {shlex.quote(torch_python)} {driver} {argv}",
            timeout=timeout,
        )

    return _run


@pytest.fixture
def pga_workdir(request: pytest.FixtureRequest, target_executor) -> Iterator[str]:
    """A scratch directory on the GPU node for logs, CSVs and result dumps."""
    request.getfixturevalue("require_partitioning")
    made = target_executor.run("mktemp -d /tmp/pga.XXXXXX", timeout=60.0)
    assert made.ok, f"could not create a scratch directory (exit={made.exit_code})"
    assert made.stdout.strip(), "mktemp printed no directory name"
    path = made.stdout.strip().splitlines()[-1]
    try:
        yield path
    finally:
        target_executor.run(f"rm -rf {shlex.quote(path)}", timeout=300.0)
