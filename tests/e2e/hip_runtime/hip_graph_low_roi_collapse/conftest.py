# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""
conftest.py -- fixtures for the HIP graph low-ROI collapse tests.

- ``hgl_build_dir``  — builds the six HIP workloads once per session (requires ``--gpu-arch``).
- ``hgl_run``        — runs one subcommand of the Python driver on the GPU node.
- ``pyfr_case``      — PyFR venv plus the couette flow test case, for the PyFR test only.

Build output layout::

    output/test-binaries/hip_runtime/hip_graph_low_roi_collapse/build/<workload>
"""

from __future__ import annotations

from collections.abc import Callable
import os
import pathlib
import shlex
from typing import Any

import pytest

from tests.e2e.hip_runtime.hip_graph_low_roi_collapse._constants import (
    NO_MPICC,
    NO_PYTHON,
    PYFR_CASE_SUBDIR,
    PYFR_CASES_REF,
    PYFR_CASES_URL,
    PYFR_VERSION,
    SRC_DIR,
    SUBDIR,
    VENV_SCRIPT,
    WORKLOADS,
)
from tests.e2e.hip_runtime.hip_graph_low_roi_collapse._helpers import absolute_path, stage_tools


@pytest.fixture(scope="session")
def hgl_build_dir(gpu_arch: str | None, cmake_build_dir, require_gpu_arch_for, built_binary) -> str:
    """Build the six collapse workloads and return the build directory."""
    require_gpu_arch_for("hip_runtime/hip_graph_low_roi_collapse")
    build_dir = cmake_build_dir(
        src=SRC_DIR,
        subdir=SUBDIR,
        gpu_arch=gpu_arch,
        compiler_mode="optional_cxx_hip",
        label=SUBDIR,
        sync_dirs=[SRC_DIR],
        artifact=WORKLOADS[0],
    )
    for name in WORKLOADS:
        built_binary(os.path.join(build_dir, name), name)
    return build_dir


@pytest.fixture
def hgl_run(target_executor, rock_dir: str, ld_path: dict, hgl_build_dir: str) -> Callable[..., Any]:
    """Return ``run(subcommand, *args, timeout=...)`` that runs one driver test on the GPU node."""
    tools = stage_tools(target_executor)

    def _run(subcommand: str, *args: str, timeout: float):
        env = f"ROCM_PATH={shlex.quote(rock_dir)} LD_LIBRARY_PATH={shlex.quote(ld_path['LD_LIBRARY_PATH'])}"
        env += f" HGL_BUILD_DIR={shlex.quote(hgl_build_dir)}"
        argv = " ".join(shlex.quote(a) for a in (subcommand, *args))
        return target_executor.run(f"env {env} python3 {shlex.quote(tools + '/driver.py')} {argv}", timeout=timeout)

    return _run


@pytest.fixture
def pyfr_case(target_executor, external_build, compiler_build_dir: str) -> dict[str, str]:
    """Return ``{"venv": ..., "case_dir": ...}`` for the PyFR couette flow test.

    Fails when the node has no Python >= 3.12 or no MPI compiler: both are prerequisites
    of the test, so their absence is a node setup problem. An existing venv with the
    pinned PyFR version is reused.
    """
    cases = external_build.clone_repo(
        PYFR_CASES_URL,
        pathlib.Path(compiler_build_dir) / SUBDIR / "pyfr-test-cases",
        ref=PYFR_CASES_REF,
    )
    external_build.assert_license_present(cases)
    venv = absolute_path(pathlib.Path(cases).parent / f"pyfr-{PYFR_VERSION}-venv")
    script = VENV_SCRIPT.format(venv=shlex.quote(venv), version=PYFR_VERSION, no_python=NO_PYTHON, no_mpicc=NO_MPICC)
    result = target_executor.run(f"bash -c {shlex.quote(script)}", timeout=1800.0)
    if result.exit_code == NO_PYTHON:
        pytest.fail("PyFR needs Python >= 3.12 on the GPU node; none found")
    if result.exit_code == NO_MPICC:
        pytest.fail("PyFR needs an MPI compiler (mpicc) to build mpi4py; none found on the GPU node")
    assert result.ok, f"PyFR install failed (exit={result.exit_code}):\n{result.stderr[-2000:]}"
    return {"venv": venv, "case_dir": absolute_path(pathlib.Path(cases) / PYFR_CASE_SUBDIR)}
