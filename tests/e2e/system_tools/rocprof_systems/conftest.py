# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""conftest.py -- Prerequisite checks and sample build for the rocprofiler-systems tests.

The rocDecode ``videoDecode`` sample ships as source under ``<rock_dir>/share/rocdecode/samples``
and is built out of tree with CMake. Missing prerequisites skip the dependent tests.
"""

from __future__ import annotations

import os
import shlex

import pytest

from framework.executors.local_executor import run_cmd_get_stdout_stderr

_SAMPLE_REL = "share/rocdecode/samples/videoDecode"
_CLIP_REL = "share/rocdecode/video/AMD_driving_virtual_20-H264.264"
_TOOLS = ("rocprof-sys-instrument", "rocprof-sys-run")


def _probe(cmd: str, cmake_executor) -> bool:
    """Run a shell probe on the build node (remote when configured, else local)."""
    if cmake_executor is not None:
        return cmake_executor.run(cmd).ok
    exit_code, _, _ = run_cmd_get_stdout_stderr("bash", "-c", cmd, quiet=True, timeout=60.0)
    return exit_code == 0


@pytest.fixture(scope="session")
def videodecode_binary(rock_dir: str, gpu_arch: str | None, cmake_build_dir, built_binary, cmake_executor) -> str:
    """Skip when a prerequisite is absent; otherwise build the sample and return the binary path."""
    root = shlex.quote(rock_dir)
    checks = [("cmake", "command -v cmake >/dev/null 2>&1")]
    checks += [(tool, f"test -x {root}/bin/{tool}") for tool in _TOOLS]
    checks += [
        (_SAMPLE_REL, f"test -f {root}/{_SAMPLE_REL}/CMakeLists.txt"),
        (_CLIP_REL, f"test -f {root}/{_CLIP_REL}"),
    ]
    missing = [name for name, cmd in checks if not _probe(cmd, cmake_executor)]
    if missing:
        pytest.skip(f"Prerequisites not available on this node: {', '.join(missing)}")

    build_dir = cmake_build_dir(
        src=os.path.join(rock_dir, _SAMPLE_REL),
        subdir="rocprof_systems/videodecode",
        gpu_arch=gpu_arch,
        compiler_mode="none",
        label="videodecode",
        artifact="videodecode",
    )
    return built_binary(os.path.join(build_dir, "videodecode"), "videodecode")
