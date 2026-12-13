# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""conftest.py -- Prerequisite checks and sample build for the rocprofiler-systems tests.

The rocDecode ``videoDecode`` and ``videoDecodeBatch`` samples ship as source under
``<rock_dir>/share/rocdecode/samples`` and are built out of tree with CMake.
Missing ``rocprof-sys-*`` tools fail the dependent tests; a missing cmake, FFmpeg dev packages, sample source or
video content skips them.
"""

from __future__ import annotations

import os
import shlex

import pytest

from framework.executors.local_executor import run_cmd_get_stdout_stderr

_SAMPLE_REL = "share/rocdecode/samples/videoDecode"
_BATCH_SAMPLE_REL = "share/rocdecode/samples/videoDecodeBatch"
_CLIP_REL = "share/rocdecode/video/AMD_driving_virtual_20-H264.264"
_VIDEO_DIR_REL = "share/rocdecode/video"
_TOOLS = ("rocprof-sys-instrument", "rocprof-sys-run")
_SAMPLE_TOOLS = ("rocprof-sys-sample",)
_PROBE_TIMEOUT_SECS = 30.0
_FFMPEG_PROBE = "pkg-config --exists libavcodec libavformat libavutil"


def _probe(cmd: str, cmake_executor) -> bool:
    """Run a shell probe on the build node (remote when configured, else local)."""
    if cmake_executor is not None:
        return cmake_executor.run(cmd, timeout=_PROBE_TIMEOUT_SECS).ok
    exit_code, _, _ = run_cmd_get_stdout_stderr("bash", "-c", cmd, quiet=True, timeout=_PROBE_TIMEOUT_SECS)
    return exit_code == 0


def _build_sample(
    rock_dir: str,
    gpu_arch: str | None,
    cmake_build_dir,
    built_binary,
    cmake_executor,
    *,
    name: str,
    sample_rel: str,
    tools: tuple[str, ...],
    extra_checks: tuple[tuple[str, str], ...],
) -> str:
    """Fail when a rocprofiler-systems tool is absent, skip when other prerequisites are; then build the sample.

    The ``rocprof-sys-*`` tools are ROCm-installed infrastructure, so their absence is a broken
    environment and fails. The rocDecode sample source, video content and cmake stay soft prerequisites.
    ``extra_checks`` holds ``(label, test-expression)`` pairs where ``{root}`` is the quoted ROCm root.
    """
    root = shlex.quote(rock_dir)

    missing_tools = [tool for tool in tools if not _probe(f"test -x {root}/bin/{tool}", cmake_executor)]
    if missing_tools:
        pytest.fail(f"Required ROCm tools not found under {rock_dir}/bin: {', '.join(missing_tools)}")

    # Both rocDecode samples require FFmpeg at configure time (CMake errors "FFMPEG Not Found!").
    checks = [
        ("cmake", "command -v cmake >/dev/null 2>&1"),
        ("ffmpeg dev packages (libavcodec, libavformat, libavutil)", _FFMPEG_PROBE),
    ]
    checks.append((sample_rel, f"test -f {root}/{sample_rel}/CMakeLists.txt"))
    checks += [(label, expr.format(root=root)) for label, expr in extra_checks]
    missing = [label for label, cmd in checks if not _probe(cmd, cmake_executor)]
    if missing:
        pytest.skip(f"Prerequisites not available on this node: {', '.join(missing)}")

    build_dir = cmake_build_dir(
        src=os.path.join(rock_dir, sample_rel),
        subdir=f"rocprof_systems/{name}",
        gpu_arch=gpu_arch,
        compiler_mode="none",
        label=name,
        artifact=name,
    )
    return built_binary(os.path.join(build_dir, name), name)


@pytest.fixture(scope="session")
def videodecode_binary(rock_dir: str, gpu_arch: str | None, cmake_build_dir, built_binary, cmake_executor) -> str:
    """Fail on missing rocprof-sys tools, skip on other missing prerequisites; build the sample."""
    return _build_sample(
        rock_dir,
        gpu_arch,
        cmake_build_dir,
        built_binary,
        cmake_executor,
        name="videodecode",
        sample_rel=_SAMPLE_REL,
        tools=_TOOLS,
        extra_checks=((_CLIP_REL, f"test -f {{root}}/{_CLIP_REL}"),),
    )


@pytest.fixture(scope="session")
def videodecodebatch_binary(rock_dir: str, gpu_arch: str | None, cmake_build_dir, built_binary, cmake_executor) -> str:
    """Fail on missing rocprof-sys tools, skip on other missing prerequisites; build the batch sample."""
    return _build_sample(
        rock_dir,
        gpu_arch,
        cmake_build_dir,
        built_binary,
        cmake_executor,
        name="videodecodebatch",
        sample_rel=_BATCH_SAMPLE_REL,
        tools=_SAMPLE_TOOLS,
        extra_checks=((_VIDEO_DIR_REL, f"test -d {{root}}/{_VIDEO_DIR_REL}"),),
    )
