# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""conftest.py -- Prerequisite checks and sample build for the rocprofiler-systems tests.

The rocDecode ``videoDecode`` and ``videoDecodeBatch`` samples ship as source under
``<rock_dir>/share/rocdecode/samples`` and are built out of tree with CMake.
Missing ``rocprof-sys-*`` tools fail the dependent tests; a missing cmake, FFmpeg or libva dev packages, sample
source or video content skips them.
"""

from __future__ import annotations

import json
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
_LIBVA_PROBE = "pkg-config --exists libva libva-drm"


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

    # Both rocDecode samples require FFmpeg at configure time (CMake errors "FFMPEG Not Found!") and libva / libva-drm
    # (the VA-API decode path that the rocDecode trace records as vaInitialize and related calls).
    checks = [
        ("cmake", "command -v cmake >/dev/null 2>&1"),
        ("ffmpeg dev packages (libavcodec, libavformat, libavutil)", _FFMPEG_PROBE),
        ("libva dev packages (libva, libva-drm)", _LIBVA_PROBE),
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


_VCN_KEYS = ("vcn_activity", "vcn_busy")


def _vcn_activity_reported(node, keys: tuple[str, ...] = _VCN_KEYS) -> bool:
    """Return True when amd-smi's JSON reports a VCN engine reading other than N/A under one of ``keys``.

    Newer amd-smi builds report the per-XCP engine busy counters as ``vcn_busy`` and leave ``vcn_activity``
    as N/A, so by default either key counts.
    """
    if isinstance(node, dict):
        for key, value in node.items():
            if key in keys and _has_value(value):
                return True
            if _vcn_activity_reported(value, keys):
                return True
    elif isinstance(node, list):
        return any(_vcn_activity_reported(item, keys) for item in node)
    return False


def _has_value(node) -> bool:
    """Return True when a JSON node contains at least one leaf that is not N/A or empty."""
    if isinstance(node, dict):
        return any(_has_value(v) for k, v in node.items() if k != "unit")
    if isinstance(node, list):
        return any(_has_value(item) for item in node)
    return node is not None and str(node).strip().upper() not in ("", "N/A", "NONE")


def _amd_smi_usage(target_executor, rock_dir: str):
    """Return amd-smi's parsed ``metric --usage --json`` output, or None when it cannot be queried."""
    amd_smi = shlex.quote(f"{rock_dir}/bin/amd-smi")
    result = target_executor.run(
        f"{amd_smi} metric --usage --json 2>/dev/null || amd-smi metric --usage --json",
        timeout=_PROBE_TIMEOUT_SECS,
    )
    if not result.ok:
        return None
    try:
        return json.loads(result.stdout)
    except ValueError:
        return None


@pytest.fixture
def vcn_capable(target_executor, rock_dir: str) -> None:
    """Skip when the GPU on the execution node has no VCN (video engine) activity to sample.

    amd-smi only reports ``vcn_activity`` or ``vcn_busy`` on GPUs with VCN decode engines, so on other GPUs the
    rocprof-sys VCN tests cannot pass and would fail with an unrelated trace or sampling error. When
    amd-smi cannot be queried the capability is unknown and the test runs, so a broken tool still fails there.
    """
    data = _amd_smi_usage(target_executor, rock_dir)
    if data is not None and not _vcn_activity_reported(data):
        pytest.skip("GPU on the execution node reports no VCN engine activity (no VCN video engine); skipping VCN test")


@pytest.fixture
def vcn_activity_metric(target_executor, rock_dir: str) -> bool:
    """Return True when amd-smi reports the ``vcn_activity`` metric rocprof-sys samples into a trace track.

    Some GPUs (for example MI350X) have a working VCN engine but report only ``vcn_busy`` and leave
    ``vcn_activity`` as N/A. rocprof-sys has no VCN counter to record there, so the trace cannot contain a
    VCN activity track. When amd-smi cannot be queried the metric is assumed present, so a broken tool still fails.
    """
    data = _amd_smi_usage(target_executor, rock_dir)
    return data is None or _vcn_activity_reported(data, ("vcn_activity",))
