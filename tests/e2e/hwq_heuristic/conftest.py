# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
conftest.py -- CMake build fixtures for tests/e2e/hwq_heuristic/.

Each binary has its own cmake_build_dir call with ``target=`` so that running
a single test file compiles only the binary that test needs.  All three targets
share the same ``CMakeLists.txt`` (same ``src``), but the ``--target`` flag
restricts cmake to building only the requested executable.

Build output layout::

    output/test-binaries/hwq_heuristic/hwq_heuristic_test/build/hwq_heuristic_test
    output/test-binaries/hwq_heuristic/hwq_null_stream_protection_regr/build/hwq_null_stream_protection_regr
    output/test-binaries/hwq_heuristic/hwq_compute_copy_overlap_test/build/hwq_compute_copy_overlap_test
    output/test-binaries/hwq_heuristic/hwq_robustness/build/hwq_robustness
    output/test-binaries/hwq_heuristic/hwq_single_stream_no_regr/build/hwq_single_stream_no_regr
    output/test-binaries/hwq_heuristic/hwq_per_device_independence_test/build/hwq_per_device_independence_test
    output/test-binaries/hwq_heuristic/hwq_multistream_throughput_bench/build/hwq_multistream_throughput_bench

GPU architecture is forwarded from ``--gpu-arch`` when provided; the
CMakeLists.txt raises FATAL_ERROR when GPU_ARCH is absent.
"""

from __future__ import annotations

import logging
import os
import shlex

import pytest

logger = logging.getLogger(__name__)
_EXE = ".exe" if os.name == "nt" else ""

_SRC_DIR = "tests/e2e/hwq_heuristic/src"
_ROCPROF_SCRIPTS_DIR = f"{_SRC_DIR}/rocprof_queue_trace"
_ROCPROF_ARCH = "gfx950"
_PROBE_TIMEOUT = 60.0

_COMMON_BUILD_KWARGS = dict(
    src=_SRC_DIR,
    compiler_mode="optional_auto",
    sync_dirs=[_SRC_DIR],
)


@pytest.fixture(scope="session")
def hwq_heuristic_binary(gpu_arch: str | None, cmake_build_dir, require_gpu_arch_for, built_binary) -> str:
    """Compile and return the ``hwq_heuristic_test`` binary path."""
    require_gpu_arch_for("hwq_heuristic")
    build_dir = cmake_build_dir(
        **_COMMON_BUILD_KWARGS,
        subdir="hwq_heuristic/hwq_heuristic_test",
        gpu_arch=gpu_arch,
        label="hwq_heuristic/hwq_heuristic_test",
        artifact="hwq_heuristic_test" + _EXE,
        target="hwq_heuristic_test",
    )
    return built_binary(os.path.join(build_dir, "hwq_heuristic_test" + _EXE), "hwq_heuristic_test")


@pytest.fixture(scope="session")
def hwq_null_stream_protection_binary(gpu_arch: str | None, cmake_build_dir, require_gpu_arch_for, built_binary) -> str:
    """Compile and return the ``hwq_null_stream_protection_regr`` binary path."""
    require_gpu_arch_for("hwq_heuristic")
    build_dir = cmake_build_dir(
        **_COMMON_BUILD_KWARGS,
        subdir="hwq_heuristic/hwq_null_stream_protection_regr",
        gpu_arch=gpu_arch,
        label="hwq_heuristic/hwq_null_stream_protection_regr",
        artifact="hwq_null_stream_protection_regr" + _EXE,
        target="hwq_null_stream_protection_regr",
    )
    return built_binary(
        os.path.join(build_dir, "hwq_null_stream_protection_regr" + _EXE),
        "hwq_null_stream_protection_regr",
    )


@pytest.fixture(scope="session")
def hwq_compute_copy_overlap_binary(gpu_arch: str | None, cmake_build_dir, require_gpu_arch_for, built_binary) -> str:
    """Compile and return the ``hwq_compute_copy_overlap_test`` binary path."""
    require_gpu_arch_for("hwq_heuristic")
    build_dir = cmake_build_dir(
        **_COMMON_BUILD_KWARGS,
        subdir="hwq_heuristic/hwq_compute_copy_overlap_test",
        gpu_arch=gpu_arch,
        label="hwq_heuristic/hwq_compute_copy_overlap_test",
        artifact="hwq_compute_copy_overlap_test" + _EXE,
        target="hwq_compute_copy_overlap_test",
    )
    return built_binary(
        os.path.join(build_dir, "hwq_compute_copy_overlap_test" + _EXE), "hwq_compute_copy_overlap_test"
    )


@pytest.fixture(scope="session")
def hwq_robustness_binary(gpu_arch: str | None, cmake_build_dir, require_gpu_arch_for, built_binary) -> str:
    """Compile and return the ``hwq_robustness`` binary path."""
    require_gpu_arch_for("hwq_heuristic")
    build_dir = cmake_build_dir(
        **_COMMON_BUILD_KWARGS,
        subdir="hwq_heuristic/hwq_robustness",
        gpu_arch=gpu_arch,
        label="hwq_heuristic/hwq_robustness",
        artifact="hwq_robustness" + _EXE,
        target="hwq_robustness",
    )
    return built_binary(os.path.join(build_dir, "hwq_robustness" + _EXE), "hwq_robustness")


@pytest.fixture(scope="session")
def hwq_single_stream_no_regr_binary(gpu_arch: str | None, cmake_build_dir, require_gpu_arch_for, built_binary) -> str:
    """Compile and return the ``hwq_single_stream_no_regr`` binary path."""
    require_gpu_arch_for("hwq_heuristic")
    build_dir = cmake_build_dir(
        **_COMMON_BUILD_KWARGS,
        subdir="hwq_heuristic/hwq_single_stream_no_regr",
        gpu_arch=gpu_arch,
        label="hwq_heuristic/hwq_single_stream_no_regr",
        artifact="hwq_single_stream_no_regr" + _EXE,
        target="hwq_single_stream_no_regr",
    )
    return built_binary(os.path.join(build_dir, "hwq_single_stream_no_regr" + _EXE), "hwq_single_stream_no_regr")


@pytest.fixture(scope="session")
def hwq_per_device_independence_binary(
    gpu_arch: str | None, cmake_build_dir, require_gpu_arch_for, built_binary
) -> str:
    """Compile and return the ``hwq_per_device_independence_test`` binary path."""
    require_gpu_arch_for("hwq_heuristic")
    build_dir = cmake_build_dir(
        **_COMMON_BUILD_KWARGS,
        subdir="hwq_heuristic/hwq_per_device_independence_test",
        gpu_arch=gpu_arch,
        label="hwq_heuristic/hwq_per_device_independence_test",
        artifact="hwq_per_device_independence_test" + _EXE,
        target="hwq_per_device_independence_test",
    )
    return built_binary(
        os.path.join(build_dir, "hwq_per_device_independence_test" + _EXE), "hwq_per_device_independence_test"
    )


@pytest.fixture(scope="session")
def hwq_stream_priority_binary(gpu_arch: str | None, cmake_build_dir, require_gpu_arch_for, built_binary) -> str:
    """Compile and return the ``hwq_stream_priority`` binary path."""
    require_gpu_arch_for("hwq_heuristic")
    build_dir = cmake_build_dir(
        **_COMMON_BUILD_KWARGS,
        subdir="hwq_heuristic/hwq_stream_priority",
        gpu_arch=gpu_arch,
        label="hwq_heuristic/hwq_stream_priority",
        artifact="hwq_stream_priority" + _EXE,
        target="hwq_stream_priority",
    )
    return built_binary(os.path.join(build_dir, "hwq_stream_priority" + _EXE), "hwq_stream_priority")


@pytest.fixture(scope="session")
def hwq_multistream_throughput_binary(gpu_arch: str | None, cmake_build_dir, require_gpu_arch_for, built_binary) -> str:
    """Compile and return the ``hwq_multistream_throughput_bench`` binary path.

    Built for gfx950 (MI350X) only; other arches skip before the build.
    """
    require_gpu_arch_for("hwq_heuristic")
    if (gpu_arch or "").split(":", 1)[0] != _ROCPROF_ARCH:
        pytest.skip(f"hwq rocprof queue trace targets {_ROCPROF_ARCH} (MI350X) only; got {gpu_arch}")
    build_dir = cmake_build_dir(
        **_COMMON_BUILD_KWARGS,
        subdir="hwq_heuristic/hwq_multistream_throughput_bench",
        gpu_arch=gpu_arch,
        label="hwq_heuristic/hwq_multistream_throughput_bench",
        artifact="hwq_multistream_throughput_bench",
        target="hwq_multistream_throughput_bench",
    )
    return built_binary(os.path.join(build_dir, "hwq_multistream_throughput_bench"), "hwq_multistream_throughput_bench")


@pytest.fixture
def hwq_rocprof_scripts_dir(target_executor, rock_dir: str) -> str:
    """Return the rocprof queue-trace helper directory on the execution node.

    Fails setup when ``rocprofv3`` is not in ``<rock_dir>/bin`` or on ``PATH``.
    With ``--remote-node`` the scripts are uploaded first.
    """
    rock_bin = f"{rock_dir.rstrip('/')}/bin"
    probe = f"PATH={shlex.quote(rock_bin)}:$PATH; command -v rocprofv3"
    if not target_executor.run(f"bash -lc {shlex.quote(probe)}", timeout=_PROBE_TIMEOUT).ok:
        pytest.fail(
            f"rocprofv3 not found in {rock_bin} or on PATH of the execution node; "
            "the ROCm install under test must provide it."
        )
    executor = next(iter(target_executor))
    if hasattr(executor, "upload_tree"):
        return str(executor.upload_tree(os.path.abspath(_ROCPROF_SCRIPTS_DIR)))
    return os.path.abspath(_ROCPROF_SCRIPTS_DIR)
