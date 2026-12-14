# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
conftest.py -- CMake build fixture for tests/e2e/rocprim/.

Builds the ``rocprim_tests`` GTest binary via CMake.

Build output layout::

    output/test-binaries/rocprim/build/rocprim_tests

The binary is invoked per test with ``--gtest_filter`` (SystemMultiStreamTests,
MultiGPUHMMTests, SystemStressTests, RocprimSampleTests).
"""

from __future__ import annotations

import logging
import os
import pathlib
import sys

import pytest

from framework.common.remote_shell import is_windows, join_path, powershell_cmd

logger = logging.getLogger(__name__)

_SRC_DIR = "tests/e2e/rocprim/src"

# The Windows run is scoped to Windows 11. Windows 11 is the first client OS at build 22000 (Windows 10 ends at
# 19045); ``Win32_OperatingSystem.ProductType`` 1 is a client OS, so Windows Server (types 2/3, which reuses
# Windows 11 build numbers from Server 2025) is excluded too.
_WINDOWS_11_MIN_BUILD = 22000
_CLIENT_PRODUCT_TYPE = 1
_WINDOWS_VERSION_PS = '$o = Get-CimInstance Win32_OperatingSystem; "$($o.BuildNumber) $($o.ProductType)"'

# One build of the ``rocprim_samples`` target produces all four ``sample_*.exe`` and fails if any of them
# fails, so a single sentinel is a sufficient post-build check (one SSH round trip instead of four).
_WINDOWS_SENTINEL = "sample_running_statistics.exe"


@pytest.fixture(scope="session")
def rocprim_target_is_windows(cmake_executor) -> bool:
    """True when the node that builds and runs the tests is Windows (remote node OS, else local OS)."""
    return os.name == "nt" if cmake_executor is None else is_windows(cmake_executor)


def _windows_build_and_product_type(cmake_executor) -> tuple[int, int]:
    """Return ``(build number, product type)`` of the Windows node that builds and runs the samples."""
    if cmake_executor is None:
        version = sys.getwindowsversion()  # type: ignore[attr-defined]  # only called on Windows
        return version.build, version.product_type
    result = cmake_executor.run(powershell_cmd(_WINDOWS_VERSION_PS), timeout=60.0)
    try:
        build, product_type = (int(field) for field in result.stdout.split())
    except ValueError:
        pytest.fail(
            "Could not determine the Windows version of the target node "
            f"(exit={result.exit_code}): stdout={result.stdout!r} stderr={result.stderr[:300]!r}"
        )
    return build, product_type


def _require_windows_11(cmake_executor) -> None:
    """Skip unless the target is a Windows 11 client OS: the Windows run of these samples targets Windows 11 only."""
    build, product_type = _windows_build_and_product_type(cmake_executor)
    if product_type != _CLIENT_PRODUCT_TYPE or build < _WINDOWS_11_MIN_BUILD:
        pytest.skip(
            f"rocPRIM Windows samples run on Windows 11 only; target is build {build}, "
            f"product type {product_type} (need a client OS with build >= {_WINDOWS_11_MIN_BUILD})."
        )


def _build_windows_samples(gpu_arch, cmake_executor, cmake_build_dir, built_binary) -> str:
    """Build the four standalone samples with hipcc via CMake; return the directory holding the ``.exe`` files."""
    _require_windows_11(cmake_executor)
    extra_cmake_args: list[str] = []
    # A remote SSH session has no Visual Studio developer environment, so CMake's default generator (NMake)
    # cannot find nmake. This project only runs custom hipcc commands (LANGUAGES NONE), so Ninja works; use it
    # when the node has it. Local runs keep CMake's Visual Studio generator.
    if cmake_executor is not None and cmake_executor.run("where ninja", timeout=30.0).ok:
        extra_cmake_args.append("-GNinja")
    build_dir = cmake_build_dir(
        src=_SRC_DIR,
        subdir="rocprim",
        gpu_arch=gpu_arch,
        extra_cmake_args=extra_cmake_args,
        compiler_mode="none",
        label="rocprim_samples",
        sync_dirs=[_SRC_DIR],
        artifact=_WINDOWS_SENTINEL,
        target="rocprim_samples",
    )
    built_binary(join_path(cmake_executor, build_dir, _WINDOWS_SENTINEL), _WINDOWS_SENTINEL)
    return build_dir


@pytest.fixture(scope="session")
def rocprim_tests_binary(
    gpu_arch: str | None,
    rock_dir: str,
    cmake_executor,
    cmake_build_dir,
    built_binary,
    require_gpu_arch_for,
    rocprim_target_is_windows: bool,
) -> str:
    """Build the rocPRIM test binary via CMake.

    Linux: builds the ``rocprim_tests`` GTest binary and returns its absolute path.

    Windows: the HIP SDK has no CMake HIP language support, so the CMake project builds
    only the four standalone ``sample_*.exe`` files with hipcc. Returns the build
    directory that holds them.
    """
    require_gpu_arch_for("rocprim")
    rocm_path = os.path.realpath(rock_dir)

    if rocprim_target_is_windows:
        return _build_windows_samples(gpu_arch, cmake_executor, cmake_build_dir, built_binary)

    if cmake_executor is None:
        rocprim_cmake_paths = [
            pathlib.Path(rocm_path) / "lib" / "cmake" / "rocprim",
            pathlib.Path(rocm_path) / "lib64" / "cmake" / "rocprim",
        ]
        if not any(p.is_dir() for p in rocprim_cmake_paths):
            pytest.fail(
                "rocprim CMake config not found. Searched:\n"
                + "\n".join(f"  {p}" for p in rocprim_cmake_paths)
                + "\nrocPRIM cmake configs are in prim_lib — add --prim to the "
                "install_rocm_from_artifacts.py invocation in e2e-nightly.yml."
            )

    build_dir = cmake_build_dir(
        src=_SRC_DIR,
        subdir="rocprim",
        gpu_arch=gpu_arch,
        extra_cmake_args=["-DCMAKE_BUILD_TYPE=Release"],
        compiler_mode="auto",
        label="rocprim",
        sync_dirs=[_SRC_DIR],
        artifact="rocprim_tests",
    )
    return built_binary(join_path(cmake_executor, build_dir, "rocprim_tests"), "rocprim_tests")
