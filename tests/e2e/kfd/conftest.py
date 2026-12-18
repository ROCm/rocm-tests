# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
conftest.py -- Build fixture for tests/e2e/kfd/ (KFD / kfdtest suite).

``kfdtest`` is the GTest suite for the Kernel Fusion Driver (KFD) — the AMD GPU
kernel driver / thunk layer (libhsakmt) at the base of the ROCm stack. Upstream
it lives in the ROCm/rocm-systems monorepo under
``projects/rocr-runtime/libhsakmt/tests/kfdtest``.

    1. Sparse-clone the ``libhsakmt`` project subtree from ROCm/rocm-systems.
       The whole project (not just ``tests/kfdtest``) is checked out because
       kfdtest's CMakeLists.txt resolves the thunk headers via the relative path
       ``${PROJECT_SOURCE_DIR}/../../include`` -> ``libhsakmt/include`` (which
       carries ``hsakmt/hsakmt.h`` and ``hsakmt/linux/kfd_ioctl.h``). A narrower
       checkout of only ``tests/kfdtest`` omits that sibling ``include`` tree and
       the build fails with ``'hsakmt/hsakmt.h' file not found``.
    2. Configure + build it with CMake against the resolved TheRock/ROCm install,
       replicating the original test's CMake arguments:
         -DCMAKE_C_COMPILER   = <rocm>/.../clang (amdclang)
         -DCMAKE_CXX_COMPILER = <rocm>/.../clang++ (amdclang++)
         -DCMAKE_PREFIX_PATH  = <rocm>            (added automatically by cmake_build)
         -DROCM_PATH          = <rocm>            (added automatically by cmake_build)
         -DCMAKE_EXE_LINKER_FLAGS = -ldl
         -DROCM_DIR           = <rocm>
         -DOPENCL_DIR         = <rocm>

Provisioning assumptions (see the module docstring in test_kfd.py for the full
list): the target node must have a loaded ``amdgpu`` kernel module and the KFD
character device (``/dev/kfd``). OS build/runtime dependencies (libdrm, libnuma)
are expected to be provisioned on the fleet via ``--pre-install`` rather than
installed from inside the test (the original test installed these itself, which
is host-provisioning and out of scope for a framework test).

The other fixtures compile the programs in ``src/`` that the GPU fault, process
isolation and GPU reset tests run.
"""

from __future__ import annotations

import logging

import pytest

from tests.common.kfd import build_kfdtest_binary, find_kfdtest_binary

logger = logging.getLogger(__name__)


@pytest.fixture(scope="session")
def kfdtest_binary(
    rock_dir: str,
    compiler_build_dir: str,
    framework_config,
    external_build,
    cmake_executor,
    gpu_arch: str | None,
    built_binary,
    cmake_build_dir,
) -> str:
    """Return the absolute path to the ``kfdtest`` binary.

    Mirrors the original test: checks for a pre-installed binary first (via
    the kfdtest ROCm package), then builds from source as a fallback.
    Session-scoped so the clone + build happens once per session.
    """
    preinstalled = find_kfdtest_binary(rock_dir, cmake_executor)
    if preinstalled:
        logger.info("kfdtest: using pre-installed binary at %s", preinstalled)
        return preinstalled

    logger.info("kfdtest: no pre-installed binary found; building from source")
    return build_kfdtest_binary(
        rock_dir=rock_dir,
        external_build=external_build,
        cmake_executor=cmake_executor,
        framework_config=framework_config,
        cmake_build_dir_fn=cmake_build_dir,
        built_binary_fn=built_binary,
        gpu_arch=gpu_arch,
        compiler_build_dir=compiler_build_dir,
    )


@pytest.fixture(scope="session")
def gpu_fault_provoker_binary(compile_binary) -> str:
    """Compile the program that takes a GPU memory access fault on purpose."""
    return compile_binary(
        src="tests/e2e/kfd/src/gpu_fault_provoker.cpp",
        output_name="gpu_fault_provoker",
        subdir="kfd",
    )


@pytest.fixture(scope="session")
def fill_readback_check_binary(compile_binary) -> str:
    """Compile the hipMemset fill and read-back check."""
    return compile_binary(
        src="tests/e2e/kfd/src/fill_readback_check.cpp",
        output_name="fill_readback_check",
        subdir="kfd",
    )


@pytest.fixture(scope="session")
def fill_loop_check_binary(compile_binary) -> str:
    """Compile the repeated hipMemset fill and read-back loop."""
    return compile_binary(
        src="tests/e2e/kfd/src/fill_loop_check.cpp",
        output_name="fill_loop_check",
        subdir="kfd",
    )


@pytest.fixture(scope="session")
def rccl_allreduce_check_binary(compile_binary) -> str:
    """Compile the ncclAllReduce check across every visible GPU; links rccl."""
    return compile_binary(
        src="tests/e2e/kfd/src/rccl_allreduce_check.cpp",
        output_name="rccl_allreduce_check",
        subdir="kfd",
        extra_flags=["-lrccl"],
    )


@pytest.fixture(scope="session")
def reset_idle_holder_binary(compile_binary) -> str:
    """Compile the job that holds device data while it is idle across a GPU reset."""
    return compile_binary(
        src="tests/e2e/kfd/src/reset_idle_holder.cpp",
        output_name="reset_idle_holder",
        subdir="kfd",
    )


@pytest.fixture(scope="session")
def fault_exit_race_binary(compile_binary) -> str:
    """Compile the program that kills processes while they take a GPU fault."""
    return compile_binary(
        src="tests/e2e/kfd/src/fault_exit_race.cpp",
        output_name="fault_exit_race",
        subdir="kfd",
    )
