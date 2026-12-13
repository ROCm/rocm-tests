# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Fixtures shared by the KFD / MES tests.

A test directory's ``conftest.py`` overrides ``kfd_mes_spec`` and imports the fixtures it uses::

    from tests.common.kfd_mes.fixtures import kfd_mes_binary, kfd_mes_build_dir, kfd_mes_env  # noqa: F401

Order is fixed: the arch/GPU gate (``kfd_mes_env``) runs first, so an unsupported node is never
repartitioned; ``kfd_mes_partition`` then switches the node once for the module (the compute
partition plugin restores the original mode at module end).
"""

from __future__ import annotations

from dataclasses import dataclass
import os

import pytest

from tests.common.kfd_mes.constants import CMAKE_DIR, SINGLE_GPU_COUNT, SUPPORTED_ARCHS
from tests.common.kfd_mes.steps import KfdMesSpec


@dataclass(frozen=True)
class KfdMesEnv:
    """GPUs held on the node after the MI4XX gate."""

    arch: str
    physical_gpus: int

    def require_gpus(self, count: int) -> None:
        """Skip when fewer than ``count`` physical GPUs are held."""
        if self.physical_gpus < max(count, SINGLE_GPU_COUNT):
            pytest.skip(f"needs {count} physical GPUs; {self.physical_gpus} held on the node")


@pytest.fixture(scope="module")
def kfd_mes_spec() -> KfdMesSpec:
    """Per-test spec; every KFD / MES conftest overrides this."""
    raise NotImplementedError("override kfd_mes_spec in the test directory's conftest.py")


@pytest.fixture(scope="module")
def kfd_mes_env(compute_partition, node_pool) -> KfdMesEnv:
    """Skip unless every held GPU is a supported MI4XX part; return the arch and GPU count."""
    hold = node_pool.node_hold if node_pool is not None else None
    if hold is None or not hold.slots:
        pytest.skip("no GPUs held on the target node; MI4XX GPU required")
    arches = {slot.gpu_info.arch for slot in hold.slots}
    if arches - SUPPORTED_ARCHS:
        pytest.skip(f"requires MI4XX ({', '.join(sorted(SUPPORTED_ARCHS))}); node has {', '.join(sorted(arches))}")
    return KfdMesEnv(arch=sorted(arches)[0], physical_gpus=len(hold.slots))


@pytest.fixture(scope="module")
def kfd_mes_partition(compute_partition, kfd_mes_env: KfdMesEnv, kfd_mes_spec: KfdMesSpec) -> KfdMesEnv:
    """Switch the held node once to the spec partition mode, after the gate has passed."""
    compute_partition.set(kfd_mes_spec.partition_mode)
    return kfd_mes_env


@pytest.fixture(scope="module")
def kfd_mes_build_dir(kfd_mes_env: KfdMesEnv, kfd_mes_spec: KfdMesSpec, cmake_build_dir) -> str:
    """Configure and build the spec source tree; return the node-local build dir.

    The source tree and the shared CMake preamble live outside the test directory; both are
    passed as ``sync_dirs`` so remote nodes receive them before cmake runs.
    """
    return cmake_build_dir(
        src=kfd_mes_spec.src_dir,
        subdir=f"kfd/{kfd_mes_spec.name}",
        gpu_arch=kfd_mes_env.arch,
        gpu_arch_var="CMAKE_HIP_ARCHITECTURES",
        compiler_mode="cxx_hip",
        extra_cmake_args=list(kfd_mes_spec.cmake_args),
        label=kfd_mes_spec.name,
        sync_dirs=[kfd_mes_spec.src_dir, CMAKE_DIR],
        artifact=kfd_mes_spec.name,
    )


@pytest.fixture(scope="module")
def kfd_mes_binary(kfd_mes_build_dir: str, kfd_mes_spec: KfdMesSpec, built_binary) -> str:
    """Return the verified path of the built test binary."""
    return built_binary(os.path.join(kfd_mes_build_dir, kfd_mes_spec.name), kfd_mes_spec.name)
