# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
CWSR on one DPX partition must not disturb the other partitions.

Partition 0 of physical GPU 0 is preempted by repeated CU-mask changes while the sibling
partition (and, on 1P4G, the other physical GPUs) run checksum kernels.

Validates:
    1. The candidate queue records a fresh MQD save and restore.
    2. Every golden partition finishes with correct checksums.
    3. The candidate accepts a fresh dispatch after recovery and its queue is cleaned up.
    4. The kernel log has no reset or fault signature.
    5. Build, ctest, 1P1G and 1P4G smoke runs and a qualification run all pass.

Runs only on MI4XX GPUs (gfx1250) with the node switched to DPX; needs root or passwordless sudo.
"""

from __future__ import annotations

import pytest

from tests.common.kfd_mes.constants import QUALIFY_PYTEST_TIMEOUT_SECS
from tests.common.kfd_mes.cwsr import qualify_shape, run_binary_step, run_ctest, smoke_shape
from tests.e2e.kfd.mes_cwsr_dpx_local_mes_reset_containment._constants import SPEC

pytestmark = [
    pytest.mark.hw.multi_gpu,  # Needs every physical GPU on the node. Overrides the kfd profile hw.gpu.
    pytest.mark.gpu_count("all"),
    pytest.mark.partition.dpx,
    pytest.mark.xdist_group("mes_cwsr_dpx_local_mes_reset_containment"),  # compute_partition holds the node.
]


@pytest.mark.runtime.medium
def test_mes_cwsr_dpx_local_mes_reset_containment_build_ctest(
    target_executor, ld_path: dict, kfd_mes_partition, kfd_mes_build_dir: str
):
    """Build the tree with CMake and run its ctest suite (host parser fixture and GPU smoke)."""
    run_ctest(target_executor, ld_path, kfd_mes_build_dir, SPEC)


@pytest.mark.runtime.fast
def test_mes_cwsr_dpx_local_mes_reset_containment_1p1g(
    target_executor, ld_path: dict, kfd_mes_partition, kfd_mes_binary: str
):
    """1P1G smoke: one physical GPU."""
    run_binary_step(target_executor, ld_path, kfd_mes_binary, SPEC, smoke_shape(1))


@pytest.mark.runtime.fast
def test_mes_cwsr_dpx_local_mes_reset_containment_1p4g(
    target_executor, ld_path: dict, kfd_mes_partition, kfd_mes_binary: str
):
    """1P4G smoke: four physical GPUs."""
    shape = smoke_shape(4)
    kfd_mes_partition.require_gpus(shape.gpu_count)
    run_binary_step(target_executor, ld_path, kfd_mes_binary, SPEC, shape)


@pytest.mark.runtime.soak
@pytest.mark.ci.weekly
@pytest.mark.timeout(QUALIFY_PYTEST_TIMEOUT_SECS)
def test_mes_cwsr_dpx_local_mes_reset_containment_qualification(
    target_executor, ld_path: dict, kfd_mes_partition, kfd_mes_binary: str
):
    """Qualification on four physical GPUs; an unsupported topology fails instead of skipping."""
    shape = qualify_shape()
    kfd_mes_partition.require_gpus(shape.gpu_count)
    run_binary_step(target_executor, ld_path, kfd_mes_binary, SPEC, shape)
