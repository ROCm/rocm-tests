# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
CWSR on an SPX partition must restore wave context, not only the MQD timestamps.

A resident kernel on each physical GPU stores one value per lane, stays live across repeated
CU-mask save/restore pulses, then writes the lanes again. All 64 lanes must match.

Validates:
    1. The MQD shows a non-zero context-save base and completed save and restore timestamps.
    2. All 64 held lane values match before and after CWSR.
    3. The kernel log has no reset or fault signature.
    4. Build, ctest, 1P1G and 1P4G smoke runs and a qualification run all pass.

Runs only on MI4XX GPUs (gfx1250) with the node switched to SPX; needs root or passwordless sudo.
"""

from __future__ import annotations

import pytest

from tests.common.kfd_mes.constants import QUALIFY_PYTEST_TIMEOUT_SECS
from tests.common.kfd_mes.cwsr import qualify_shape, run_binary_step, run_ctest, smoke_shape
from tests.e2e.kfd.mes_cwsr_register_context_bit_integrity._constants import SPEC

pytestmark = [
    pytest.mark.hw.multi_gpu,  # Needs every physical GPU on the node. Overrides the kfd profile hw.gpu.
    pytest.mark.gpu_count("all"),
    pytest.mark.partition.spx,
    pytest.mark.xdist_group("mes_cwsr_register_context_bit_integrity"),  # compute_partition holds the node.
]


@pytest.mark.runtime.medium
def test_mes_cwsr_register_context_bit_integrity_build_ctest(
    target_executor, ld_path: dict, kfd_mes_partition, kfd_mes_build_dir: str
):
    """Build the tree with CMake and run its ctest suite (host parser fixture and GPU smoke)."""
    run_ctest(target_executor, ld_path, kfd_mes_build_dir, SPEC)


@pytest.mark.runtime.fast
def test_mes_cwsr_register_context_bit_integrity_1p1g(
    target_executor, ld_path: dict, kfd_mes_partition, kfd_mes_binary: str
):
    """1P1G smoke: one physical GPU."""
    run_binary_step(target_executor, ld_path, kfd_mes_binary, SPEC, smoke_shape(1))


@pytest.mark.runtime.fast
def test_mes_cwsr_register_context_bit_integrity_1p4g(
    target_executor, ld_path: dict, kfd_mes_partition, kfd_mes_binary: str
):
    """1P4G smoke: four physical GPUs."""
    shape = smoke_shape(4)
    kfd_mes_partition.require_gpus(shape.gpu_count)
    run_binary_step(target_executor, ld_path, kfd_mes_binary, SPEC, shape)


@pytest.mark.runtime.soak
@pytest.mark.ci.weekly
@pytest.mark.timeout(QUALIFY_PYTEST_TIMEOUT_SECS)
def test_mes_cwsr_register_context_bit_integrity_qualification(
    target_executor, ld_path: dict, kfd_mes_partition, kfd_mes_binary: str
):
    """Qualification on four physical GPUs; an unsupported topology fails instead of skipping."""
    shape = qualify_shape()
    kfd_mes_partition.require_gpus(shape.gpu_count)
    run_binary_step(target_executor, ld_path, kfd_mes_binary, SPEC, shape)
