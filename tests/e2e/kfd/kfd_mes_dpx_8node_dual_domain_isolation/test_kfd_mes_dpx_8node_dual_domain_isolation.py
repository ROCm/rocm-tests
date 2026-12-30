# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
DPX gives each physical GPU two isolated KFD compute domains.

Every DPX partition runs a cooperative kernel plus 16-stream GEMM and triad dispatch at the
same time. Topology, partition mode, per-XCD queue state and the kernel log are then checked.
A short run and a qualification run use the same verification.

Validates:
    1. Two compute nodes per physical GPU, with the expected CU count, in DPX on sysfs and amd-smi.
    2. Each worker sees one HIP device and completes dispatch with zero verification errors.
    3. Every DPX node has an HQD per XCD and every XCD has a MES ring while the kernel is resident.
    4. The KFD topology is unchanged after the run and the KFD process table is empty.
    5. The kernel log has no MES or KFD failure signature before or during the run.

Runs only on MI4XX GPUs (gfx1250) on a node in NPS2, switched to DPX; needs root or passwordless sudo.
"""

from __future__ import annotations

import pytest

from tests.common.kfd_mes.constants import QUALIFY_PYTEST_TIMEOUT_SECS
from tests.common.kfd_mes.dual_domain import QUALIFY_SHAPE, SHORT_SHAPE, run_dual_domain_step
from tests.e2e.kfd.kfd_mes_dpx_8node_dual_domain_isolation._constants import SPEC

pytestmark = [
    pytest.mark.hw.multi_gpu,  # Needs every physical GPU on the node. Overrides the kfd profile hw.gpu.
    pytest.mark.gpu_count("all"),
    pytest.mark.partition.dpx,
    pytest.mark.partition.nps2,  # Memory partition is only checked, never changed.
    pytest.mark.xdist_group("kfd_mes_dpx_8node_dual_domain_isolation"),  # compute_partition holds the node.
]


@pytest.mark.runtime.fast
def test_kfd_mes_dpx_8node_dual_domain_isolation(
    target_executor, rock_dir: str, ld_path: dict, kfd_mes_partition, kfd_mes_binary: str
):
    """Short run: 60 s of concurrent dual-domain dispatch on every physical GPU."""
    run_dual_domain_step(
        target_executor, rock_dir, ld_path, kfd_mes_binary, SPEC, kfd_mes_partition.physical_gpus, SHORT_SHAPE
    )


@pytest.mark.runtime.soak
@pytest.mark.ci.weekly
@pytest.mark.timeout(QUALIFY_PYTEST_TIMEOUT_SECS)
def test_kfd_mes_dpx_8node_dual_domain_isolation_qualification(
    target_executor, rock_dir: str, ld_path: dict, kfd_mes_partition, kfd_mes_binary: str
):
    """Qualification: 1800 s of dispatch; a missing topology fails instead of skipping."""
    run_dual_domain_step(
        target_executor, rock_dir, ld_path, kfd_mes_binary, SPEC, kfd_mes_partition.physical_gpus, QUALIFY_SHAPE
    )
