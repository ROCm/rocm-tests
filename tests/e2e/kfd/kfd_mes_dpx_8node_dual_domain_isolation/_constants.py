# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Per-test constants for kfd_mes_dpx_8node_dual_domain_isolation."""

from __future__ import annotations

from tests.common.kfd_mes.constants import DUAL_DOMAIN_SRC_DIR
from tests.common.kfd_mes.steps import KfdMesSpec

# Rows that must read "[PASS]" in the report, in addition to one dispatch row per partition.
REQUIRED_CHECKS = (
    "KFD topology readable before the run",
    "CU oracle derived from num_xcc is a documented board value",
    "KFD compute node count",
    "Compute nodes are unique and homogeneous",
    "Each physical GPU exposes two DPX nodes",
    "DPX mode on physical GPU sysfs",
    "amd-smi accelerator partition is DPX",
    "amd-smi CU count matches the DPX oracle",
    "amd-smi reports every GPU present with a normal hotspot",
    "dmesg is readable",
    "Worker processes started",
    "Cooperative kernel is resident on every GPU",
    "KFD process table shows active workers",
    "Each DPX node has an HQD per XCD while the cooperative kernel is resident",
    "Each XCD has a MES ring",
    "Worker exit status is 0",
    "KFD process table is empty after worker exit",
    "KFD topology stable across the run",
    "dmesg has no MES or KFD failure signature",
    "workload dmesg delta is clean",
)

SPEC = KfdMesSpec(
    name="kfd_mes_dpx_8node_dual_domain_isolation",
    src_dir=DUAL_DOMAIN_SRC_DIR,
    partition_mode="dpx",
    required_checks=REQUIRED_CHECKS,
)
