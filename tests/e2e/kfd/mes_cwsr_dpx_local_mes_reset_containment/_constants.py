# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Per-test constants for mes_cwsr_dpx_local_mes_reset_containment."""

from __future__ import annotations

from tests.common.kfd_mes.constants import CWSR_SRC_DIR
from tests.common.kfd_mes.steps import KfdMesSpec

SPEC = KfdMesSpec(
    name="mes_cwsr_dpx_local_mes_reset_containment",
    src_dir=CWSR_SRC_DIR,
    cmake_args=("-DMES_CWSR_TEST=mes_cwsr_dpx_local_mes_reset_containment",),
    partition_mode="dpx",
    required_checks=("candidate CWSR", "golden partitions", "post-recovery dispatch", "kernel log"),
)
