# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Per-test constants for mes_cwsr_register_context_bit_integrity."""

from __future__ import annotations

from tests.common.kfd_mes.constants import CWSR_SRC_DIR
from tests.common.kfd_mes.steps import KfdMesSpec

SPEC = KfdMesSpec(
    name="mes_cwsr_register_context_bit_integrity",
    src_dir=CWSR_SRC_DIR,
    cmake_args=("-DMES_CWSR_TEST=mes_cwsr_register_context_bit_integrity",),
    partition_mode="spx",
    required_checks=("context save base and CWSR", "lane values", "kernel log"),
)
