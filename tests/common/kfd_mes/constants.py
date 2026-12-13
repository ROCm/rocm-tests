# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Constants shared by the KFD / MES tests."""

from __future__ import annotations

# GFX targets of the supported ASIC series (MI4XX) for these tests.
SUPPORTED_ARCHS = frozenset({"gfx1250"})

# Exit code a test binary uses to report an unsupported topology.
EXIT_SKIP = 77

# Source trees (CMakeLists.txt, sources and headers). The shared CMake preamble is staged with each.
KFD_MES_DIR = "tests/common/kfd_mes"
CMAKE_DIR = f"{KFD_MES_DIR}/cmake"
CWSR_SRC_DIR = f"{KFD_MES_DIR}/cwsr"
DUAL_DOMAIN_SRC_DIR = f"{KFD_MES_DIR}/dual_domain"

# Physical GPU counts of the documented platforms (1P1G / 1P4G).
SINGLE_GPU_COUNT = 1
MULTI_GPU_COUNT = 4

# Qualification run: seconds of work, and the executor / pytest limits that fit around it.
QUALIFY_DURATION_SEC = 1800
QUALIFY_TIMEOUT_SECS = 2700.0 + QUALIFY_DURATION_SEC  # the run plus generous margin
QUALIFY_PYTEST_TIMEOUT_SECS = int(QUALIFY_TIMEOUT_SECS) + 600
