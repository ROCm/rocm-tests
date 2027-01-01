# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Constants for the ROCgdb kernel-printf tests."""

from __future__ import annotations

import pathlib

AREA = "tests/e2e/system_tools/rocgdb_hostcall"
TOOLS_DIR = pathlib.Path(__file__).parent / "tools"
KERNEL_SOURCE = pathlib.Path(__file__).parent / "src" / "hostcall_printf.hip"

# Ring buffer modes, spelled as the runner's --mode option expects.
MODE_DEFAULT = "default"
MODE_DEVICE = "device"
MODE_SYSTEM = "system"

# Above the sum of the runner's own limits: three 300 s ROCgdb sessions, the probes and the amd-smi queries.
RUNNER_TIMEOUT = 3600.0

RESULT_PREFIX = "ROCGDB_HOSTCALL_RESULT "
