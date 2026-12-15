# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Constants for the partition GEMM autotune tests."""

from __future__ import annotations

import pathlib

TOOLS_DIR = pathlib.Path(__file__).parent / "tools"

# Seconds the driver may run before the executor gives up on it.
PHASE_TIMEOUT = 1800.0
REPORT_TIMEOUT = 300.0
CONCURRENT_TIMEOUT = 3600.0
LOW_CLEARANCE_TIMEOUT = 2400.0
STOCK_TIMEOUT = 3600.0
SHORT_TIMEOUT = 600.0

# Sysfs files the framework partition plugin also reads.
COMPUTE_PARTITION_FILE = "current_compute_partition"
MEMORY_PARTITION_FILE = "current_memory_partition"

# The compute modes the stock GEMM test walks, in order.
STOCK_MODES = ("spx", "dpx", "qpx", "cpx")
