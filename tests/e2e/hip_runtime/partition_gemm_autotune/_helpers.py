# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Helpers for the partition GEMM autotune fixtures and tests."""

from __future__ import annotations

import re

from tests.e2e.hip_runtime.partition_gemm_autotune._constants import (
    COMPUTE_PARTITION_FILE,
    MEMORY_PARTITION_FILE,
    TOOLS_DIR,
)


def stage_tools(target_executor) -> str:
    """Directory holding the driver on the node that runs it; uploaded when the node is remote."""
    executor = next(iter(target_executor))
    if hasattr(executor, "upload_tree"):
        return str(executor.upload_tree(str(TOOLS_DIR)))
    return str(TOOLS_DIR)


def partition_values(target_executor, filename: str) -> str:
    """Distinct values of one sysfs partition file across the node's GPUs, newline separated."""
    result = target_executor.run(
        f"cat /sys/bus/pci/devices/*/{filename} 2>/dev/null | sort -u",
        timeout=60.0,
    )
    return (result.stdout or "").strip()


def has_compute_partitioning(target_executor) -> bool:
    """True when the node's GPUs report a compute partition."""
    return bool(partition_values(target_executor, COMPUTE_PARTITION_FILE))


def memory_partition(target_executor) -> str:
    """The node's memory partition (NPS) values."""
    return partition_values(target_executor, MEMORY_PARTITION_FILE)


def line_matches(pattern: str, text: str) -> bool:
    """True when a whole line of ``text`` matches ``pattern`` (anchored, multi-line)."""
    return re.search(rf"^{pattern}$", text, re.MULTILINE) is not None
