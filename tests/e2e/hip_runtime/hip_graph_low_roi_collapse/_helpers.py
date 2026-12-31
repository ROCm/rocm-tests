# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Helpers for the HIP graph low-ROI collapse fixtures."""

from __future__ import annotations

import pathlib

from tests.e2e.hip_runtime.hip_graph_low_roi_collapse._constants import TOOLS_DIR


def stage_tools(target_executor) -> str:
    """Directory holding the driver on the node that runs it; uploaded when the node is remote."""
    executor = next(iter(target_executor))
    if hasattr(executor, "upload_tree"):
        return str(executor.upload_tree(str(TOOLS_DIR)))
    return str(TOOLS_DIR)


def absolute_path(path: pathlib.Path) -> str:
    """Absolute form of ``path``; remote workspace paths are already absolute."""
    return str(path if path.is_absolute() else path.resolve())
