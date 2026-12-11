# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Puts the profiler tests' node_helper directory on sys.path for the drivers here (node side, standard library only).

The controller stages ``tests/common/profiler/node_helper`` and names it in ROCM_TEST_PROFILER_NODE_HELPER for every
node command; in a repository checkout the directory is found relative to this file.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

HELPER = os.environ.get("ROCM_TEST_PROFILER_NODE_HELPER") or str(
    Path(__file__).resolve().parents[4] / "common" / "profiler" / "node_helper"
)
if HELPER not in sys.path:
    sys.path.insert(0, HELPER)
