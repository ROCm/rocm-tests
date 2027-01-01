# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""ROCgdb with kernel printf (the HIP hostcall path) and with each AQL queue ring buffer placement.

Ported from:   private source withheld
Upstream ref:  private source withheld; approval recorded
Ported on:     2026-12-31
OSS license:   MIT

Validates:
    1. Every kernel printf line appears exactly once across a breakpoint, a SIGINT and an ``interrupt`` stop.
    2. Each stop lands inside a running launch, holds the GPU still, and the program then exits normally.
    3. The runtime log shows the ring buffer placement that DEBUG_CLR_AQL_DEV_QUEUE asked for.

A failed debug session can end in a GPU reset that reaches every linked GPU, so each test reserves the node.
"""

from __future__ import annotations

import pytest

from tests.e2e.system_tools.rocgdb_hostcall._constants import MODE_DEFAULT, MODE_DEVICE, MODE_SYSTEM
from tests.e2e.system_tools.rocgdb_hostcall._helpers import check_report, run_sessions


@pytest.mark.runtime.medium
@pytest.mark.gpu_count("all")
def test_hostcall_default_ring(target_executor, hostcall_printf_binary: str, rock_dir: str, ld_path: dict) -> None:
    """Kernel printf survives all three stops with the ring buffer the runtime picks."""
    check_report(run_sessions(target_executor, hostcall_printf_binary, rock_dir, ld_path, MODE_DEFAULT))


@pytest.mark.runtime.medium
@pytest.mark.gpu_count("all")
def test_hostcall_device_ring(target_executor, hostcall_printf_binary: str, rock_dir: str, ld_path: dict) -> None:
    """Same with the ring buffer forced to device memory. Skips where the runtime does not support that."""
    check_report(run_sessions(target_executor, hostcall_printf_binary, rock_dir, ld_path, MODE_DEVICE))


@pytest.mark.runtime.medium
@pytest.mark.gpu_count("all")
def test_hostcall_system_ring(target_executor, hostcall_printf_binary: str, rock_dir: str, ld_path: dict) -> None:
    """Same with the ring buffer forced to system memory."""
    check_report(run_sessions(target_executor, hostcall_printf_binary, rock_dir, ld_path, MODE_SYSTEM))
