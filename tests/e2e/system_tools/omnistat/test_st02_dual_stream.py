# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""ST-02: kernel+RCCL dual-stream tracing, RCCL disable, and system-mode no-op."""

from __future__ import annotations

import pytest

from tests.e2e.system_tools.omnistat._helpers import check_status, run_action


@pytest.mark.runtime.medium
def test_st02_both_streams(omnistat_ready, target_executor, rock_dir: str, ld_path: dict) -> None:
    """Kernel and RCCL streams both appear in TSDB with dual-stream tracing enabled."""
    del omnistat_ready
    check_status(run_action(target_executor, rock_dir, ld_path, "st02_both"), "test_st02_both_streams")


@pytest.mark.runtime.medium
def test_st02_kernel_when_rccl_disabled(omnistat_ready, target_executor, rock_dir: str, ld_path: dict) -> None:
    """Kernel stream remains present when OMNISTAT_TRACE_DISABLE_RCCL=1."""
    del omnistat_ready
    check_status(
        run_action(target_executor, rock_dir, ld_path, "st02_no_rccl"),
        "test_st02_kernel_when_rccl_disabled",
    )


@pytest.mark.runtime.medium
def test_st02_system_mode_rccl_noop(omnistat_ready, target_executor, rock_dir: str, ld_path: dict) -> None:
    """System-mode omnistat-monitor does not emit omnistat_rccl_* series."""
    del omnistat_ready
    check_status(
        run_action(target_executor, rock_dir, ld_path, "st02_system_mode"),
        "test_st02_system_mode_rccl_noop",
    )
