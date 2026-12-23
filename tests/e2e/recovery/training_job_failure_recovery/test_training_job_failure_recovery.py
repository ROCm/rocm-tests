# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Training-job failure recovery tests.

A PyTorch training job that runs out of VRAM, loses one DDP rank, or hits allocator
fragmentation must fail cleanly, free its GPU memory, and let a new job on the same GPUs
match a checksum. The reset scenario resets one idle GPU, so the node must run no other
ROCm process during it. dmesg must be readable (root, CAP_SYSLOG, or passwordless sudo) and
the GPUs must be in SPX mode. The scenarios run in ``tools/suite.py``; this module only runs
them and judges the report.
"""

from __future__ import annotations

import pytest

from tests.e2e.recovery.training_job_failure_recovery._constants import (
    DDP_STALL,
    FRAGMENTATION,
    RESET_IDLE,
    VRAM_OOM,
)
from tests.e2e.recovery.training_job_failure_recovery._helpers import check_report, run_scenario

pytestmark = [pytest.mark.usefixtures("require_torch")]


@pytest.mark.runtime.medium
def test_vram_oom_then_next_job(torch_python: str, target_executor, rock_dir: str, ld_path: dict) -> None:
    """An allocation larger than free VRAM raises OutOfMemoryError; VRAM returns and the next job matches."""
    check_report(run_scenario(target_executor, torch_python, rock_dir, ld_path, VRAM_OOM), VRAM_OOM)


@pytest.mark.runtime.medium
@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count(2)
def test_ddp_rank_stall_timeout(torch_python: str, target_executor, rock_dir: str, ld_path: dict) -> None:
    """A DDP rank that stops launching work makes the others leave with a timeout error in time."""
    check_report(run_scenario(target_executor, torch_python, rock_dir, ld_path, DDP_STALL), DDP_STALL)


@pytest.mark.runtime.medium
@pytest.mark.gpu_state.mutating
@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count("all")  # a reset disturbs every ROCm process on the node
def test_reset_idle_gpu_then_next_job(torch_python: str, target_executor, rock_dir: str, ld_path: dict) -> None:
    """amd-smi resets one idle GPU; no new GPU error appears and every job afterwards matches. Skips on XGMI."""
    check_report(run_scenario(target_executor, torch_python, rock_dir, ld_path, RESET_IDLE), RESET_IDLE)


@pytest.mark.runtime.medium
def test_caching_allocator_fragmentation(torch_python: str, target_executor, rock_dir: str, ld_path: dict) -> None:
    """Fragmented cached memory cannot serve a larger request; both releases free VRAM and the next job matches."""
    check_report(run_scenario(target_executor, torch_python, rock_dir, ld_path, FRAGMENTATION), FRAGMENTATION)
