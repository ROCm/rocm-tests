# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Constants for the training-job failure recovery tests."""

from __future__ import annotations

import pathlib

TOOLS_DIR = pathlib.Path(__file__).parent / "tools"

# Scenario names, spelled as the suite's --scenario option expects.
VRAM_OOM = "vram_oom_then_next_job"
DDP_STALL = "ddp_rank_stall_timeout"
RESET_IDLE = "reset_idle_gpu_then_next_job"
FRAGMENTATION = "caching_allocator_fragmentation"

# The suite runs several child processes per scenario, each capped at 600 s by the suite.
SCENARIO_TIMEOUT = 3600.0
SHORT_TIMEOUT = 120.0

# The suite refuses to run when these are set; it selects GPUs with --gpus instead.
REJECTED_ENV = ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
