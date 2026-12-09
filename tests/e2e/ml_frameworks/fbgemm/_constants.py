# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""FBGEMM TBE UVM FP16 cache test constants and configuration parameters.

Benchmark tuning parameters and timeout configuration.
"""

from __future__ import annotations

import os
import pathlib
import shlex

from framework.common.workspace_layout import REMOTE_WORKSPACE_DIR

# Host output/ tree bind-mounted into the container at a fixed absolute target.
_OUTPUT_HOST = pathlib.Path("output").resolve()
_CONTAINER_WORKSPACE = f"/mnt/{REMOTE_WORKSPACE_DIR}"
CONTAINER_MOUNT_FLAGS = f"-v {shlex.quote(str(_OUTPUT_HOST))}:{_CONTAINER_WORKSPACE}"

# FBGEMM repository and reference pin.
FBGEMM_REPO = os.environ.get("FBGEMM_REPO", "https://github.com/pytorch/FBGEMM.git")
FBGEMM_REF = os.environ.get("FBGEMM_REF", "v1.8.0")

# Benchmark parameters: iterations, warmup runs, and repetitions per cache mode.
BENCH_ITERS = 100
BENCH_WARMUP = 10
BENCH_REPS = 3

# Performance ratio limits for UVM and device-memory benchmarks.
# If exceeded, the test fails with a performance regression.
UVM_BWD_MAX_RATIO = 1.5  # UVM backward FP16/FP32 cache ratio
UVM_FWD_MAX_RATIO = 1.2  # UVM forward FP16/FP32 cache ratio
DEV_BWD_MAX_RATIO = 1.5  # Device-memory backward ratio (regression guard)

# Early-stop threshold: if UVM backward ratio exceeds this after rep 1,
# skip remaining reps (performance is too far out of spec).
EARLY_STOP_RATIO = 10.0

# Test timeout (seconds): covers setup, benchmark runs, and cache tests.
RUN_TIMEOUT = float(os.environ.get("FBGEMM_RUN_TIMEOUT", "1800.0"))
