# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""GPU-idle checks around a profiler test (node-wide: KFD process list, plus /dev/kfd holders on Linux 6.17+).

The framework's GPU lock covers one pytest session only, and driver-side effects (queue preemption, counters) are
node-wide, so a test records which other GPU processes were present. On Linux 6.17 and later a GPU process can be
missing from /sys/class/kfd/kfd/proc; there an empty list is confirmed from every process's open /dev/kfd, and when that
cannot be read (no root or sudo, container pid namespace) the check is reported as unverified. The check after the test
counts only processes on the test's own GPU, so jobs on the node's other GPUs neither delay nor change it.
"""

from __future__ import annotations

import logging
import os
import time

import pytest

logger = logging.getLogger("rocm.test")
REQUIRE_IDLE_ENV = "ROCM_TEST_PROFILER_REQUIRE_IDLE"


def precheck(node) -> dict:
    """Other GPU processes before the test; skips when ROCM_TEST_PROFILER_REQUIRE_IDLE=1 and the node is not idle."""
    snap = node.gpu_procs()
    if snap["pids"]:
        desc = ", ".join(f"{p}({snap.get('comm', {}).get(str(p), '?')})" for p in snap["pids"])
        if os.environ.get(REQUIRE_IDLE_ENV) == "1":
            pytest.skip(f"TEST PLATFORM: other GPU processes on the node: {desc} ({REQUIRE_IDLE_ENV}=1)")
        logger.warning(
            "other GPU processes on the node at the start of the test: %s (idle_check=%s)", desc, snap["idle_check"]
        )
    if not snap["idle_check"].startswith("verified"):
        logger.warning("GPU-idle check %s: a GPU process may be invisible to the KFD process list", snap["idle_check"])
    return snap


def leftovers(
    node, before: dict, wait_s: float = 120.0, poll_s: float = 5.0, elsewhere: list[int] | None = None
) -> list[int]:
    """Processes on the test's GPU (the snapshot's ``on_gpu``) that appeared during the test and are still there after
    waiting up to wait_s. New GPU processes on the node's other GPUs belong to other jobs: they are not waited for and,
    with *elsewhere*, are appended to it for the report."""
    old = set(before.get("pids", ()))
    end = time.monotonic() + wait_s
    while True:
        snap = node.gpu_procs()
        new = sorted(set(snap.get("on_gpu", snap["pids"])) - old)
        if not new or time.monotonic() >= end:
            if elsewhere is not None:
                elsewhere.extend(sorted(set(snap["pids"]) - old - set(new)))
            return new
        time.sleep(poll_s)
