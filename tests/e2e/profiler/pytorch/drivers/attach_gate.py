# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Attach gate for Python workloads (the protocol of the node-side attach_session helper; C++ side in attach_gate.h).

With PROFILER_TEST_ATTACH_GATE=<file>: attach_gate() prints "GATE pid=<pid>" and waits (up to 120 s) for <file>
while the harness attaches a profiler; detach_gate() prints "DETACH pid=<pid>" and waits (up to 300 s, longer than the
harness waits for the detach) for <file>.detached while it detaches; when the file never appears it prints
"GATE_TIMEOUT what=<GATE|DETACH> pid=<pid> waited_s=<s>" and goes on (the workload then ran without the attach or
detach it waited for). Without the variable both return at once.
"""

import os
import time


def _wait(what, path, limit):
    print(f"{what} pid={os.getpid()}", flush=True)
    t, end = time.perf_counter(), time.time() + limit
    while not os.path.exists(path) and time.time() < end:
        time.sleep(0.01)
    waited = round(time.perf_counter() - t, 3)
    if not os.path.exists(path):
        print(f"GATE_TIMEOUT what={what} pid={os.getpid()} waited_s={int(waited)}", flush=True)
    return waited


def attach_gate(warmup=None):
    """warmup: called first (the attach thread exists only after the GPU runtime starts).

    Returns False without a gate."""
    gate = os.environ.get("PROFILER_TEST_ATTACH_GATE")
    if not gate:
        return False
    if warmup:
        warmup()
    _wait("GATE", gate, 120)
    return True


def detach_gate():
    """Seconds waited for the detach, or None without a gate."""
    gate = os.environ.get("PROFILER_TEST_ATTACH_GATE")
    return _wait("DETACH", gate + ".detached", 300) if gate else None


def attach_threads():
    """Number of rocprofiler attach threads (rocp-bg-attach) in this process."""
    n = 0
    for t in os.listdir("/proc/self/task"):
        try:
            with open(f"/proc/self/task/{t}/comm") as fh:
                n += fh.read().startswith("rocp-bg-attach")
        except OSError:
            continue
    return n
