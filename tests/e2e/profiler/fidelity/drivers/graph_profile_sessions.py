# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""torch.profiler sessions on HIP-graph replay in several processes, then with a 20 ms wait before the stop.

  python3 graph_profile_sessions.py [repeats] [budget_s]
Runs torch_graph_profile.py (next to this file) with the interpreter running this script: once for 4, 16 and 64 nodes
(set "small"), `repeats` (default 5) times for 256 to 2,048 nodes (set "big"), and twice for 256 to 2,048 nodes with
GRAPH_STOP_DELAY_S=0.02 (set "delay"). Prints every TORCH_GRAPH line of those processes and, after each process, one
line "GRAPH_RUN set=<set> run=<n> rc=<rc> sizes=<n,...>" (rc in shell form: 128 + N for signal N, 124 when the process
was stopped at its time limit). Each process may take PER_RUN_S (1,200 s) and at most what is left of budget_s (default:
no budget); a process the budget leaves no time for is not started and printed with "rc=None not_started(budget)".
The session set and its check are ``tests/e2e/profiler/fidelity/_graph_check.py``.
"""

import contextlib
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import _node_helper_path
from exit_status import crash_lines

NODE_HELPER = _node_helper_path.HELPER  # the import above put the node helper on sys.path

HERE = Path(__file__).resolve().parent
SMALL = [4, 16, 64]
BIG = [256, 512, 1024, 2048]
DELAY_RUNS = 2
PER_RUN_S = 1200.0
MIN_RUN_S = 30.0


def run(tag, n, sizes, deadline, env=None):
    left = PER_RUN_S if deadline is None else min(PER_RUN_S, deadline - time.monotonic())
    label = f"GRAPH_RUN set={tag} run={n}"
    if left < MIN_RUN_S:
        print(f"{label} rc=None not_started(budget) sizes={','.join(map(str, sizes))}", flush=True)
        return
    p = subprocess.Popen(
        [sys.executable, str(HERE / "torch_graph_profile.py"), *map(str, sizes)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, **(env or {})},
        start_new_session=True,
    )
    try:
        out, err = p.communicate(timeout=left)
        rc = p.returncode
        rc = 128 - rc if rc < 0 else rc
    except subprocess.TimeoutExpired:
        with contextlib.suppress(OSError):
            os.killpg(p.pid, signal.SIGKILL)
        out, err = p.communicate()
        rc = 124
    for line in (out or "").splitlines():
        if line.startswith("TORCH_GRAPH"):
            print(line, flush=True)
    tail = " ".join((err or "").strip().splitlines()[-2:])[-300:]
    print(f"{label} rc={rc} sizes={','.join(map(str, sizes))}" + (f" stderr={tail!r}" if rc else ""), flush=True)
    if rc:  # where the process died (stack frames, glog lines, the SDK's pool release): its signature can be matched
        for x in crash_lines(f"{out}\n{err}"):
            print(f"  crash: {x}", flush=True)


def main():
    repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    budget = float(sys.argv[2]) if len(sys.argv) > 2 else None
    deadline = time.monotonic() + budget if budget else None
    run("small", 1, SMALL, deadline)
    for i in range(repeats):
        run("big", i + 1, BIG, deadline)
    for i in range(DELAY_RUNS):
        run("delay", i + 1, BIG, deadline, {"GRAPH_STOP_DELAY_S": "0.02"})


if __name__ == "__main__":
    main()
