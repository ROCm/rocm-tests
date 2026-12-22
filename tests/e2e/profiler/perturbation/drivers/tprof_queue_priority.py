# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""torch.profiler and the GPU queues' priority (node side). Spec: python (PyTorch interpreter).

A PyTorch process with a high-priority stream runs matmuls for 6 s with torch.profiler inactive, then 6 s inside a
torch.profiler window (DEBUG_HIP_IGNORE_STREAM_PRIORITY=0, so HIP applies stream priorities). 3 s into each phase the
process's queues are read from KFD debugfs mqds (root): cp_hqd_pipe_priority and cp_hqd_queue_priority are dwords 133
and 134 of the gfx9 struct v9_mqd, only once the process printed the phase line and is alive. Result: per phase
'queues=N priorities=a:b/... raised=M' ('unreadable' when mqds cannot be read), which phases were reached alive, the
phase the process died before (when it did), its rc and console tail.
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n

QP = """import time, torch
from torch.profiler import profile, ProfilerActivity
hi = torch.cuda.Stream(priority=-1); x = torch.randn(4096, 4096, device="cuda")
def work(sec):
    t = time.time()
    while time.time() - t < sec:
        with torch.cuda.stream(hi):
            y = x @ x
        torch.cuda.synchronize()
print("PHASE off", flush=True); work(6)
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]):
    print("PHASE on", flush=True); work(6)
print("PHASE done", flush=True)
"""


def snap(w: str, pid: int, tag: str) -> str:
    return n.mqd_priorities(pid, f"{w}/mqds_{tag}.txt")


def main() -> None:
    s = n.spec()
    w = s["work"]
    if not os.path.exists("/sys/kernel/debug/kfd/mqds"):
        n.privileged.run_as_root(["mount", "-t", "debugfs", "none", "/sys/kernel/debug"], timeout=60)
    with open(f"{w}/qp.py", "w") as fh:
        fh.write(QP)
    lg = f"{w}/qp.log"
    p = n.start([s["python"], f"{w}/qp.py"], lg, env={"DEBUG_HIP_IGNORE_STREAM_PRIORITY": "0"})
    out: dict = {"reached": {}}
    for phase in ("off", "on"):
        reached = n.wait_for(lg, rf"PHASE {phase}", 20, p)
        time.sleep(3)
        alive = p.poll() is None
        out["reached"][phase] = reached and alive
        if not (reached and alive):
            out["died_before"] = phase if p.poll() is not None else ""
            break
        out[phase] = snap(w, p.pid, phase)
    out["rc"] = n.wait(p, 300)
    n.log(str(out))
    out["tail"] = n.read(lg)[-2000:]
    n.emit(out)


if __name__ == "__main__":
    main()
