# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""torch.profiler and the GPU queues' priority (node side). Spec: python (PyTorch interpreter).

A PyTorch process with a high-priority stream runs matmuls for 6 s with torch.profiler inactive, then 6 s inside a
torch.profiler window (DEBUG_HIP_IGNORE_STREAM_PRIORITY=0, so HIP applies stream priorities). 3 s into each phase the
process's queues are read from KFD debugfs mqds (root): cp_hqd_pipe_priority and cp_hqd_queue_priority are dwords 133
and 134 of the gfx9 struct v9_mqd. Result: per phase 'queues=N priorities=a:b/... raised=M', and the process's rc.
"""

from __future__ import annotations

import os
import re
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
    text = n.privileged.run_as_root(["cat", "/sys/kernel/debug/kfd/mqds"], timeout=120).stdout
    q, words, cur = -1, {}, False
    lines = []
    for line in text.splitlines():
        if line.startswith("Process "):
            cur = line.split()[1:2] == [str(pid)]
        if not cur:
            continue
        lines.append(line)
        if "queue on device" in line:
            q += 1
        m = re.match(r"\s+([0-9a-f]{8}): (.*)", line)
        if m and q >= 0:
            base = int(m.group(1), 16) // 4
            for i, word in enumerate(m.group(2).split()):
                words[(q, base + i)] = int(word, 16)
    with open(f"{w}/mqds_{tag}.txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    pr = sorted((words.get((k, 133), -1), words.get((k, 134), -1)) for k in range(q + 1))
    return f"queues={q + 1} priorities={'/'.join(f'{a}:{b}' for a, b in pr)} raised={sum(1 for a, _ in pr if a >= 2)}"


def main() -> None:
    s = n.spec()
    w = s["work"]
    if not os.path.exists("/sys/kernel/debug/kfd/mqds"):
        n.privileged.run_as_root(["mount", "-t", "debugfs", "none", "/sys/kernel/debug"], timeout=60)
    with open(f"{w}/qp.py", "w") as fh:
        fh.write(QP)
    lg = f"{w}/qp.log"
    p = n.start([s["python"], f"{w}/qp.py"], lg, env={"DEBUG_HIP_IGNORE_STREAM_PRIORITY": "0"})
    out = {}
    for phase in ("off", "on"):
        n.wait_for(lg, rf"PHASE {phase}", 20, p)
        time.sleep(3)
        out[phase] = snap(w, p.pid, phase)
    out["rc"] = n.wait(p, 300)
    n.log(str(out))
    n.emit(out)


if __name__ == "__main__":
    main()
