# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Queue priority of a high-priority HIP stream without a profiler and under --sys-trace (node side).
Spec: bin (prio_stream).

`prio_stream 8` (a high- and a low-priority stream, both busy for 8 s) runs with DEBUG_HIP_IGNORE_STREAM_PRIORITY=0
(HIP ignores stream priority otherwise), once bare and once under rocprofv3 --sys-trace (the queue-replacement path).
Once it prints READY (both streams ran a kernel) and is still alive, its queues are read from KFD debugfs mqds as root
(``_node.mqd_priorities``: pipe and queue priority per queue, how many have the raised pipe priority). Result per run:
the PRIORITY line, whether it got ready, the mqds summary, exit code and console tail; the count of rocprofv3's
queue-replacement warnings in the profiled run.
"""

from __future__ import annotations

import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n

WARN = re.compile(r"replacing hsa_amd_queue_create queue|priority and CU[- ]mask from the descriptor are not preserved")


def one(s: dict, w: str, tag: str, pre: list) -> dict:
    lg = f"{w}/{tag}.log"
    p = n.start([*pre, s["bin"], "8"], lg, env={"DEBUG_HIP_IGNORE_STREAM_PRIORITY": "0"})
    ready = n.wait_for(lg, r"^READY pid=\d+", 120, p)
    m = re.search(r"^READY pid=(\d+)", n.read(lg), re.M)
    time.sleep(1)
    res = {"ready": bool(ready and m and p.poll() is None), "mqds": ""}
    if res["ready"]:
        res["mqds"] = n.mqd_priorities(int(m.group(1)), f"{w}/mqds_{tag}.txt")
    res["rc"] = n.wait(p, 120)
    text = n.read(lg)
    res["priority_line"] = n.first_line(lg, r"^PRIORITY").strip()
    res["tail"] = text[-2000:]
    n.log(f"{tag}: ready={res['ready']} rc={res['rc']} {res['mqds']} {res['priority_line']}")
    return res


def main() -> None:
    s = n.spec()
    w = s["work"]
    out = {"bare": one(s, w, "bare", [])}
    if out["bare"]["ready"]:
        out["sys"] = one(s, w, "sys", [s["rocprofv3"], "--sys-trace", "-d", f"{w}/t", "-o", "run", "--"])
        out["warnings"] = len(WARN.findall(n.read(f"{w}/sys.log")))
    n.drop(f"{w}/t")
    n.emit(out)


if __name__ == "__main__":
    main()
