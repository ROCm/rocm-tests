# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU use of hipDeviceScheduleBlockingSync waits under the profiler (node side). Spec: bin (event_wait_bench).

`event_wait_bench 20 50 0 blocking` without a profiler, under --kernel-trace and under --sys-trace; result: the
EVWAIT line's process CPU (cpu_pct) and waiting-thread CPU (wait_thread_cpu_pct), exit code and console tail per mode.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n

OPTS = {"none": None, "kernel": ["--kernel-trace"], "sys": ["--sys-trace"]}


def main() -> None:
    s = n.spec()
    w = s["work"]
    out = {}
    for m, o in OPTS.items():
        p = [] if o is None else [s["rocprofv3"], *o, "-d", f"{w}/t_{m}", "-o", "run", "--"]
        rc = n.run([*p, s["bin"], "20", "50", "0", "blocking"], f"{w}/{m}.log", 300)
        text = n.read(f"{w}/{m}.log")
        lines = [x for x in text.splitlines() if x.startswith("EVWAIT")]
        ln = lines[-1] if lines else ""
        out[m] = {
            "cpu": n.field(ln, "cpu_pct") or None,
            "thread": n.field(ln, "wait_thread_cpu_pct") or None,
            "line": ln[:200],
            "rc": rc,
            "tail": text[-2000:],
        }
        n.log(f"mode={m} rc={rc} cpu={out[m]['cpu']} thread={out[m]['thread']}")
        n.drop(f"{w}/t_{m}")
    n.emit(out)


if __name__ == "__main__":
    main()
