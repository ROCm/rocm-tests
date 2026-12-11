# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Stream create/destroy cycles under the queue-replacement path (node side). Spec: bin (stream_cycle_repro), runs.

`stream_cycle_repro 30 6000000 1 <destroy>` creates a stream, runs one kernel, polls for completion and destroys the
stream, 30 times (GPU_MAX_HW_QUEUES=64 unless set). Modes: none and kernel (2 runs each, controls), sys and
hip_runtime (`runs` each), sys_keep (--sys-trace with every stream kept alive, 2 runs). A run counts as hung when its
output stops for 60 s (600 s limit); the hung process tree's thread stacks are saved with gdb first (needs gdb and root
or passwordless sudo) and classified. Result per run: mode, exit code, hung, DONE printed, stack class and detail;
and whether gdb is installed.
"""

from __future__ import annotations

import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n

OPTS = {
    "none": None,
    "kernel": ["--kernel-trace"],
    "sys": ["--sys-trace"],
    "hip_runtime": ["--hip-runtime-trace"],
    "sys_keep": ["--sys-trace"],
}


def main() -> None:
    s = n.spec()
    w, runs = s["work"], int(s.get("runs", 20))
    env = {"GPU_MAX_HW_QUEUES": os.environ.get("GPU_MAX_HW_QUEUES", "64")}
    out = []
    for m, o in OPTS.items():
        count = runs if m in ("sys", "hip_runtime") else 2
        destroy = "0" if m == "sys_keep" else "1"
        for r in range(1, count + 1):
            pre = [] if o is None else [s["rocprofv3"], *o, "-d", f"{w}/t_{m}", "-o", "run", "--"]
            lg = f"{w}/{m}.{r}.log"
            rc, hung = n.run_watch([*pre, s["bin"], "30", "6000000", "1", destroy], lg, 60, 600, env=env, stacks=True)
            res = {"mode": m, "run": r, "rc": rc, "hung": hung, "done": bool(n.first_line(lg, r"^DONE"))}
            if hung:
                hs = n.hang_stacks(lg)
                res.update(stacks=hs["class"], detail=hs["detail"])
            last = [x for x in n.read(lg).splitlines() if x.startswith(("cycle", "DONE"))][-1:]
            n.log(f"mode={m} run={r} rc={rc} hung={int(hung)} {res.get('stacks', '')} last={last}")
            out.append(res)
            n.drop(f"{w}/t_{m}")
    n.emit({"runs": out, "gdb": bool(shutil.which("gdb"))})


if __name__ == "__main__":
    main()
