# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Stopping a profiled run with SIGTERM, SIGINT and SIGKILL (node side). Spec: bin (opt_app).

`rocprofv3 --kernel-trace -f csv -- opt_app many 50000000` gets the signal 3 s after the process holds the GPU (its KFD
entry appears; rocprofv3 execs the application, so the pid is the same; a child is signalled instead when there is
one). Result per signal: exit code, whether it failed to exit within 60 s (then killed), kernel records written,
unreadable trace files, the console tail, and the opt_app HIPFAIL check.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n


def main() -> None:
    s = n.spec()
    w = s["work"]
    out = {"signals": {}, "opt_app": []}
    for name in ("TERM", "INT", "KILL"):
        d, lg = f"{w}/{name}", f"{w}/{name}.log"
        n.drop(d)
        p = n.start(
            [s["rocprofv3"], "--kernel-trace", "-f", "csv", "-d", d, "-o", "run", "--", s["bin"], "many", "50000000"],
            lg,
        )
        for _ in range(300):
            if (n.KFD_PROC / str(p.pid)).exists() or p.poll() is not None:
                break
            time.sleep(0.1)
        time.sleep(3)
        kids = n.children(p.pid)
        target = kids[0] if kids else p.pid
        n.signal_pid(target, getattr(signal, f"SIG{name}"))
        hung = False
        try:
            rc = p.wait(timeout=60)
            rc = 128 - rc if rc < 0 else rc
        except subprocess.TimeoutExpired:
            hung = True
            n.signal_pid(p.pid, signal.SIGKILL)
            for k in kids:
                n.signal_pid(k, signal.SIGKILL)
            rc = n.wait(p, 60)
        out["opt_app"].append(n.opt_app_check(lg, name, s["bin"], ["many", "100000"]))
        rec = n.records(d).get("csv", {})
        k = rec.get("kernel", 0)
        out["signals"][name] = {
            "rc": rc,
            "hung": hung,
            "kernels": k,
            "unreadable": rec.get("unreadable", 0),
            "tail": n.read(lg)[-2000:],
        }
        n.log(f"signal={name} rc={rc} kernels_written={k} exit_hang={int(hung)}")
        n.drop(d)
    n.emit(out)


if __name__ == "__main__":
    main()
