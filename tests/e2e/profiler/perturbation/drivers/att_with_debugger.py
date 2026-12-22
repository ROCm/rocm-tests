# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Thread trace with a debugger attached (node side). Spec: bin (attach_target), se_mask.

`attach_target 40 50` runs under rocprofv3 --att with every shader engine traced; once it prints STEP, rocgdb attaches
as root (60 s limit) and runs `info agents`. Result: rocgdb's exit code and output, the target's exit code, the number
of thread-trace files written, the target's console tail.
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n


def main() -> None:
    s = n.spec()
    w = s["work"]
    d = f"{w}/t"
    n.drop(d)
    p = n.start(
        [
            s["rocprofv3"],
            "--att",
            "--att-shader-engine-mask",
            s["se_mask"],
            "-d",
            d,
            "-o",
            "run",
            "--",
            s["bin"],
            "40",
            "50",
        ],
        f"{w}/target.log",
    )
    n.wait_for(f"{w}/target.log", r"^STEP", 60, p)
    time.sleep(2)
    kids = n.children(p.pid)
    a = kids[0] if kids else p.pid
    cmd, env = n.as_root(["timeout", "60", "rocgdb", "-p", str(a), "-batch", "-ex", "info agents"])
    grc = n.run(cmd, f"{w}/gdb.log", 120, env=env)
    rc = n.wait(p, 600)
    att = [f for f in n.Path(d).rglob("*.att")] if n.Path(d).exists() else []
    out = {
        "gdb_rc": grc,
        "target_rc": rc,
        "att_files": len(att),
        "gdb": n.read(f"{w}/gdb.log")[-6000:],
        "target_tail": n.read(f"{w}/target.log")[-2000:],
    }
    n.log(f"gdb_rc={grc} target_rc={rc} att_files={len(att)}")
    n.drop(d)
    n.emit(out)


if __name__ == "__main__":
    main()
