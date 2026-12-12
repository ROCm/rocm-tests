# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Application speed after PC sampling stops (node side). Spec: bin (attach_target), cycles (10).

An attach-ready target (ROCP_TOOL_ATTACH=1) runs steps of 200 kernels and prints one STEP line with its time per step.
After 20 steps (baseline: median of the last 20), rocprofv3 attaches as root with host-trap PC sampling for 5 s and
detaches, `cycles` times; 3 s after each detach the median of the last 5 steps is taken. Result: baseline, per cycle
the samples written and the step time after, whether the target died.
"""

from __future__ import annotations

import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n

PCS = [
    "--pc-sampling-beta-enabled",
    "--pc-sampling-unit",
    "time",
    "--pc-sampling-method",
    "host_trap",
    "--pc-sampling-interval",
    "1000",
]


def step_ms(log_path: str, last: int):
    v = [float(m) for m in re.findall(r"^STEP.* ms=([0-9.]+)", n.read(log_path), re.M)][-last:]
    return n.median(v)


def main() -> None:
    s = n.spec()
    w = s["work"]
    lg = f"{w}/target.log"
    t = n.start([s["bin"], "200", "200"], lg, env={"ROCP_TOOL_ATTACH": "1"})
    time.sleep(8)
    n.wait_for(lg, r"^STEP", 60, t, count=20)
    out = {"base": step_ms(lg, 20), "cycles": []}
    if out["base"] is None:
        n.wait(t, 1)
        n.emit(out)
        return
    for i in range(1, int(s.get("cycles", 10)) + 1):
        d = f"{w}/c{i}"
        cmd, env = n.as_root(
            [
                "timeout",
                "120",
                s["rocprofv3"],
                "--attach",
                str(t.pid),
                "--attach-duration-msec",
                "5000",
                *PCS,
                "-f",
                "csv",
                "-d",
                d,
                "-o",
                "run",
            ]
        )
        rc = n.run(cmd, f"{w}/c{i}.log", 180, env=env)
        time.sleep(3)
        n.chown_back(d)
        c = {
            "rc": rc,
            "samples": n.records(d).get("csv", {}).get("pc_sample", 0),
            "after": step_ms(lg, 5),
            "alive": t.poll() is None,
        }
        out["cycles"].append(c)
        n.log(f"cycle={i} {c} (before={out['base']})")
        n.drop(d)
        if not c["alive"]:
            break
    n.wait(t, 1)
    n.emit(out)


if __name__ == "__main__":
    main()
