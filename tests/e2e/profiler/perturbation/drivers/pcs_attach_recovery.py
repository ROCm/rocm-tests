# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Application speed after PC sampling stops (node side). Spec: bin (attach_target), cycles (10).

An attach-ready target (ROCP_TOOL_ATTACH=1) runs steps of 200 kernels and prints one STEP line with its time per step.
After 20 steps (baseline: median of the last 20), rocprofv3 attaches as root with host-trap PC sampling for 5 s and
detaches, `cycles` times; after each detach the median of the first 5 steps that started after it is taken (the step
in flight at the detach is left out). Result: baseline, per cycle the capture's exit code and console tail, the
samples written, unreadable sample files, the step time after, whether the target died.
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


STEP = r"^STEP.* ms=([0-9.]+)"


def steps(log_path: str) -> list[float]:
    return [float(m) for m in re.findall(STEP, n.read(log_path), re.M)]


def step_ms(log_path: str, last: int):
    return n.median(steps(log_path)[-last:])


def after_detach(log_path: str, at_detach: int, proc, want: int = 5, limit: float = 60.0):
    """Median of the first `want` steps that started after the detach: the steps printed after line `at_detach`
    without the one in flight at the detach (None when the target printed fewer within `limit` s)."""
    n.wait_for(log_path, STEP, limit, proc, count=at_detach + 1 + want)
    v = steps(log_path)[at_detach + 1 : at_detach + 1 + want]
    return n.median(v) if len(v) >= want else None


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
        at_detach = len(steps(lg))
        time.sleep(3)
        n.chown_back(d)
        rec = n.records(d).get("csv", {})
        c = {
            "rc": rc,
            "samples": rec.get("pc_sample", 0),
            "unreadable": rec.get("unreadable", 0),
            "after": after_detach(lg, at_detach, t),
            "alive": t.poll() is None,
        }
        n.log(f"cycle={i} {c} (before={out['base']})")
        c["tail"] = n.read(f"{w}/c{i}.log")[-2000:]
        out["cycles"].append(c)
        n.drop(d)
        if not c["alive"]:
            break
    n.wait(t, 1)
    n.emit(out)


if __name__ == "__main__":
    main()
