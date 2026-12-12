# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Stopping PC sampling while queues are being preempted (node side). Spec: bin (opt_app), gpu, runs (20), seed.

Per run: two neighbours (`opt_app conc`, GPU_MAX_HW_QUEUES=64) oversubscribe the hardware queues; a process under
host-trap PC sampling (100 us) runs `opt_app many 3000000` and gets SIGTERM at a random point 1-4 s in; it must exit
within 60 s (else hung, killed). Result: hangs, new GPU fault lines in the kernel log since the start (or None when the
log is not readable), opt_app checks of each run.
"""

from __future__ import annotations

import os
import random
import signal
import subprocess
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
    "100",
]


def main() -> None:
    s = n.spec()
    w = s["work"]
    rnd = random.Random(s.get("seed"))  # nosec B311 - stop points, not security
    kl = n.klog_readable()
    mark = n.kmark() if kl else 0.0
    out = {"hangs": 0, "runs": int(s.get("runs", 20)), "opt_app": []}
    for r in range(1, out["runs"] + 1):
        nb = [n.start([s["bin"], "conc"], f"{w}/n{i}_{r}.log", env={"GPU_MAX_HW_QUEUES": "64"}) for i in (1, 2)]
        p = n.start(
            [s["rocprofv3"], *PCS, "-d", f"{w}/r{r}", "-o", "run", "--", s["bin"], "many", "3000000"], f"{w}/r{r}.log"
        )
        time.sleep(round(1 + 3 * rnd.random(), 1))
        kids = n.children(p.pid)
        n.signal_pid(kids[0] if kids else p.pid, signal.SIGTERM)
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            out["hangs"] += 1
        n.wait(p, 5)
        for q in nb:
            n.signal_pid(q.pid, signal.SIGTERM)
            n.wait(q, 60)
        n.drop(f"{w}/r{r}")
        out["opt_app"] += [
            n.opt_app_check(f"{w}/n1_{r}.log", f"n1_{r}"),
            n.opt_app_check(f"{w}/n2_{r}.log", f"n2_{r}"),
            n.opt_app_check(f"{w}/r{r}.log", f"r{r}", s["bin"], ["many", "3000000"]),
        ]
        n.log(f"run={r} hangs={out['hangs']}")
    out["faults"] = n.new_gpu_faults(mark, n.gpu_bdf(s["gpu"])) if kl else None
    n.emit(out)


if __name__ == "__main__":
    main()
