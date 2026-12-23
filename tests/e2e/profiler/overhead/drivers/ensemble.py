#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run one job per GPU concurrently and time each (an ensemble of independent single-GPU jobs).

  ensemble.py <log prefix> <gpu,gpu,...> <timeout s> -- cmd...

Job i runs with ROCR_VISIBLE_DEVICES=<gpu i>; every "{job}" in cmd becomes "job<gpu>"; its output goes to
<log prefix>_<gpu>.log. Each job has its own process group, killed at the timeout. Prints one JSON line:
{"walls": {gpu: seconds}, "median_s": <lower middle wall>, "rc": {gpu: exit code (negative: signal)},
"killed": [gpus whose job was killed at the timeout]}.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time


def main(argv: list[str]) -> int:
    i = argv.index("--")
    prefix, gpus, timeout = argv[1], [g for g in argv[2].split(",") if g], float(argv[3])
    cmd = argv[i + 1 :]
    procs = {}
    for g in gpus:
        env = dict(os.environ, ROCR_VISIBLE_DEVICES=g)
        argv_g = [a.replace("{job}", f"job{g}") for a in cmd]
        with open(f"{prefix}_{g}.log", "w") as log:
            procs[g] = (time.monotonic(), subprocess.Popen(argv_g, stdout=log, stderr=subprocess.STDOUT, env=env,
                                                           start_new_session=True))  # fmt: skip
    walls, rcs, killed = {}, {}, []
    pending = dict(procs)
    while pending:
        for g, (t0, p) in list(pending.items()):
            rc = p.poll()
            if rc is None and time.monotonic() - t0 > timeout:
                os.killpg(p.pid, signal.SIGKILL)
                rc = p.wait()
                killed.append(g)
            if rc is not None:
                walls[g], rcs[g] = round(time.monotonic() - t0, 3), rc
                del pending[g]
        time.sleep(0.05)
    v = sorted(walls.values())
    med = v[(len(v) + 1) // 2 - 1] if v else None
    print(json.dumps({"walls": walls, "median_s": med, "rc": rcs, "killed": killed}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
