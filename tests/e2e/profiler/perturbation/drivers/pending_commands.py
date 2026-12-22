# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""More than 256 pending commands on one queue (node side). Spec: bin (s07_pending).

`s07_pending 20000` queues 20,000 kernels before synchronizing, under --sys-trace, --hip-runtime-trace --kernel-trace,
and --kernel-trace with ROCPROFILER_QUEUE_INTERPOSITION=0 (the forced queue-replacement path), 300 s each. Result per
mode: exit code, kernel records, unreadable trace files, the program's S07 line, the console tail of a failed run.
"""

from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n

MODES = {
    "sys": ({}, ["--sys-trace"]),
    "hip_runtime": ({}, ["--hip-runtime-trace", "--kernel-trace"]),
    "legacy": ({"ROCPROFILER_QUEUE_INTERPOSITION": "0"}, ["--kernel-trace"]),
}


def main() -> None:
    s = n.spec()
    w = s["work"]
    out = {}
    for m, (env, opts) in MODES.items():
        d = f"{w}/{m}"
        n.drop(d)
        rc = n.run(
            [s["rocprofv3"], *opts, "-f", "csv", "-d", d, "-o", "run", "--", s["bin"], "20000"],
            f"{w}/{m}.log",
            300,
            env=env,
        )
        rec = n.records(d).get("csv", {})
        k = rec.get("kernel", 0)
        out[m] = {
            "rc": rc,
            "kernels": k,
            "unreadable": rec.get("unreadable", 0),
            "line": n.first_line(f"{w}/{m}.log", r"^S07")[:160],
        }
        n.log(f"mode={m} {out[m]}")
        log = n.read(f"{w}/{m}.log") if rc != 0 else ""
        # where a failed run died (failure-handler signal and PC lines, stack frames), then its last 2,000 characters
        crash = [x for x in log.splitlines() if re.search(r"PC: @|\*\*\* SIG[A-Z]+ received|^\s*#\d+\s", x)]
        out[m]["tail"] = "\n".join([*(x[:300] for x in crash[:30]), log[-2000:]]) if rc != 0 else ""
        n.drop(d)
    n.emit(out)


if __name__ == "__main__":
    main()
