# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""PC sampling and --pmc in one process (node side; risky: the SDK keeps them apart because counter collection
re-enables clock gating, which can hang the GPU while PC sampling runs). Spec: bin (pmc_fixed), gpu.

`pmc_fixed a 2000 20000` under rocprofv3 --pmc SQ_WAVES with host-trap PC sampling, watched (no output for 120 s =
hung; 900 s limit). Result: exit code, hung, new GPU fault lines in the kernel log (or not_checked), the SQ_WAVES
summary, the first console line that mentions a conflict, whether the program finished (its DONE line), the console
tail.
"""

from __future__ import annotations

import os
import re
import sys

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


def main() -> None:
    s = n.spec()
    w = s["work"]
    kl = n.klog_readable()
    mark = n.kmark() if kl else 0.0
    d = f"{w}/t"
    rc, hung = n.run_watch(
        [
            s["rocprofv3"],
            "--pmc",
            "SQ_WAVES",
            *PCS,
            "-f",
            "csv",
            "-d",
            d,
            "-o",
            "run",
            "--",
            s["bin"],
            "a",
            "2000",
            "20000",
        ],
        f"{w}/run.log",
        120,
        900,
    )
    faults = n.new_gpu_faults(mark, n.gpu_bdf(s["gpu"])) if kl else None
    text = n.read(f"{w}/run.log")
    msg = next((x for x in text.splitlines() if re.search(r"cannot|not compatible|conflict", x, re.I)), "")[:120]
    out = {
        "rc": rc,
        "hung": hung,
        "faults": faults,
        "counter": n.counter(d, "SQ_WAVES", "fixed_waves<0>"),
        "msg": msg,
        "ran": bool(re.search(r"^DONE ", text, re.M)),
    }
    n.log(str(out))
    out["tail"] = text[-3000:]
    n.drop(d)
    n.emit(out)


if __name__ == "__main__":
    main()
