# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Per-dispatch counters under queue oversubscription (node side). Spec: pmc_fixed, opt_app.

Two neighbour loops rerun `opt_app conc` (4 streams) with GPU_MAX_HW_QUEUES=64 until the measurement ends; 2 s after
they start, `pmc_fixed a 3000 20000` runs under rocprofv3 --pmc SQ_WAVES SQ_WAVES_SAVED SQ_WAVES_RESTORED -f csv
(900 s limit). Result: exit code, whether the program printed DONE, the neighbours' opt_app HIPFAIL checks, and per
dispatch: the count, the most common SQ_WAVES (solo value), dispatches off it and those among them without restored
waves (with their counter values).
"""

from __future__ import annotations

import collections
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n


def neighbour(prog: str, log_path: str, stop: threading.Event) -> None:
    while not stop.is_set():
        n.run([prog, "conc"], log_path, 900, env={"GPU_MAX_HW_QUEUES": "64"}, append=True)


def analyse(d: str) -> dict:
    by = collections.defaultdict(dict)
    for (_f, disp), vals in n.per_dispatch(d, ("SQ_WAVES", "SQ_WAVES_SAVED", "SQ_WAVES_RESTORED")).items():
        by[disp].update(vals)
    w = [v["SQ_WAVES"] for v in by.values() if "SQ_WAVES" in v]
    if not w:
        return {"dispatches": 0}
    mode = collections.Counter(w).most_common(1)[0][0]
    off = [v for v in by.values() if v.get("SQ_WAVES") != mode]
    un = [v for v in off if v.get("SQ_WAVES_RESTORED", 0) == 0]
    return {
        "dispatches": len(by),
        "solo_value": mode,
        "off_value": len(off),
        "unexplained": len(un),
        "unexplained_values": un,
    }


def main() -> None:
    s = n.spec()
    w = s["work"]
    stop = threading.Event()
    th = [threading.Thread(target=neighbour, args=(s["opt_app"], f"{w}/neighbour{i}.log", stop)) for i in (1, 2)]
    for t in th:
        t.start()
    time.sleep(2)
    d = f"{w}/t"
    n.drop(d)
    rc = n.run(
        [
            s["rocprofv3"],
            "--pmc",
            "SQ_WAVES",
            "SQ_WAVES_SAVED",
            "SQ_WAVES_RESTORED",
            "-f",
            "csv",
            "-d",
            d,
            "-o",
            "run",
            "--",
            s["pmc_fixed"],
            "a",
            "3000",
            "20000",
        ],
        f"{w}/run.log",
        900,
    )
    stop.set()
    for t in th:
        t.join()
    out = {
        "rc": rc,
        "done": bool(n.first_line(f"{w}/run.log", r"^DONE")),
        "opt_app": [n.opt_app_check(f"{w}/neighbour{i}.log", f"neighbour{i}") for i in (1, 2)],
        **analyse(d),
    }
    n.log(str(out))
    n.drop(d)
    n.emit(out)


if __name__ == "__main__":
    main()
