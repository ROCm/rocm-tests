# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Large dense solvers with counters on every given GPU (node side). Spec: bin (solver_big), gpus, n_lu, n_eig.

One `solver_big <n_lu> <n_eig>` process per GPU (ROCR_VISIBLE_DEVICES=<gpu>), all at once: unprofiled (7200 s limit),
then each under rocprofv3 --kernel-trace --pmc SQ_WAVES GRBM_GUI_ACTIVE --output-format csv with a limit of 4x the
unprofiled wall time + 600 s. While a phase runs, a heartbeat line every 300 s (a phase can take longer than the case's
no-output limit). Result per GPU: exit codes (console tail of a failed process), SOLVER lines, dispatches in the kernel
trace and those with a row of every counter, trace files that could not be read.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n

HEARTBEAT_S = 300


def phase(s: dict, mode: str, limit: float) -> dict:
    w = s["work"]
    pre = {}
    for g in s["gpus"]:
        p = (
            []
            if mode == "none"
            else [
                s["rocprofv3"],
                "--kernel-trace",
                "--pmc",
                "SQ_WAVES",
                "GRBM_GUI_ACTIVE",
                "--output-format",
                "csv",
                "-d",
                f"{w}/t/g{g}",
                "-o",
                "run",
                "--",
            ]
        )
        pre[g] = n.start(
            [*p, s["bin"], str(s["n_lu"]), str(s["n_eig"])], f"{w}/{mode}_g{g}.log", env={"ROCR_VISIBLE_DEVICES": g}
        )
    t0 = beat = time.monotonic()
    while any(p.poll() is None for p in pre.values()) and time.monotonic() - t0 < limit:
        time.sleep(10)
        if time.monotonic() - beat >= HEARTBEAT_S:  # a phase can run longer than the case's no-output limit
            beat = time.monotonic()
            left = sum(1 for p in pre.values() if p.poll() is None)
            n.log(f"{mode}: {left} of {len(pre)} solvers still running after {round(beat - t0)} s")
    wall = round(time.monotonic() - t0)
    rcs = {g: n.wait(p, max(1.0, limit - (time.monotonic() - t0))) for g, p in pre.items()}
    tails = {g: n.read(f"{w}/{mode}_g{g}.log")[-1500:] for g, rc in rcs.items() if rc != 0}
    return {"rcs": rcs, "wall_s": wall, "tails": tails}


def coverage(d: str) -> dict:
    kt = list(Path(d).rglob("*kernel_trace.csv"))
    cc = list(Path(d).rglob("*counter_collection.csv"))
    if not kt or not cc:
        return {"dispatches": 0, "covered": 0}
    disp = set()
    per: dict = {}
    bad = 0
    for f in kt:
        try:
            with open(f, newline="", errors="replace") as fh:
                disp |= {r["Dispatch_Id"] for r in csv.DictReader(fh)}
        except (OSError, csv.Error, KeyError):
            bad += 1
    for f in cc:
        try:
            with open(f, newline="", errors="replace") as fh:
                for r in csv.DictReader(fh):
                    per.setdefault(r["Counter_Name"], set()).add(r["Dispatch_Id"])
        except (OSError, csv.Error, KeyError):
            bad += 1
    if bad:
        return {"dispatches": len(disp), "covered": 0, "unreadable": bad}
    return {
        "dispatches": len(disp),
        "covered": min((len(disp & v) for v in per.values()), default=0),
        "rows_per_counter": {k: len(v) for k, v in per.items()},
    }


def main() -> None:
    s = n.spec()
    w = s["work"]
    n.drop(f"{w}/t")
    out = {"none": phase(s, "none", 7200)}
    n.log(f"unprofiled: {out['none']}")
    if any(rc != 0 for rc in out["none"]["rcs"].values()):
        n.emit(out)
        return
    out["pmc"] = phase(s, "pmc", out["none"]["wall_s"] * 4 + 600)
    n.log(f"counters on every rank: {out['pmc']}")
    out["gpus"] = {}
    for g in s["gpus"]:
        out["gpus"][g] = {
            "none": n.first_line(f"{w}/none_g{g}.log", r"^SOLVER"),
            "pmc": n.first_line(f"{w}/pmc_g{g}.log", r"^SOLVER"),
            **coverage(f"{w}/t/g{g}"),
        }
    n.drop(f"{w}/t")
    n.emit(out)


if __name__ == "__main__":
    main()
