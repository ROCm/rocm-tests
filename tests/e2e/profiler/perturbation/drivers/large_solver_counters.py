# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Large dense solvers with counters on every given GPU (node side). Spec: bin (solver_big), gpus, n_lu, n_eig.

One `solver_big <n_lu> <n_eig>` process per GPU (ROCR_VISIBLE_DEVICES=<gpu>), all at once: unprofiled (7200 s limit),
then each under rocprofv3 --kernel-trace --pmc SQ_WAVES GRBM_GUI_ACTIVE --output-format csv with a limit of 4x the
unprofiled wall time + 600 s. Result per GPU: exit codes, SOLVER lines, dispatches in the kernel trace and those with a
row of every counter.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n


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
    t0 = time.monotonic()
    rcs = {g: n.wait(p, max(1.0, limit - (time.monotonic() - t0))) for g, p in pre.items()}
    return {"rcs": rcs, "wall_s": round(time.monotonic() - t0)}


def coverage(d: str) -> dict:
    kt = list(Path(d).rglob("*kernel_trace.csv"))
    cc = list(Path(d).rglob("*counter_collection.csv"))
    if not kt or not cc:
        return {"dispatches": 0, "covered": 0}
    disp = set()
    for f in kt:
        with open(f, newline="", errors="replace") as fh:
            disp |= {r["Dispatch_Id"] for r in csv.DictReader(fh)}
    per: dict = {}
    for f in cc:
        with open(f, newline="", errors="replace") as fh:
            for r in csv.DictReader(fh):
                per.setdefault(r["Counter_Name"], set()).add(r["Dispatch_Id"])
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
