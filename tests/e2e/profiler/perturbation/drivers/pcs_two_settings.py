# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Two processes PC-sampling with different settings (node side). Spec: bin (opt_app), gpus (first: the GPU under
test; second, when given: the other GPU).

Part `same`: process A samples the GPU under test (host trap, 1 ms) during `opt_app many 1000000`; 4 s later process B
samples the same GPU at 10 ms during `opt_app long` (300 s limit). Part `other`: the same with B on the second GPU (A
sees only the first GPU, B only the second). Result per part: exit codes, PC samples written by each, whether the runs
overlapped, B's first console line about a conflict or configuration, unreadable sample files, whether B's program
ran (its EXPECT line), both console tails, opt_app HIPFAIL checks.
"""

from __future__ import annotations

import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n

P1 = ["--pc-sampling-beta-enabled", "--pc-sampling-unit", "time", "--pc-sampling-method", "host_trap"]
MSG = re.compile(r"exist|conflict|already|busy|in use|active session|configuration", re.I)


def pair(s: dict, tag: str, g1: str, gb: str) -> dict:
    w = s["work"]
    da, db = f"{w}/{tag}_a", f"{w}/{tag}_b"
    n.drop(da, db)
    a = n.start(
        [
            s["rocprofv3"],
            *P1,
            "--pc-sampling-interval",
            "1000",
            "-f",
            "csv",
            "-d",
            da,
            "-o",
            "run",
            "--",
            s["bin"],
            "many",
            "1000000",
        ],
        f"{w}/{tag}_a.log",
        env={"ROCR_VISIBLE_DEVICES": g1},
    )
    time.sleep(4)
    if a.poll() is not None:
        n.wait(a, 10)
        return {"first_ended_early": True}
    rb = n.run(
        [
            s["rocprofv3"],
            *P1,
            "--pc-sampling-interval",
            "10000",
            "-f",
            "csv",
            "-d",
            db,
            "-o",
            "run",
            "--",
            s["bin"],
            "long",
        ],
        f"{w}/{tag}_b.log",
        300,
        env={"ROCR_VISIBLE_DEVICES": gb},
    )
    ov = a.poll() is None
    ra = n.wait(a, 3600)
    checks = [
        n.opt_app_check(f"{w}/{tag}_a.log", f"{tag}_a", s["bin"], ["many", "1000000"]),
        n.opt_app_check(f"{w}/{tag}_b.log", f"{tag}_b", s["bin"], ["long"]),
    ]
    btext = n.read(f"{w}/{tag}_b.log")
    msg = next((x for x in btext.splitlines() if MSG.search(x)), "")[:140].replace(" ", "_")
    reca, recb = n.records(da).get("csv", {}), n.records(db).get("csv", {})
    res = {
        "ra": ra,
        "rb": rb,
        "overlapped": ov,
        "opt_app": checks,
        "msg": msg,
        "sa": reca.get("pc_sample", 0),
        "sb": recb.get("pc_sample", 0),
        "sa_unreadable": reca.get("unreadable", 0),
        "sb_unreadable": recb.get("unreadable", 0),
        "b_ran": "EXPECT " in btext,
    }
    n.log(f"{tag}: {res}")
    res["a_tail"] = n.read(f"{w}/{tag}_a.log")[-2000:]
    res["b_tail"] = btext[-2000:]
    n.drop(da, db)
    return res


def main() -> None:
    s = n.spec()
    g = s["gpus"]
    out = {"same": pair(s, "same", g[0], g[0])}
    same = out["same"]
    same_ok = same.get("overlapped") and same.get("ra") == 0 and same.get("sa") and not any(same.get("opt_app", []))
    if len(g) > 1 and g[1] != g[0] and same_ok:  # the other-GPU part runs only after a same-GPU part that can be judged
        out["other"] = pair(s, "other", g[0], g[1])
    n.emit(out)


if __name__ == "__main__":
    main()
