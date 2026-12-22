# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Attach-ready all-reduce over every given GPU, nobody attached (node side). Spec: arp (all_reduce_perf), ngpus,
ready_runs (40), plain_runs (10).

`all_reduce_perf -b 8 -e 256M -f 2 -g <ngpus>` ready_runs times with ROCP_TOOL_ATTACH=1 and plain_runs times without
(control), interleaved, 300 s each. Result: runs whose output reports a GPU memory access fault, per kind; every exit
code; the console tail of each failed run.
"""

from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n

FAULT = re.compile(r"memory access fault", re.I)


def main() -> None:
    s = n.spec()
    w, g = s["work"], str(s["ngpus"])
    nr, np_ = int(s.get("ready_runs", 40)), int(s.get("plain_runs", 10))
    out = {"ready": 0, "plain": 0, "ready_rc": [], "plain_rc": [], "ready_runs": nr, "plain_runs": np_, "tails": {}}
    # interleaved: one plain run after every few attach-ready runs, so node drift hits both kinds
    order = [("ready", i) for i in range(1, nr + 1)]
    step = max(1, nr // max(1, np_))
    for j in range(np_):
        order.insert(min(len(order), (j + 1) * step + j), ("plain", j + 1))
    for kind, r in order:
        env = {"ROCP_TOOL_ATTACH": "1"} if kind == "ready" else {}
        lg = f"{w}/{kind}{r}.log"
        rc = n.run([s["arp"], "-b", "8", "-e", "256M", "-f", "2", "-g", g], lg, 300, env=env)
        out[f"{kind}_rc"].append(rc)
        text = n.read(lg)
        out[kind] += int(bool(FAULT.search(text)))
        if rc != 0:
            out["tails"][f"{kind}{r}"] = text[-1500:]
        n.log(f"{kind} {r}: rc={rc} faults_so_far={out[kind]}")
    n.emit(out)


if __name__ == "__main__":
    main()
