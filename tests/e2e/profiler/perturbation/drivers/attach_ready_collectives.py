# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Attach-ready all-reduce over every given GPU, nobody attached (node side). Spec: arp (all_reduce_perf), ngpus.

`all_reduce_perf -b 8 -e 256M -f 2 -g <ngpus>` 10 times with ROCP_TOOL_ATTACH=1 and 5 times without (control), 300 s
each. Result: runs whose output reports a GPU memory access fault, per kind.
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
    out = {"ready": 0, "plain": 0, "ready_rc": [], "plain_rc": []}
    for kind, env, runs in (("ready", {"ROCP_TOOL_ATTACH": "1"}, 10), ("plain", {}, 5)):
        for r in range(1, runs + 1):
            lg = f"{w}/{kind}{r}.log"
            rc = n.run([s["arp"], "-b", "8", "-e", "256M", "-f", "2", "-g", g], lg, 300, env=env)
            out[f"{kind}_rc"].append(rc)
            out[kind] += int(bool(FAULT.search(n.read(lg))))
            n.log(f"{kind} {r}: rc={rc} faults_so_far={out[kind]}")
    n.emit(out)


if __name__ == "__main__":
    main()
