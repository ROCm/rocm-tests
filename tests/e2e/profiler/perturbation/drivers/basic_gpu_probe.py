# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Basic GPU work on the first GPU the case was given, before profiling (node side). Spec: bin (hip_mem_probe).

hip_mem_probe reads device properties and memory info and does device and host allocations with memset on device 0 (the
first visible GPU); run once as is and once with DEBUG_CLR_AQL_DEV_QUEUE=0 (300 s each). Result per run: exit code and
the number of calls that did not return success.
"""

from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n


def non_success(text: str) -> int:
    return sum(
        1
        for x in text.splitlines()
        if "=" in x and not re.search(r"hipSuccess|no error|name=|free=", x) and re.search(r"=hip|=[a-z ]*error", x)
    )


def main() -> None:
    s = n.spec()
    w = s["work"]
    out = {}
    for e, env in (("default", {}), ("devq0", {"DEBUG_CLR_AQL_DEV_QUEUE": "0"})):
        rc = n.run([s["bin"]], f"{w}/{e}.log", 300, env=env)
        out[e] = {"rc": rc, "errors": non_success(n.read(f"{w}/{e}.log"))}
        n.log(f"env={e} {out[e]}")
    out["visible"] = os.environ.get("ROCR_VISIBLE_DEVICES", "")
    n.emit(out)


if __name__ == "__main__":
    main()
