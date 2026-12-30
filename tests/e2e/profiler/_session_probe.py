# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Basic GPU work once per session, before the session's first profiler case with programs runs (no profiler).

hip_mem_probe reads device properties and memory info and does device and host allocations with memset on device 0, the
first GPU visible to the first case; it runs once as is and once with DEBUG_CLR_AQL_DEV_QUEUE=0. The result does not
depend on pytest's order (-k, reruns, workers): it is always the node's state before any profiler case of the session
ran. A probe that fails makes every later case of the session INFRA_ERROR (the node cannot run basic GPU work, so no
profiler result can be judged); rpo_57 reports it as its verdict.
"""

from __future__ import annotations

import re

RUNS = (("default", {}), ("devq0", {"DEBUG_CLR_AQL_DEV_QUEUE": "0"}))


def non_success(text: str) -> int:
    """Calls hip_mem_probe printed with a result other than success."""
    return sum(
        1
        for x in text.splitlines()
        if "=" in x and not re.search(r"hipSuccess|no error|name=|free=", x) and re.search(r"=hip|=[a-z ]*error", x)
    )


def failed(res: dict) -> list[str]:
    """The probe runs that did not exit 0 with every call successful."""
    return [e for e, _ in RUNS if not ((res.get(e) or {}).get("rc") == 0 and (res.get(e) or {}).get("errors") == 0)]


def probe(node, exe: str, cwd: str, first_case: str) -> dict:
    """Run hip_mem_probe twice on the node (300 s each); {default, devq0: {rc, errors}, first_case, gpus}."""
    out: dict = {"first_case": first_case}
    for e, env in RUNS:
        r = node.run([exe], cwd=cwd, timeout=300, env=env, label=f"session_probe_{e}")
        out[e] = {"rc": r.rc, "errors": non_success(r.output)}
    out["gpus"] = node.sh("printenv ROCR_VISIBLE_DEVICES").stdout.strip() or "all visible"
    return out
