# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""torch.profiler and queue priority.

A PyTorch process with a high-priority stream; KFD debugfs mqds is read with torch.profiler inactive and active; each
queue's pipe and queue priority come from the gfx9 MQD. Oracle: the high-priority stream shows up as a queue with a
raised pipe priority (2 = high, 1 = normal in KFD), and queue count and priorities are the same with torch.profiler
active (it must not move the process to the queue-replacement path). Needs root or passwordless sudo and host pids
(bare metal or a container sharing the host pid namespace with debugfs mounted).
"""

from __future__ import annotations

from tests.common.profiler.priv import require_root_or_sudo
from tests.common.profiler.verdict import INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import drive, no_result, torch_precondition


def judge(res: dict) -> Verdict:
    a, b = res.get("off", ""), res.get("on", "")
    if a.startswith("queues=0"):
        return Verdict(
            UNSUPPORTED,
            reason="the process's queues are not in KFD debugfs mqds (needs host pids: bare "
            "metal or a container sharing the host pid namespace)",
        )
    ev = {"off": a, "on": b}
    if a.endswith("raised=0"):
        return Verdict(INFRA_ERROR, reason="no raised-priority queue without the profiler", evidence=ev)
    if a == b:
        return Verdict(PASS, evidence=ev)
    return Verdict.from_findings(
        [Finding("tprof", "queues_or_priorities_change_under_torch.profiler", f"{a} -> {b}")], evidence=ev
    )


def run(ctx: CaseContext) -> Verdict:
    v = torch_precondition(ctx)
    if v:
        return v
    require_root_or_sudo(ctx.facts(), "reads KFD debugfs mqds")
    res, tail = drive(ctx, "tprof_queue_priority.py", {"python": ctx.torch_python}, timeout=900)
    if res is None:
        return no_result("tprof_queue_priority.py", tail)
    return judge(res)
