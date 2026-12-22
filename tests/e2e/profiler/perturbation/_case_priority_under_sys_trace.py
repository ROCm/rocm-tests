# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Queue priority of a high-priority HIP stream under --sys-trace.

prio_stream keeps a high- and a low-priority stream busy (DEBUG_HIP_IGNORE_STREAM_PRIORITY=0, so HIP applies stream
priority); while it runs, its queues are read from KFD debugfs mqds (gfx9 MQD: pipe and queue priority per queue). It
runs without a profiler and under --sys-trace, which uses rocprofv3's queue-replacement path. Oracle: without a profiler
at least one queue has the raised pipe priority (else the case cannot judge: INFRA_ERROR); under --sys-trace the
program runs, exits 0 and still has a raised-priority queue. A run under --sys-trace whose queues all lost the raised
priority, with rocprofv3's queue-replacement warning printed, is the known loss of queue properties on that path; lost
priority without the warning, a crash or a run that never got ready is new. The queue counts are reported. CDNA (gfx9
MQD layout) only; needs root or passwordless sudo (debugfs) and host pids (bare metal or a container sharing the host
pid namespace).
"""

from __future__ import annotations

import re

from tests.common.profiler.priv import require_root_or_sudo
from tests.common.profiler.verdict import BLOCKED, INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import checked, drive, no_result, run_exits

KEY = "queue_replacement_queue_properties"


def _q(mqds: str) -> tuple[int, int]:
    m = re.match(r"queues=(\d+) .*raised=(\d+)", mqds or "")
    return (int(m.group(1)), int(m.group(2))) if m else (-1, -1)


def judge(res: dict) -> Verdict:
    a, b = res.get("bare") or {}, res.get("sys") or {}
    _, infra = run_exits([{"rc": a.get("rc"), "profiled": False, "where": "bare", "text": a.get("tail", "")}])
    if infra:
        return infra
    if not a.get("ready"):
        return Verdict(INFRA_ERROR, reason=f"prio_stream did not get ready without a profiler:\n{a.get('tail', '')}")
    if "unreadable" in (a.get("mqds"), b.get("mqds")):
        return Verdict(BLOCKED, reason="KFD debugfs mqds not readable")
    qa, ra = _q(a.get("mqds", ""))
    ev = {
        "bare": a.get("mqds"),
        "sys_trace": b.get("mqds"),
        "priority_line": a.get("priority_line"),
        "queue_replacement_warnings": res.get("warnings"),
    }
    if qa == 0:
        return Verdict(
            UNSUPPORTED,
            reason="the program's queues are not in KFD debugfs mqds (needs host pids: bare metal or a container "
            "sharing the host pid namespace)",
            evidence=ev,
        )
    if ra < 1:
        return Verdict(INFRA_ERROR, reason="no raised-priority queue without a profiler", evidence=ev)
    f, _ = run_exits([{"rc": b.get("rc"), "profiled": True, "where": "sys", "text": b.get("tail", "")}])
    reported = []
    if not b.get("ready"):
        f.append(Finding("sys", "did_not_get_ready_under_sys_trace", f"rc {b.get('rc')}"))
    else:
        qb, rb = _q(b.get("mqds", ""))
        if qb != qa:
            reported.append(f"queue count {qa} without a profiler, {qb} under --sys-trace")
        if rb < 1:
            warned = (res.get("warnings") or 0) > 0
            f.append(
                Finding(
                    "sys",
                    (
                        "queue_priority_lost_under_sys_trace"
                        if warned
                        else "queue_priority_lost_under_sys_trace_without_a_queue_replacement_warning"
                    ),
                    f"{a.get('mqds')} -> {b.get('mqds')}",
                    KEY if warned else None,
                )
            )
    if not f:
        return Verdict(PASS, reported=reported, evidence=ev)
    return Verdict.from_findings(f, reported=reported, evidence=ev)


def run(ctx: CaseContext) -> Verdict:
    hw = ctx.hw()
    if hw.get("family") != "cdna":
        return Verdict(UNSUPPORTED, reason=f"needs a CDNA GPU (gfx9 MQD dword layout), not {hw.get('gfx')}")
    require_root_or_sudo(ctx.facts(), "reads KFD debugfs mqds")
    res, tail = drive(ctx, "priority_under_sys_trace.py", {"bin": ctx.binaries["prio_stream"]}, timeout=900)
    if res is None:
        return no_result("priority_under_sys_trace.py", tail)
    return checked(judge(res), KEY)
