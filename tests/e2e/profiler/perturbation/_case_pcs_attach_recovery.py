# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Application speed after PC sampling stops.

An attach-ready target (ROCP_TOOL_ATTACH=1) runs steps of 200 kernels; rocprofv3 attaches with host-trap PC sampling for
5 s and detaches, 10 times. Oracle: every capture exits 0 and writes readable samples, the target survives, and its step
time over the first 5 steps that started after each detach (the step in flight at the detach left out) is, as the median
over the cycles, within 10% of before the first attach, and within 25% in every cycle. Needs root or passwordless sudo
(attach under ptrace_scope=1).
"""

from __future__ import annotations

from tests.common.profiler.priv import require_root_or_sudo
from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import drive, median, need_feature, no_result, run_exits

LIMIT, WORST = 1.10, 1.25


def judge(res: dict) -> Verdict:
    base = res.get("base")
    if base is None:
        return Verdict(INFRA_ERROR, reason="the target printed no STEP lines")
    bad, after = [], []
    for i, c in enumerate(res.get("cycles", []), 1):
        if "rc" in c:
            bad += run_exits([{"rc": c["rc"], "profiled": True, "where": f"c{i}", "text": c.get("tail", "")}])[0]
        if c.get("unreadable"):
            bad.append(
                Finding(f"c{i}", "samples_unreadable", f"capture {i}: {c['unreadable']} files could not be read")
            )
        elif not (c.get("samples") or 0) > 0:
            bad.append(Finding(f"c{i}", "no_samples", f"capture {i}: no PC samples (rc {c.get('rc')})"))
        if not c.get("alive"):
            bad.append(Finding(f"c{i}", "target_died", f"target ended during cycle {i}"))
            break
        if c.get("after") is None:
            bad.append(Finding(f"c{i}", "no_steps_after_detach", f"capture {i}: fewer than 5 steps after the detach"))
        else:
            after.append(c["after"])
            if c["after"] > WORST * base:
                bad.append(Finding(f"c{i}", "slow", f"step {c['after']} ms after detach vs {base} ms before"))
    m = median(after)
    if m is not None and m > LIMIT * base:
        bad.append(Finding("cycles", "slow_after_detach", f"median over cycles {m} ms after detach vs {base} ms"))
    ev = {"baseline_step_ms": base, "cycles": len(res.get("cycles", [])), "median_after_ms": m}
    return Verdict.from_findings(bad, evidence=ev)


def run(ctx: CaseContext) -> Verdict:
    v = need_feature(ctx, "pcs_host_trap")
    if v:
        return v
    require_root_or_sudo(ctx.facts(), "rocprofv3 --attach under ptrace_scope=1")
    res, tail = drive(ctx, "pcs_attach_recovery.py", {"bin": ctx.binaries["attach_target"]}, timeout=1200)
    if res is None:
        return no_result("pcs_attach_recovery.py", tail)
    return judge(res)
