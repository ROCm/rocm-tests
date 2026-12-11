# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Application speed after PC sampling stops.

An attach-ready target (ROCP_TOOL_ATTACH=1) runs steps of 200 kernels; rocprofv3 attaches with host-trap PC sampling
for 5 s and detaches, 10 times. Oracle: every capture writes samples, the target survives, and its step time after each
detach is within 10% of before the first attach. Needs root or passwordless sudo (attach under ptrace_scope=1).
"""

from __future__ import annotations

from tests.common.profiler.priv import require_root_or_sudo
from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import drive, need_feature, no_result


def judge(res: dict) -> Verdict:
    base = res.get("base")
    if base is None:
        return Verdict(INFRA_ERROR, reason="the target printed no STEP lines")
    bad = []
    for i, c in enumerate(res.get("cycles", []), 1):
        if not (c.get("samples") or 0) > 0:
            bad.append(Finding(f"c{i}", "no_samples", f"capture {i}: no PC samples (rc {c.get('rc')})"))
        if c.get("after") is None or c["after"] > 1.1 * base:
            bad.append(Finding(f"c{i}", "slow", f"step {c.get('after')} ms after detach vs {base} ms before"))
        if not c.get("alive"):
            bad.append(Finding(f"c{i}", "target_died", f"target ended during cycle {i}"))
            break
    return Verdict.from_findings(bad, evidence={"baseline_step_ms": base, "cycles": len(res.get("cycles", []))})


def run(ctx: CaseContext) -> Verdict:
    v = need_feature(ctx, "pcs_host_trap")
    if v:
        return v
    require_root_or_sudo(ctx.facts(), "rocprofv3 --attach under ptrace_scope=1")
    res, tail = drive(ctx, "pcs_attach_recovery.py", {"bin": ctx.binaries["attach_target"]}, timeout=1200)
    if res is None:
        return no_result("pcs_attach_recovery.py", tail)
    return judge(res)
