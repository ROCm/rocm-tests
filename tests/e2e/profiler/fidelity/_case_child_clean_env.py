# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A child started with a cleaned environment under rocprofv3.

mp_children exec_noenv starts 2 children with only PATH, LD_LIBRARY_PATH, ROCR_VISIBLE_DEVICES and platform settings
(no profiler variables). The documented behaviour is that such a child is not profiled. Control without the profiler:
both children must exit 0 (else INFRA_ERROR). Oracle under --kernel-trace with per-process output: children run (at
least one exits 0) and none of them has a trace, as documented.
"""

from __future__ import annotations

from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._case_child_processes import children
from tests.e2e.profiler.fidelity._util import by_pid


def judge(kids: list[tuple[str, int]], per_pid: dict) -> tuple[int, int]:
    """(children that exited 0, of those the ones with child_kernel records)."""
    ok = [p for p, s in kids if s == 0]
    return len(ok), len([p for p in ok if per_pid.get(p, {}).get("child_kernel", 0) > 0])


def run(ctx: CaseContext) -> Verdict:
    exe = ctx.binaries["mp_children"]
    ctl = ctx.run([exe, "exec_noenv"], cwd=ctx.work, timeout=120, label="control")
    n_ok = sum(1 for _p, s in children(ctl.output) if s == 0)
    if n_ok != 2:
        return Verdict(INFRA_ERROR, reason=f"scrubbed children fail without the profiler ({n_ok} of 2 exit 0)")
    d = ctx.path("t")
    rr = ctx.run(
        [ctx.rocprofv3, "--kernel-trace", "-f", "csv", "-d", f"{d}/%pid%", "--", exe, "exec_noenv"],
        cwd=ctx.work,
        timeout=120,
        label="run",
    )
    ok, tr = judge(children(rr.output), by_pid(ctx, d, "child_kernel"))
    ctx.rm(d)
    ctx.log(f"children_exit0={ok} children_traced={tr}")
    ev = {"children": ok, "traced": tr}
    if ok > 0 and tr == 0:
        return Verdict.from_findings([], evidence={**ev, "behaviour": "not_profiled_as_documented"})
    return Verdict.from_findings([Finding("run", "clean_env_children", f"children={ok} traced={tr}")], evidence=ev)
