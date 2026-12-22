# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A child started with a cleaned environment under rocprofv3.

mp_children exec_noenv starts 2 children with only PATH, LD_LIBRARY_PATH, ROCR_VISIBLE_DEVICES and platform settings
(no profiler variables). The documented behaviour is that such a child is not profiled. Control without the profiler:
both children must exit 0 (else INFRA_ERROR). Oracle under --kernel-trace with per-process output: the parent's own 10
parent_kernel launches are in its trace (the positive control: without them "no child trace" proves nothing), children
run (at least one exits 0) and none of them has a trace, as documented; the profiled parent (rocprofv3 with
mp_children) exits 0 and its kernel-trace files are readable.
"""

from __future__ import annotations

from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._case_child_processes import children
from tests.e2e.profiler.fidelity._util import by_pid, read_problem, run_exit, with_problems

PARENT_KERNELS = 10


def judge(kids: list[tuple[str, int]], per_pid: dict) -> tuple[int, int]:
    """(children that exited 0, of those the ones with child_kernel records)."""
    ok = [p for p, s in kids if s == 0]
    return len(ok), len([p for p in ok if per_pid.get(p, {}).get("child_kernel", 0) > 0])


def parent_records(kids: list[tuple[str, int]], per_pid: dict) -> int:
    """parent_kernel records of the processes that are not one of the children (the parent's own trace)."""
    pids = {p for p, _ in kids}
    return sum(c.get("parent_kernel", 0) for p, c in per_pid.items() if p not in pids)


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
    per, unread = by_pid(ctx, d, "child_kernel", "parent_kernel")
    kids = children(rr.output)
    ok, tr = judge(kids, per)
    pk = parent_records(kids, per)
    ctx.rm(d)
    ctx.log(f"rc={rr.rc} children_exit0={ok} children_traced={tr} parent_kernel_records={pk}")
    ev = {"rc": rr.rc, "children": ok, "traced": tr, "parent_kernel_records": pk}
    problems = [run_exit(rr, "run"), read_problem("run", {"unreadable": unread})]
    if pk != PARENT_KERNELS:
        v = Verdict.from_findings(
            [Finding("run", "parent_not_traced", f"{pk} of {PARENT_KERNELS} parent_kernel records")], evidence=ev
        )
    elif ok > 0 and tr == 0:
        v = Verdict.from_findings([], evidence={**ev, "behaviour": "not_profiled_as_documented"})
    else:
        v = Verdict.from_findings([Finding("run", "clean_env_children", f"children={ok} traced={tr}")], evidence=ev)
    return with_problems(v, problems)
