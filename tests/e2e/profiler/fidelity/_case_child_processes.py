# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Child processes under rocprofv3 with per-process output (-d <dir>/%pid%).

mp_children runs 10 kernels in the parent and starts 2 children that run 100 kernels each:
  exec        posix_spawn with the parent's environment
  exec_exit   same, children end with _exit()
  fork_clean  the parent never uses HIP; children are forked without exec
Each case runs under --kernel-trace (inline queue path) and --sys-trace (queue-replacement path), limited to 120 s.
Oracle: both children start, exit with status 0 (they ran their 100 kernels) and have a trace with 100 child_kernel
records under their own pid. A child the parent could not start (spawn or fork error) is INFRA_ERROR.
Reported, not judged: children that end with _exit get no trace (not confirmed as a defect yet); fork-without-exec
children (fork_clean) without a trace or failing, which the rocprofv3 documentation lists as unsupported ("Profiling a
child that continues after fork() without exec() is unsupported"). A run killed at the 120 s limit has its live
processes' thread stacks recorded first: it is the known fork-handler deadlock only when a fork child's stack is inside
rocprofiler-sdk's fork handler; a hang whose stack was not captured (and why) or shows another place is new. Any other
loss and a failed exec or exec_exit child are new failures too, and so is the parent (rocprofv3 with mp_children)
exiting non-zero or by a signal when it did not hang (the program exits 0 once it reaped both children), and per-process
kernel-trace files the reader cannot read.
"""

from __future__ import annotations

import re

from tests.common.profiler.node_helper import stacks
from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler._constants import FORK_HANDLER_KEY
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import by_pid, read_problem, run_exit

CASES = ("exec", "exec_exit", "fork_clean")
MODES = {"kernel": "--kernel-trace", "sys": "--sys-trace"}
LIMIT_S = 120
START_FAILED = re.compile(r"^PARENT (spawn_failed|fork_failed|waitpid_failed).*$", re.M)
REAPED = re.compile(r"^PARENT reaped pid=(\d+) status=(-?\d+)", re.M)
DOC = "profiling a child that continues after fork() without exec() is documented as unsupported"
UNFILED = "children that end with _exit() get no trace (not confirmed as a defect yet)"


def children(output: str) -> list[tuple[str, int]]:
    return [(p, int(s)) for p, s in REAPED.findall(output or "")]


def traced(kids: list[tuple[str, int]], per_pid: dict) -> tuple[int, int, int]:
    """(children with 100 child_kernel records among those that exited 0, reaped, exited 0)."""
    ran = [p for p, st in kids if st == 0]
    ok = [p for p in ran if per_pid.get(p, {}).get("child_kernel", 0) == 100]
    return len(ok), len(kids), len(ran)


def classify(results: dict[str, dict]) -> tuple[list[Finding], list[str]]:
    """results: {'<case>-<mode>': {hung, ok, reaped, exit0, stacks[, rc, output, unreadable]}} -> findings and reported
    (not judged) items. A hung run is the known fork-handler deadlock only when a fork child's recorded stack is in the
    SDK fork handler; a parent that did not hang must exit 0 (exit-status rule)."""
    findings, reported = [], []
    for run, r in results.items():
        case = run.split("-")[0]
        if r["hung"]:
            recs = r.get("stacks") or ()
            known = FORK_HANDLER_KEY if stacks.fork_handler(recs) else None
            detail = f"no exit within {LIMIT_S} s; " + stacks.summary(recs)
            findings.append(Finding(run, "killed_at_time_limit", detail, known))
            continue
        ex = r.get("exit")
        if isinstance(ex, Finding):
            findings.append(Finding(run, f"parent_{ex.check}", ex.detail, ex.known))
        un = read_problem(run, {"unreadable": r.get("unreadable") or []})
        if isinstance(un, Finding):
            findings.append(un)
        res = f"{r['ok']}/2 reaped={r['reaped']} exit0={r['exit0']}"
        if r["ok"] != 2:
            if case == "exec_exit":
                reported.append(f"{run}: children_without_trace ({res}): {UNFILED}")
            elif case == "fork_clean":
                reported.append(f"{run}: children_without_trace ({res}): {DOC}")
            else:
                findings.append(Finding(run, "children_without_trace", res))
        if not (r["reaped"] == 2 and r["exit0"] == 2):
            if case == "fork_clean":
                reported.append(f"{run}: children_failed ({res}): {DOC}")
            else:
                findings.append(Finding(run, "children_failed", res))
    return findings, reported


def run(ctx: CaseContext) -> Verdict:
    exe = ctx.binaries["mp_children"]
    results, ev = {}, {}
    for c in CASES:
        for m, opt in MODES.items():
            name = f"{c}-{m}"
            d = ctx.path(name)
            rr = ctx.run(
                [ctx.rocprofv3, opt, "-f", "csv", "-d", f"{d}/%pid%", "--", exe, c],
                cwd=ctx.work,
                timeout=LIMIT_S,
                label=name,
                stacks_on_timeout=True,
            )
            ctx.claim_stall(rr)
            hung = rr.timed_out or rr.rc in (124, 137)
            sf = START_FAILED.search(rr.output or "")
            if sf:
                return Verdict(INFRA_ERROR, reason=f"case {c} mode {m} rc {rr.rc}: child not started: {sf.group(0)}")
            kids = children(rr.output)
            per, unread = by_pid(ctx, d, "child_kernel", "parent_kernel")
            ok, reaped, exit0 = traced(kids, per)
            results[name] = {
                "hung": hung,
                "ok": ok,
                "reaped": reaped,
                "exit0": exit0,
                "stacks": list(rr.stacks),
                "exit": None if hung else run_exit(rr, name),
                "unreadable": unread,
            }
            ctx.log(
                f"case={c} mode={m} rc={rr.rc} children_traced={ok}/2 reaped={reaped} exit0={exit0} " f"children={kids}"
            )
            ev[name] = f"{ok}/2"
            ctx.rm(d)
    findings, reported = classify(results)
    return Verdict.from_findings(findings, reported=reported, evidence=ev).mark_checked(FORK_HANDLER_KEY)
