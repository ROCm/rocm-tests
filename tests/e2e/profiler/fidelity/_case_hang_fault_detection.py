# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Harness check: the run wrapper stops a hung profiled process and records its thread stacks.

A program that blocks on purpose runs under rocprofv3 --kernel-trace through the same run wrapper every case uses
(``ctx.run`` with a stall limit and ``stacks_on_timeout``): attach_queues null_prior_work makes its first GPU call,
prints its gate line and then waits silently for a gate file that never appears (PROFILER_TEST_ATTACH_GATE; the program
gives up only after 120 s). Oracle: the wrapper stops the run for lack of output after STALL_S s (``stalled``, rc 124),
well before the wall limit, and records a stack whose main thread shows the waiting program (its gate loop,
test_gate_wait; frames of other threads, such as a helper thread asleep in nanosleep, do not count). A run that ends by
itself (nothing was detected), a run stopped by the wall limit instead of the stall watcher, or recorded stacks without
that main-thread frame fail the harness. When the stacks
cannot be taken on this node (gdb not installed, ptrace refused) the stall detection is still judged and the stack part
is BLOCKED with the reason. Kernel-log lines added during the run are reported.
"""

from __future__ import annotations

import re

from tests.common.profiler.node_helper import stacks
from tests.common.profiler.priv import require_root_or_sudo
from tests.common.profiler.verdict import BLOCKED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext

MODE = "null_prior_work"
STALL_S = 30.0
LIMIT_S = 600.0
GATE_FRAME = re.compile(r"^#\d+\s.*\b(test_gate_wait|test_attach_gate|test_detach_gate)\b", re.M)
CANNOT = re.compile(r"gdb not installed|ptrace refused")


def main_thread(r: dict) -> tuple[list[str], str]:
    """(the main thread's frames, where they came from): the record's main_frames (node_helper stacks.record), else the
    main thread's block of the stack file's text when given; frames of other threads never count."""
    if r.get("main_frames"):
        return list(r["main_frames"]), "record"
    if r.get("text"):
        return stacks.main_thread_frames(str(r["text"]), int(r.get("pid") or 0)), "stack file text"
    return [], ""


def judge(rr: dict, recs: list[dict], new_klog) -> Verdict:
    """rr: rc, stalled, timed_out, duration of the blocked run; recs: its stack records (node_helper stacks.record:
    main_frames = the main thread's frames; without them the main thread's block of a stack file's text under "text").
    PASS needs the waiting program's gate frame (test_gate_wait) in the main thread: a helper thread asleep in
    nanosleep while the main thread is elsewhere (for example blocked inside the profiler) does not count."""
    ev = {
        "rc": rr.get("rc"),
        "stalled": rr.get("stalled") or "",
        "duration_s": rr.get("duration"),
        "stack_records": len(recs),
        "new_kernel_log_lines": new_klog,
    }
    if not rr.get("stalled"):
        if rr.get("timed_out"):
            why = f"killed at the {LIMIT_S:.0f} s wall limit after {rr.get('duration')} s: the stall watcher missed it"
            return Verdict.from_findings([Finding("blocked", "stall_not_detected", why)], evidence=ev)
        why = f"the blocking program ended by itself (rc {rr.get('rc')}) after {rr.get('duration')} s: nothing detected"
        return Verdict.from_findings([Finding("blocked", "no_hang_detected", why)], evidence=ev)
    findings = []
    if rr.get("rc") != 124:
        findings.append(Finding("blocked", "stalled_run_exit_status", f"rc {rr.get('rc')} instead of 124"))
    good = [r for r in recs if not r.get("note") and GATE_FRAME.search("\n".join(main_thread(r)[0]))]
    ev["stacks_with_the_gate_frames"] = len(good)
    if good:
        ev["stack_file"] = good[0].get("file")
        ev["main_thread_frames_from"] = main_thread(good[0])[1]
        return Verdict.from_findings(findings, evidence=ev)
    notes = sorted({str(r.get("note")) for r in recs if r.get("note")})
    if notes and all(CANNOT.search(n) for n in notes) and not findings:
        ev["stack_notes"] = notes
        return Verdict(
            BLOCKED, reason=f"the stall was detected; thread stacks cannot be taken here: {notes[0]}", evidence=ev
        )
    detail = "; ".join(notes) or (
        "no stack recorded" if not recs else "no main-thread stack with the waiting program's gate frame"
    )
    findings.append(Finding("blocked", "no_stack_with_frames", detail))
    return Verdict.from_findings(findings, evidence=ev)


def run(ctx: CaseContext) -> Verdict:
    require_root_or_sudo(ctx.facts(), "gdb thread stacks of a hung process and the kernel log")
    k0 = ctx.node.klog()
    rr = ctx.run(
        [ctx.rocprofv3, "--kernel-trace", "-d", ctx.path("t"), "-o", "run", "--", ctx.binaries["attach_queues"], MODE],
        cwd=ctx.work,
        timeout=LIMIT_S,
        stall=STALL_S,
        stacks_on_timeout=True,
        env={"PROFILER_TEST_ATTACH_GATE": ctx.path("gate_never_created")},
        label="blocked",
    )
    ctx.claim_stall(rr)
    if k0.get("readable"):
        new = len(ctx.node.klog(since=k0["mark"]).get("lines", []))
    else:
        new = "not_checked_kernel_log_not_readable"
    ctx.rm(ctx.path("t"))
    recs = [dict(r) for r in rr.stacks]
    ctx.log(f"rc={rr.rc} stalled={rr.stalled!r} duration_s={rr.duration} stacks={len(recs)} new_kernel_log_lines={new}")
    for r in recs:
        ctx.log(
            f"stack pid={r.get('pid')} comm={r.get('comm')} note={r.get('note')!r} frames={len(r.get('frames') or [])} "
            f"main_thread={(r.get('main_frames') or ['none'])[:3]}"
        )
    res = {"rc": rr.rc, "stalled": rr.stalled, "timed_out": rr.timed_out, "duration": rr.duration}
    return judge(res, recs, new)
