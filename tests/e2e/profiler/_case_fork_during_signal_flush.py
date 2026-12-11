# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""fork() right after a termination signal.

fork_flush raise: kernels, raise(SIGTERM) (the program has its own handler), then 8 threads fork 400 children that call
_exit(7) at once. Under rocprofv3 the handler returns at once and the signal worker flushes while the program keeps
running, then re-sends SIGTERM. After each run the case looks for children of the program that are still alive (and
whether they hold /dev/kfd), keeps the first one's stack and kills them. Runs: --kernel-trace ROCM_TEST_PROFILER_REPEATS
times (default 8, alternating 1,000 and 20,000 kernels: the hit rate depends on timing); controls: no profiler and
--kernel-trace --disable-signal-handlers, 2 runs each (children left by an unprofiled run: INCONCLUSIVE; by a
--disable-signal-handlers control: a finding, the known fork-handler deadlock with the same stack rule as below).
Oracle: no child is left in any run, and every run reached the
fork step (finished runs: RESULT forks=400 fork_errors=0; profiled runs end by the re-sent SIGTERM after STEP; an
unprofiled run that does not fork: INFRA_ERROR). Left children are the known defect only when the kept stack is in
rocprofiler-sdk's fork handler; without a stack (no gdb, ptrace refused, no frames) or with another stack they are a
new finding that says why ("stack not captured: <why>").
"""

from __future__ import annotations

from tests.common.profiler.verdict import BLOCKED, INCONCLUSIVE, INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler._constants import FORK_HANDLER_KEY, repeats
from tests.e2e.profiler._context import CaseContext

WANT = 8 * 50


def left_finding(where: str, r: dict, key: str) -> Finding:
    """Children left by one run: the known defect *key* only when the kept child stack is in rocprofiler-sdk's fork
    handler; without a stack, or with another stack, new with the reason."""
    what = f"{r['left']} children left ({r['kfd']} holding /dev/kfd)"
    if r.get("stack_in_sdk_fork_handler"):
        return Finding(where, "children_stuck_in_fork", f"{what}; child stack in rocprofiler-sdk's fork handler", key)
    if r.get("stack_note"):
        return Finding(where, "children_stuck_in_fork", f"{what}; stack not captured: {r['stack_note']}")
    return Finding(
        where,
        "children_stuck_in_fork",
        f"{what}; child stack not in rocprofiler-sdk's fork handler: {r.get('stack_file')}",
    )


def conclude_runs(none_left: int, ctl_bad: list[str], ctl_runs: list[dict], runs: list[dict], n: int) -> Verdict:
    """Verdict from the unprofiled runs' leftovers, the --disable-signal-handlers controls (each: left, kfd,
    fork_step_ok, stack_in_sdk_fork_handler, stack_note, stack_file) and the profiled runs. Children left by an
    unprofiled run make the case INCONCLUSIVE; children left by a control are findings with the same stack rule (the
    fork-handler deadlock also occurs with --disable-signal-handlers)."""
    if none_left > 0:
        return Verdict(INCONCLUSIVE, reason=f"children left in unprofiled runs (none_left={none_left})")
    ctl_found = [left_finding(f"no_handlers_{i}", r, FORK_HANDLER_KEY) for i, r in enumerate(ctl_runs, 1) if r["left"]]
    if ctl_bad and not ctl_found:
        return Verdict(INCONCLUSIVE, reason="control runs without fork step: " + ",".join(ctl_bad))
    left = sum(r["left"] for r in runs)
    with_left = sum(1 for r in runs if r["left"] > 0)
    no_fork = [f"kernel_trace_{i}" for i, r in enumerate(runs, 1) if not r["fork_step_ok"] and r["left"] == 0]
    ev = {
        "runs": n,
        "runs_with_child_left": with_left,
        "children_left": left,
        "holding_kfd": sum(r["kfd"] for r in runs),
        "stacks_in_sdk_fork_handler": sum(1 for r in runs if r.get("stack_in_sdk_fork_handler")),
        "control_left": sum(r["left"] for r in ctl_runs),
    }
    if ctl_bad:
        ev["control_runs_without_fork_step"] = ",".join(ctl_bad)
    if no_fork:
        ev["runs_without_fork_step"] = ",".join(no_fork)
    notes = sorted({r["stack_note"] for r in [*ctl_runs, *runs] if r.get("stack_note")})
    if notes:
        ev["stacks"] = ";".join(notes)
    findings = ctl_found + [
        left_finding(f"kernel_trace_{i}", r, "fork_during_signal_flush") for i, r in enumerate(runs, 1) if r["left"]
    ]
    if not findings and no_fork:
        return Verdict(INCONCLUSIVE, reason="profiled runs ended before the fork step", evidence=ev)
    v = Verdict.from_findings(findings, evidence=ev).mark_checked(FORK_HANDLER_KEY)
    return v.mark_checked("fork_during_signal_flush") if runs else v


def run(ctx: CaseContext) -> Verdict:
    exe = ctx.binaries["fork_flush"]
    driver = f"{ctx.src}/fork_flush_driver.py"
    if ctx.node.python_script(driver, ["--bin", exe, "--check-only"], timeout=120, label="leftovers")[1]["left"]:
        return Verdict(BLOCKED, reason="fork_flush processes already running")
    out = ctx.path("out")
    prof = [ctx.rocprofv3, "--kernel-trace", "--output-format", "csv", "-d", out, "-o", "run", "--"]

    def one(label: str, kernels: int, prefix: list[str]) -> dict:
        _, r = ctx.node.python_script(
            driver,
            [
                "--bin",
                exe,
                "--log",
                ctx.path(f"{label}.log"),
                "--kernels",
                str(kernels),
                "--want",
                str(WANT),
                "--",
                *prefix,
            ],
            timeout=600,
            stall=ctx.case.stall,
            label=label,
        )
        ctx.log(
            f"{label} kernels={kernels} rc={r['rc']} leftover_children={r['left']} holding_kfd={r['kfd']} "
            f"fork_step_ok={int(r['fork_step_ok'])} {r['result']}"
        )
        ctx.rm(out)
        return r

    none_left, ctl_bad, ctl_runs = 0, [], []
    for i in (1, 2):
        r = one(f"none_{i}", 1000, [])
        none_left += r["left"]
        if not r["fork_step_ok"]:
            return Verdict(INFRA_ERROR, reason=f"the unprofiled run did not fork {WANT} children (none_{i})")
        r = one(f"no_handlers_{i}", 1000, [*prof[:2], "--disable-signal-handlers", *prof[2:]])
        ctl_runs.append(r)
        if not r["fork_step_ok"] and not r["left"]:
            ctl_bad.append(f"no_handlers_{i}")
    if none_left or (ctl_bad and not any(r["left"] for r in ctl_runs)):
        return conclude_runs(none_left, ctl_bad, ctl_runs, [], 0)
    n = repeats(8)
    runs = [one(f"kernel_trace_{i}", 20000 if i % 2 == 0 else 1000, prof) for i in range(1, n + 1)]
    return conclude_runs(0, ctl_bad, ctl_runs, runs, n)
