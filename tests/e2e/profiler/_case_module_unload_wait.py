# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""hipModuleUnload while an unrelated kernel runs and waits for the host.

unload_wait: a kernel on stream 1 spins until a flag in host memory is 1 (gives up after
ROCM_TEST_PROFILER_UNLOAD_WAIT_S, default 10 s); the program loads a module, runs its kernel on stream 2, unloads
the module, then sets the flag. Nothing orders the unload after stream 1. Runs: no profiler, --kernel-trace,
--kernel-trace --memory-copy-trace (inline path), --sys-trace (queue replacement); ROCM_TEST_PROFILER_REPEATS
(default 2) each. Oracle: in every run hipModuleUnload returns within 1 s, the spinning kernel sees the flag, and the
run exits as its RESULT line says (0 when the kernel saw the flag, 1 when it missed it); another exit status (a crash
after the RESULT line) or a run that does not exit is a new finding.
"""

from __future__ import annotations

import os
import re

from tests.common.profiler.command import join
from tests.common.profiler.node_helper.exit_status import judge_exit, shell_rc
from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext

MODES = {
    "none": None,
    "kernel": ["--kernel-trace"],
    "kernel_copy": ["--kernel-trace", "--memory-copy-trace"],
    "sys": ["--sys-trace"],
}
INLINE = {"kernel", "kernel_copy"}  # the known defect: the inline queue path waits for every in-flight kernel


def judge_mode(
    mode: str, results: list[str], rcs: list[int | None] | None = None
) -> tuple[float, int, list[tuple[str, str | None]]]:
    """(worst unload ms, runs whose kernel missed the flag or printed no RESULT, failures with their known key). A run
    without a RESULT line (a crash, a hang) is not the unload wait and is new; so is a run whose exit status (*rcs*,
    parallel to *results*) is not the one its RESULT line implies (0 flag seen, 1 flag missed)."""
    worst, missed, no_result = 0.0, 0, 0
    exits: list[str] = []
    for i, r in enumerate(results):
        if not r:
            missed += 1
            no_result += 1
            continue
        m = re.search(r"unload_ms=([0-9.]+)", r)
        if m:
            worst = max(worst, float(m.group(1)))
        saw = "kernel_saw_flag=1" in r
        if not saw:
            missed += 1
        if rcs is not None and i < len(rcs):
            ex = judge_exit(rcs[i], profiled=mode != "none", where=mode, expected=(0,) if saw else (1,))
            if ex is not None:
                exits.append("hung" if ex.check.endswith("hung") else f"exit_{shell_rc(rcs[i])}")
    key = "module_unload_waits" if mode in INLINE else None
    bad = []
    if worst > 1000:
        bad.append((f"{mode}_unload_{worst:g}ms", key))
    if missed > no_result:
        bad.append((f"{mode}_flag_missed", key))
    if no_result:
        bad.append((f"{mode}_no_result_line_in_{no_result}_runs", None))
    for e in sorted(set(exits)):
        bad.append((f"{mode}_{e}_after_result_in_{exits.count(e)}_runs", None))
    return worst, missed, bad


def run(ctx: CaseContext) -> Verdict:
    exe, mod = ctx.binaries["unload_wait"], ctx.binaries["unload_wait_module.hsaco"]
    if not ctx.sh(f"test -f {join([mod])}").ok:
        return Verdict(INFRA_ERROR, reason="the module code object was not built")
    wait = int(os.environ.get("ROCM_TEST_PROFILER_UNLOAD_WAIT_S") or 10)
    n = repeats(2)
    findings, ev = [], {}
    for mode, opts in MODES.items():
        results, rcs = [], []
        for i in range(1, n + 1):
            out = ctx.path("out")
            argv = [exe, mod, str(wait)]
            if opts:
                argv = [ctx.rocprofv3, *opts, "--output-format", "csv", "-d", out, "-o", "run", "--", *argv]
            rr = ctx.run(argv, cwd=ctx.work, timeout=wait + 120, rm=[out], label=f"{mode}_{i}")
            r = next(iter(re.findall(r"^RESULT.*$", rr.output, re.M)), "")
            ctx.log(f"{mode} run {i}: {r or 'no RESULT line'}")
            results.append(r)
            rcs.append(124 if rr.timed_out else rr.rc)
        worst, missed, bad = judge_mode(mode, results, rcs)
        exit_bad = [c for c, _ in bad if "_after_result_" in c]
        if mode == "none" and (missed or exit_bad):
            return Verdict(INFRA_ERROR, reason=f"the reference run (no profiler) failed ({exit_bad or 'flag missed'})")
        ev[f"{mode}_worst_unload_ms"] = worst
        ev[f"{mode}_flag_missed"] = f"{missed}/{n}"
        findings += [Finding(mode, c, c, k) for c, k in bad]
    return Verdict.from_findings(findings, evidence=ev).mark_checked("module_unload_waits")
