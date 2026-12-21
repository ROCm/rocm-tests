# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Every kernel and copy of feat_app is recorded under kernel trace, system trace and system trace kept on the inline
queue path.

feat_app prints the counts a complete trace must hold (its EXPECT line). Modes: ``kernel`` (--kernel-trace
--memory-copy-trace), ``sys`` (--sys-trace), ``sys_inline`` (--sys-trace --hip-graph-trace False --hip-event-trace
False), CSV output. Oracle per mode: each k_* kernel count (k_compute, k_scratch, k_graph, k_managed) equals EXPECT;
copy records plus HIP shader-copy kernels (__amd_rocclr_copyBuffer) equal EXPECT's copies; rocprofv3 exits 0. The
SDK's "start time is after end time ... Swapping" messages (records whose times it swapped, so their durations are the
swapped difference) are counted per mode and reported, not judged. Kernel-trace or CSV files the reader cannot read are
a failure of that mode (not "0 records").
"""

from __future__ import annotations

import re

from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import by_pid, kernel_totals, oom_rejudge, read_problem, records

KERNELS = ("k_compute", "k_scratch", "k_graph", "k_managed")
SHADER_COPY = "__amd_rocclr_copyBuffer"
MODES = {
    "kernel": ["--kernel-trace", "--memory-copy-trace"],
    "sys": ["--sys-trace"],
    "sys_inline": ["--sys-trace", "--hip-graph-trace", "False", "--hip-event-trace", "False"],
}
EXPECT = re.compile(r"^EXPECT.*$", re.M)
SWAP = re.compile(r"start time is after end time")


def expect_line(output: str) -> str:
    m = EXPECT.search(output or "")
    return m.group(0) if m else ""


def judge_mode(expect: str, totals: dict[str, int], copy_records: int, rc: int) -> list[str]:
    """Problems of one mode ([] = complete)."""
    exp = dict(re.findall(r"(\w+)=(\d+)", expect))
    bad = [f"{k}:{totals.get(k, 0)}/{exp.get(k, -1)}" for k in KERNELS if totals.get(k, 0) != int(exp.get(k, -1))]
    copies = copy_records + totals.get(SHADER_COPY, 0)
    if "copies" in exp and copies != int(exp["copies"]):
        bad.append(f"copies:{copies}/{exp['copies']}")
    if rc != 0:
        bad.append(f"rc:{rc}")
    return bad


def run(ctx: CaseContext) -> Verdict:
    app = [ctx.binaries["feat_app"]]
    ref = ctx.run(app, cwd=ctx.work, timeout=300, label="none")
    if ref.rc != 0 or not expect_line(ref.output):
        v = Verdict(INFRA_ERROR, reason=f"feat_app fails without a profiler (rc {ref.rc})")
        return oom_rejudge(ctx, v, [ref.output])
    findings, ev, swaps = [], {}, {}
    for m, opts in MODES.items():
        d = ctx.path(m)
        rr = ctx.run(
            [ctx.rocprofv3, *opts, "-f", "csv", "-d", d, "-o", "run", "--", *app], cwd=ctx.work, timeout=300, label=m
        )
        per, unread = by_pid(ctx, d, *KERNELS, SHADER_COPY)
        tot = kernel_totals(per)
        rec = records(ctx, d)
        cp = int(rec.get("csv", {}).get("copy", 0))
        bad = judge_mode(expect_line(rr.output), tot, cp, rr.rc)
        for p in (read_problem(m, {"unreadable": unread}), read_problem(m, rec)):
            findings += [p] if p else []
        ctx.log(
            f"mode={m} rc={rr.rc} {'ok' if not bad else 'bad:' + ','.join(bad)} kernels={sum(tot.values())} "
            f"copy_records={cp}"
        )
        ev[m] = "ok" if not bad else "bad:" + ",".join(bad)
        findings += [Finding(m, "records", ",".join(bad))] if bad else []
        swaps[m] = len(SWAP.findall(rr.output or ""))
        ctx.rm(d)
    ev["timestamp_swap_messages"] = swaps
    reported = swap_report(swaps)
    return oom_rejudge(ctx, Verdict.from_findings(findings, evidence=ev, reported=reported), [ref.output])


def swap_report(swaps: dict[str, int]) -> list[str]:
    """One reported line when the SDK swapped start and end times of any record."""
    hit = {m: n for m, n in swaps.items() if n}
    if not hit:
        return []
    per = ", ".join(f"{m} {n}" for m, n in hit.items())
    return [
        f"rocprofiler-sdk logged 'start time is after end time ... Swapping' per mode: {per}; those records' "
        "durations are the swapped difference (not judged)"
    ]
