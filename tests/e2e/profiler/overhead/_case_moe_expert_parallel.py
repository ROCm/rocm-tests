# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""MoE training with 8-way expert parallelism (4-way on a 4-GPU node) and all-to-all dispatch (drivers/moe_ep.py:
Qwen3-30B-A3B layer shape, 128 experts, top-8, 40 steps of which 5 warm-up) under the profiler and in profiling windows.

Jobs, each limited to 1,800 s: unprofiled; rocprofv3 --kernel-trace wrapping every rank (CSV); a torch.profiler window
over steps 20-24 (one trace per rank; its export is reported, not in the step times); a ROCTx window (rocprofv3
--kernel-trace --marker-trace --selected-regions, steps 20-24). The area's rounds (``_rounds.run_rounds``): one
discarded unprofiled warm-up job, then at least 3 rounds of the four jobs in a seeded random order per round, up to 5
while an interval straddles its limit. Every job prints the slowest rank's time of every timed step (window start and
stop inside their steps); intervals are Student-t intervals on the paired per-round ratios (``_rounds``).
Oracle: every job exits 0 with a finite loss and the same first loss (relative 1e-3); kernel traces and the ROCTx window
hold kernels inside the timed steps from every rank and no rank holds fewer than 98% of the median rank's; the
torch.profiler window writes a trace with kernels per rank (unreadable trace files are not judged as empty:
INCONCLUSIVE); median step time under kernel trace within 5% of the unprofiled jobs; the area's window rules
(``_rounds``) for both windows: inside the window torch.profiler 15% and ROCTx kernel trace 5%, before it and from step
28 on at most 1%, recovery within 3 steps (from step 25), start/stop stall at most one median step. PASS when every
interval's upper end is within its limit, FAIL when a lower end is above it, else INCONCLUSIVE. On a host that was
suspended since boot, torch.profiler traces without kernels are the known clock-domain defect. Known defects, each on
its own rule only: kernel trace over 5% (whole job and inside the ROCTx window) is the per-dispatch cost of kernel
tracing (``kernel_trace_dispatch_cost``), the torch.profiler window over 15% its GPU-activity cost
(``tprof_gpu_activity_cost``) and its stall over one step the stop stall (``tprof_stop_stall``); every other rule keeps
its own verdict.
A failed unprofiled job is INFRA_ERROR (the profiler is not judged); a profiled job that exits non-zero is
``run_failed``.
"""

from __future__ import annotations

from tests.common.profiler.verdict import UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler import _rounds as rounds
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import (
    clock_gap_checked,
    control_failed,
    drivers,
    exit_finding,
    field,
    first_line,
    kernel_loss,
    med,
    num,
    phase_report,
    phases,
    rank_counts,
    records,
    torch_check,
    torchrun,
    tprof_known,
    visible_gpus,
    window_records,
)

KNOWN_KEYS = ("kineto_clock_gap", "kernel_trace_dispatch_cost", "tprof_gpu_activity_cost", "tprof_stop_stall")
MODES = ("none", "kernel", "tprof", "roctx")
# comparison -> the known defect its excess is (only these rules; see the module docstring)
RULE_KNOWN = {
    "kernel": "kernel_trace_dispatch_cost",
    "roctx": "kernel_trace_dispatch_cost",
    "tprof": "tprof_gpu_activity_cost",
    "tprof_stall": "tprof_stop_stall",
}
WIN = (15, 20)  # timed-step indices of steps 20-24 (5 warm-up steps)
LIMITS = {"tprof": rounds.TPROF_WINDOW_LIMIT, "roctx": rounds.KERNEL_WINDOW_LIMIT}


def judge(n: int, jobs: list[dict], gap: float) -> Verdict:
    """jobs: {"mode", "round", "rc", "line", "steps", "per_rank" (kernel/roctx: kernels in the timed steps per rank),
    "tprof" (torch_traces of the tprof job), "startup_s", "finalize_s"}."""
    ctl = control_failed(jobs, ok=lambda j: field(j["line"], "finite") == "True")
    if ctl is not None:
        return ctl
    bad: list[Finding] = []
    unread: list[str] = []
    loss0 = None
    good = []
    for j in jobs:
        tag = f"{j['mode']}_run{j['round']}"
        line = j["line"]
        f = exit_finding(j["rc"], tag) if j["mode"] != "none" else None
        if f is not None or field(line, "finite") != "True":
            bad.append(f or Finding("", "failed", f"{tag}:rc={j['rc']}"))
            continue
        l0 = num(field(line, "loss0"))
        loss0 = loss0 if loss0 is not None else l0
        if l0 is None or loss0 is None or abs(l0 - loss0) > 1e-3 * abs(loss0) + 1e-9:
            bad.append(Finding("", "failed", f"{tag}_first_loss_{field(line, 'loss0')}_vs_{loss0}"))
        if j["mode"] in ("kernel", "roctx"):
            bad += [Finding("", "failed", f"{tag}_{p}") for p in kernel_loss(rank_counts(j["per_rank"], n))]
        tt = j.get("tprof") or {}
        if j["mode"] == "tprof" and not tt.get("files_with_kernels", 0) >= n:
            if tt.get("unreadable", 0) > 0:
                unread.append(f"{tag}_traces_{tt.get('files_with_kernels')}_with_{tt['unreadable']}_unreadable")
            else:
                item = f"tprof_run{j['round']}_traces={tt.get('files_with_kernels')}"
                bad.append(Finding("", "failed", item, tprof_known(item, gap)))
        good.append(j)
    none = [j for j in good if j["mode"] == "none"]
    ev = {
        "world": n,
        "tokens_per_s_per_gpu": med(field(j["line"], "tokens_per_s_per_gpu") for j in none),
        "a2a_ms": med(field(j["line"], "a2a_ms_median") for j in none),
        "kernel_a2a_ms": med(field(j["line"], "a2a_ms_median") for j in good if j["mode"] == "kernel"),
        "tprof_export_s": med(field(j["line"], "export_s") for j in good if j["mode"] == "tprof"),
        "first_loss": loss0,
    }
    pev, reported = phase_report(jobs, MODES)
    ev.update(pev)
    comps = {"kernel": rounds.evaluate(good, "none", "kernel", "", 5.0, steps_key="steps")}
    for mode, lim in LIMITS.items():
        comps.update(rounds.window_rules(good, mode, lim, WIN, stop=WIN[1]))
    for name, key in RULE_KNOWN.items():
        comps[name]["known"] = key
    v = rounds.conclude(bad, comps, evidence_=ev, reported=reported, not_judged=unread)
    return v.mark_checked(*set(RULE_KNOWN.values())) if v.status in ("PASS", "FAIL") else v


def run(ctx: CaseContext) -> Verdict:
    bad = torch_check(ctx)
    if bad:
        return bad
    ngpu = len(visible_gpus(ctx))
    n = 8 if ngpu >= 8 else 4
    if ngpu < 4:
        return Verdict(UNSUPPORTED, reason=f"needs 4 GPUs, this test has {ngpu}")
    gap = float(ctx.facts().get("clock_gap_s") or 0.0)

    def one(m: str, r: int) -> dict:
        tag = f"{m}_{r}"
        t, tp = ctx.path(f"t_{tag}"), ctx.path(f"tp_{tag}")
        pre, env = [], {}
        csv = ["--output-format", "csv", "-d", f"{t}/%pid%", "-o", "run", "--"]
        if m == "kernel":
            pre = [ctx.rocprofv3, "--kernel-trace", *csv]
        elif m == "roctx":
            pre = [ctx.rocprofv3, "--kernel-trace", "--marker-trace", "--selected-regions", *csv]
            env = {"PROFILER_TEST_WINDOW": "roctx:20:25"}
        elif m == "tprof":
            ctx.sh(f"mkdir -p {tp}")
            env = {"PROFILER_TEST_WINDOW": "tprof:20:25", "PROFILER_TEST_TPROF_DIR": tp}
        rr = ctx.run(
            torchrun(ctx, n, pre, [drivers(ctx, "moe_ep.py"), "40"], (29600, 300)),
            cwd=ctx.work,
            timeout=1800,
            env=env,
            label=tag,
        )
        line = first_line(rr.output, "MOE")
        per = {k: v.get("kernel", 0) for k, v in window_records(ctx, t, line).items()} if pre else {}
        tt = records(ctx, "torch_traces", tp) if m == "tprof" else {}
        ctx.rm(t, tp)
        ctx.log(f"{m} run {r}: rc={rr.rc} kernels_per_rank={per} tprof={tt} {line[:400]}")
        return {
            "mode": m,
            "round": r,
            "rc": rr.rc,
            "line": line,
            "steps": field(line, "steps_ms"),
            "per_rank": per,
            "tprof": tt,
            **phases(line, rr.duration),
        }

    _, v = rounds.run_rounds(ctx.log, MODES, one, lambda js: judge(n, js, gap), warmup=("none",), tag="moe")
    return clock_gap_checked(v, gap)
