# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Long-context training with context parallelism over every GPU (up to 8): drivers/cp_attn.py (Qwen2-7B layer shape, 4
layers, all-gather context parallelism with load-balanced chunks, activation checkpointing) at 64K and 131K tokens, 20
steps (0-4 warm-up), under the profiler and in profiling windows.

Jobs, each limited to 2,400 s: unprofiled; every rank under rocprofv3 --kernel-trace (CSV); a torch.profiler window over
steps 10-11 (its export reported, not in the step times); a ROCTx window (--selected-regions) over steps 10-11. Per
length the area's rounds (``_rounds.run_rounds``): one discarded unprofiled warm-up job, then at least 3 rounds of the
four jobs in a seeded random order per round, up to 5 while an interval straddles its limit. Every job prints the
slowest rank's time of every timed step (window start and stop inside their steps); intervals are Student-t intervals on
the paired per-round ratios. Oracle: every job exits 0 with a finite loss; traces with kernels inside the timed steps
from every rank, and no rank of a rocprofv3 job holds fewer than 90% of the median rank's (the ranks of this job launch
different numbers of kernels: each rank a fixed number fewer than the one before, the last of eight 9% below the first
and 4.6% below the median, at 64K and 131K and in both traced modes; unreadable torch.profiler files are not judged as
empty: INCONCLUSIVE); median step time under kernel trace within 5% of the unprofiled jobs; the area's window rules
(``_rounds``) for both windows: inside the window (steps 10-11) torch.profiler 15% and ROCTx kernel trace 5%, before it
(steps 5-9) and from step 15 on at most 1%, recovery within 3 steps (from step 12), start/stop stall at most one median
step. PASS when every interval's upper end is within its limit, FAIL when a lower end is above it, else INCONCLUSIVE.
Trace sizes, start-up and finalization per length are reported. On a host that was suspended since boot, torch.profiler
traces without kernels are the known clock-domain defect. Needs 2 GPUs.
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
    du_bytes,
    exit_finding,
    field,
    first_line,
    kernel_loss,
    med,
    phase_report,
    phases,
    rank_counts,
    ranks,
    records,
    torch_check,
    torchrun,
    tprof_known,
    window_records,
)

KNOWN_KEYS = ("kineto_clock_gap",)
LENGTHS = (65536, 131072)
MODES = ("none", "kernel", "tprof", "roctx")
WIN = (5, 7)  # timed-step indices of steps 10-11 (5 warm-up steps)
LIMITS = {"tprof": rounds.TPROF_WINDOW_LIMIT, "roctx": rounds.KERNEL_WINDOW_LIMIT}
CP_LOSS_TOL = 0.10


def judge(n: int, jobs: list[dict], gap: float) -> Verdict:
    """jobs: {"length" (64k|128k), "mode", "round", "rc", "line", "steps", "x" (per_rank kernels in the timed steps /
    torch_traces, trace_bytes), "startup_s", "finalize_s"}."""
    bad: list[Finding] = []
    unread: list[str] = []
    comps: dict[str, dict] = {}
    ev: dict = {"world": n}
    reported: list[str] = []
    for k in sorted({j["length"] for j in jobs}):
        lj = [j for j in jobs if j["length"] == k]
        ctl = control_failed(
            lj,
            ok=lambda j: field(j["line"], "finite") == "True",
            where=lambda j: f"{j['length']}_{j['mode']}_{j['round']}",
        )
        if ctl is not None:
            return ctl
        good = []
        for j in lj:
            tag, x = f"{k}_{j['mode']}_{j['round']}", j.get("x") or {}
            f = exit_finding(j["rc"], tag) if j["mode"] != "none" else None
            if f is not None or field(j["line"], "finite") != "True":
                bad.append(f or Finding("", "failed", f"{tag}:rc={j['rc']}"))
                continue
            if j["mode"] in ("kernel", "roctx"):
                bad += [
                    Finding("", "failed", f"{tag}_{p}") for p in kernel_loss(rank_counts(x["per_rank"], n), CP_LOSS_TOL)
                ]
            elif j["mode"] == "tprof" and not (x.get("files_with_kernels") or 0) >= n:
                if (x.get("unreadable") or 0) > 0:
                    unread.append(
                        f"{tag}_ranks_with_kernels_{x.get('files_with_kernels')}_with_{x['unreadable']}_unreadable"
                    )
                else:
                    item = f"{k}_tprof_ranks_with_kernels={x.get('files_with_kernels')}_round{j['round']}"
                    bad.append(Finding("", "failed", item, tprof_known(item, gap)))
            good.append(j)
        none = [j for j in good if j["mode"] == "none"]
        ev[f"{k}_tokens_per_s"] = med(field(j["line"], "tokens_per_s") for j in none)
        ev[f"{k}_step_ms"] = med(field(j["line"], "step_ms_median") for j in none)
        for m in ("kernel", "tprof", "roctx"):
            ev[f"{k}_{m}_trace_bytes"] = med((j.get("x") or {}).get("trace_bytes") for j in good if j["mode"] == m)
        comps[f"{k}_kernel"] = rounds.evaluate(good, "none", "kernel", "", 5.0, steps_key="steps")
        for mode, lim in LIMITS.items():
            comps.update(rounds.window_rules(good, mode, lim, WIN, name=f"{k}_{mode}", stop=WIN[1]))
        pev, rep = phase_report(lj, MODES)
        ev.update({f"{k}_{a}": b for a, b in pev.items()})
        reported += [f"{k} {x}" for x in rep]
    return rounds.conclude(bad, comps, evidence_=ev, reported=reported, not_judged=unread)


def run(ctx: CaseContext) -> Verdict:
    bad = torch_check(ctx, "from torch.nn.attention.bias import causal_lower_right", "causal_lower_right in torch")
    if bad:
        return bad
    n = ranks(ctx)
    if n < 2:
        return Verdict(UNSUPPORTED, reason=f"needs 2 GPUs, this test has {n}")
    gap = float(ctx.facts().get("clock_gap_s") or 0.0)
    alljobs: list[dict] = []
    for sq in LENGTHS:
        k = f"{sq // 1024}k"

        def one(m: str, r: int, sq: int = sq, k: str = k) -> dict:
            tag = f"{k}_{m}_{r}"
            t, tp = ctx.path(f"t_{tag}"), ctx.path(f"tp_{tag}")
            pre, env = [], {}
            csv = ["--output-format", "csv", "-d", f"{t}/%pid%", "-o", "run", "--"]
            if m == "kernel":
                pre = [ctx.rocprofv3, "--kernel-trace", *csv]
            elif m == "roctx":
                pre = [ctx.rocprofv3, "--kernel-trace", "--marker-trace", "--selected-regions", *csv]
                env = {"PROFILER_TEST_WINDOW": "roctx:10:12"}
            elif m == "tprof":
                ctx.sh(f"mkdir -p {tp}")
                env = {"PROFILER_TEST_WINDOW": "tprof:10:12", "PROFILER_TEST_TPROF_DIR": tp}
            rr = ctx.run(
                torchrun(ctx, n, pre, [drivers(ctx, "cp_attn.py"), str(sq), "20"], (29600, 300)),
                cwd=ctx.work,
                timeout=2400,
                env=env,
                label=tag,
            )
            line = first_line(rr.output, "CP ")
            x: dict = {}
            if pre:
                x = {
                    "per_rank": {a: b.get("kernel", 0) for a, b in window_records(ctx, t, line).items()},
                    "trace_bytes": du_bytes(ctx, t),
                }
            elif m == "tprof":
                tt = records(ctx, "torch_traces", tp)
                x = {
                    "files_with_kernels": tt.get("files_with_kernels"),
                    "unreadable": tt.get("unreadable"),
                    "trace_bytes": tt.get("bytes"),
                }
            ctx.rm(t, tp)
            ctx.log(f"{tag}: rc={rr.rc} {x} {line[:400]}")
            return {
                "length": k,
                "mode": m,
                "round": r,
                "rc": rr.rc,
                "line": line,
                "steps": field(line, "steps_ms"),
                "x": x,
                **phases(line, rr.duration),
            }

        warm = ("none",) if sq == LENGTHS[0] else ()
        jobs, _ = rounds.run_rounds(ctx.log, MODES, one, lambda js: judge(n, js, gap), warmup=warm, tag=f"{k}:")
        alljobs += jobs
    return clock_gap_checked(judge(n, alljobs, gap), gap)
