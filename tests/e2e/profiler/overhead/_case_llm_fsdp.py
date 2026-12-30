# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""LLM pre-training with FSDP2 on every GPU (up to 8) under the profiler and in profiling windows (drivers/llm_fsdp.py).

Model ROCM_TEST_PROFILER_FSDP_MODEL (default Qwen/Qwen2-7B; weights initialised from its config, synthetic tokens),
bf16, sequence 8,192, global batch 16 (ROCM_TEST_PROFILER_FSDP_PER_GPU sets the per-GPU batch), activation
checkpointing, 5 warm-up and ROCM_TEST_PROFILER_STEPS timed steps (default 30; the CI form of the production row, which
asks for 500), with torch.compile off and on. Jobs per compile setting, each limited to 2,400 s: unprofiled; rocprofv3
--kernel-trace wrapping every rank; a torch.profiler schedule window in the script (steps 10-14: warm-up start in step
10, recording 11-14, stop at the start of step 15; prof.step() at the start of every step); a ROCTx window with
rocprofv3 --kernel-trace --selected-regions (resume at the start of step 10, pause at the start of step 15). Per setting
the area's rounds (``_rounds.run_rounds``): one discarded unprofiled warm-up job, then at least 3 rounds of the four
jobs in a seeded random order per round, up to 5 while an interval straddles its limit. Every job prints the slowest
rank's time of every timed step (window start and stop inside their steps); intervals are Student-t intervals on the
paired per-round ratios (``_rounds``). Oracle: an unprofiled job that fails is INFRA_ERROR (the profiler is not judged);
every profiled job exits 0 (else ``run_failed``) with a finite loss; the driver's window sits at the expected timed
steps (``window_position``); the torch.profiler window recorded GPU events on every rank (``rank_without_gpu_events``;
on a host suspended since boot the known clock-domain defect); the kernel-trace job and the ROCTx window hold kernel
records inside the timed steps on every rank (no rank below 98% of the median rank's); median step time under kernel
trace within 5% of the unprofiled jobs; the area's window rules (``_rounds``) for both windows: inside the window (steps
10-14 against the same steps unprofiled) torch.profiler 15% and ROCTx kernel trace 5%, before it (steps 5-9; rocprofv3
loaded but paused) and from step 18 on at most 1%, recovery within 3 steps (rolling 5-step median within 1% of the
unprofiled per-step median, from step 15), start/stop stall (steps 10 and 15) at most one median step. PASS when every
interval's upper end is within its limit, FAIL when a lower end is above it, else INCONCLUSIVE. Recovery is a step
count against a 1% band, and these 2-3 s steps drift by about 1.5% over a job without any profiler: a recovery over 3
steps is a finding only when the after-window steps are themselves over their limit (the ``_after`` interval's lower end
above 1%); when that interval is within or straddles 1% the recovery is not judged (INCONCLUSIVE, the steps reported)
(``recovery_needs_after``). Start-up and finalization per mode are reported. Needs 2 GPUs and 100 GB of device memory
over them.
"""

from __future__ import annotations

import os

from tests.common.profiler.verdict import UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler import _hf, _rounds as rounds
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import (
    clock_gap_checked,
    control_failed,
    drivers,
    exit_finding,
    field,
    first_line,
    gap_known,
    hf_env,
    kernel_loss,
    num,
    phase_report,
    phases,
    rank_counts,
    ranks,
    torch_check,
    torchrun,
    window_records,
)

KNOWN_KEYS = ("kineto_clock_gap",)
MODES = ("none", "kernel", "tprof", "roctx")
WIN = (5, 10)  # timed-step indices of steps 10-14 (5 warm-up steps); both windows stop at the start of index 10
LIMITS = {"tprof": rounds.TPROF_WINDOW_LIMIT, "roctx": rounds.KERNEL_WINDOW_LIMIT}
MEM_GB_NEEDED = 100


def window_checks(where: str, mode: str, line: str, n: int, gap: float) -> list[Finding]:
    """A window job's own checks: the driver's window sits at WIN (``win_steps``), and a torch.profiler window recorded
    GPU events on every rank (``rank_without_gpu_events``; the known clock-gap defect only on a host suspended since
    boot)."""
    bad = []
    if field(line, "win_steps") != f"{WIN[0]}:{WIN[1]}":
        bad.append(
            Finding(where, "window_position", f"win_steps={field(line, 'win_steps')} (expected {WIN[0]}:{WIN[1]})")
        )
    if mode == "tprof":
        lo, k = num(field(line, "tprof_gpu_events_min")), field(line, "tprof_ranks_without_gpu_events")
        if lo is None or lo <= 0:
            bad.append(
                Finding(where, "rank_without_gpu_events", f"{k or '?'} of {n} ranks without GPU events", gap_known(gap))
            )
    return bad


def judge(n: int, jobs: list[dict], gap: float = 0.0) -> Verdict:
    """jobs: {"setting" c0|c1, "mode", "round", "rc", "line", "steps", "per_rank" (kernel and roctx: kernel records in
    the timed steps per process), "startup_s", "finalize_s"}; gap: the host's clock gap (s)."""
    bad: list[Finding] = []
    comps: dict[str, dict] = {}
    ev: dict = {"world": n}
    reported: list[str] = []
    for tag in sorted({j["setting"] for j in jobs}):
        sj = [j for j in jobs if j["setting"] == tag]
        ctl = control_failed(
            sj,
            ok=lambda j: field(j["line"], "finite") == "True",
            where=lambda j: f"{j['setting']}_{j['mode']}_{j['round']}",
        )
        if ctl is not None:
            return ctl
        for j in sj:
            where = f"{tag}_{j['mode']}_{j['round']}"
            f = exit_finding(j["rc"], where) if j["mode"] != "none" else None
            if f is not None or field(j["line"], "finite") != "True":
                bad.append(f or Finding(where, "failed", f"rc={j['rc']}, finite={field(j['line'], 'finite')}"))
                continue
            if j["mode"] in ("kernel", "roctx"):
                bad += [Finding(where, "kernel_records", p) for p in kernel_loss(rank_counts(j["per_rank"], n))]
            if j["mode"] in LIMITS:
                bad += window_checks(where, j["mode"], j["line"], n, gap)
        good = [j for j in sj if j["rc"] == 0 and field(j["line"], "finite") == "True"]
        comps[f"{tag}_kernel"] = rounds.evaluate(good, "none", "kernel", "", 5.0, steps_key="steps")
        for mode, lim in LIMITS.items():
            # ROCTx pauses and the schedule stops at the start of the step after the window
            comps.update(rounds.window_rules(good, mode, lim, WIN, name=f"{tag}_{mode}", stop=WIN[1]))
            recovery_needs_after(comps, f"{tag}_{mode}")
        base = [j for j in good if j["mode"] == "none"]
        ev[f"{tag}_tokens_per_s_per_gpu"] = field(base[0]["line"], "tokens_per_s_per_gpu") if base else None
        pev, rep = phase_report(sj, MODES)
        ev.update({f"{tag}_{k}": x for k, x in pev.items()})
        reported += [f"{tag} {x}" for x in rep]
    return rounds.conclude(bad, comps, evidence_=ev, reported=reported)


def recovery_needs_after(comps: dict, nm: str) -> None:
    """A window's recovery over its limit is not judged (state invalid, the reason in its text) unless its after-window
    comparison (``<nm>_after``) is over its limit too: with step-to-step drift near the 1% band, the step count alone
    does not show a slower tail."""
    rec, after = comps.get(f"{nm}_recovery"), comps.get(f"{nm}_after")
    if rec and after and rec.get("state") == "over" and after.get("state") in ("ok", "band"):
        rec["state"] = "invalid"
        rec["text"] = (
            f"{rec.get('text')}; not judged: the after-window steps are within or straddle 1% "
            f"({after.get('text')}), and these long steps drift by about that much without a profiler"
        )


def run(ctx: CaseContext) -> Verdict:
    bad = torch_check(
        ctx, "import transformers; from torch.distributed.fsdp import fully_shard", "transformers or FSDP2"
    )
    if bad:
        return bad
    model, rev = _hf.FSDP_CONFIG.resolve()
    steps = os.environ.get("ROCM_TEST_PROFILER_STEPS", "30")
    n = ranks(ctx)
    hw = ctx.hw()
    if n < 2:
        return Verdict(UNSUPPORTED, reason=f"hardware tier too small: needs 2 GPUs, has {n}")
    gap = float(ctx.facts().get("clock_gap_s") or 0.0)
    if float(hw.get("mem_gb") or 0) * n < MEM_GB_NEEDED:
        return Verdict(UNSUPPORTED, reason=f"hardware tier too small: needs {MEM_GB_NEEDED} GB on {n} GPUs")
    env = {**hf_env(), **_hf.offline_env(), **({"PROFILER_TEST_HF_REVISION": rev} if rev else {})}
    if os.environ.get("ROCM_TEST_PROFILER_FSDP_PER_GPU"):
        env["PROFILER_TEST_FSDP_PER_GPU"] = os.environ["ROCM_TEST_PROFILER_FSDP_PER_GPU"]
    alljobs: list[dict] = []
    for c in ("0", "1"):

        def one(mode: str, r: int, c: str = c) -> dict:
            out_dir = ctx.path(f"t_c{c}_{mode}_{r}")
            pre, w = [], "none"
            if mode in ("kernel", "roctx"):
                sel = ["--selected-regions"] if mode == "roctx" else []
                pre = [ctx.rocprofv3, "--kernel-trace", *sel, "-d", f"{out_dir}/%pid%", "-o", "run", "--"]
            if mode in ("tprof", "roctx"):
                w = mode
            cmd = torchrun(ctx, n, pre, [drivers(ctx, "llm_fsdp.py"), model, c, w, steps, "8192"], (29900, 90))
            rr = ctx.run(cmd, cwd=ctx.work, timeout=2400, env=env, label=f"c{c}_{mode}_{r}")
            line = first_line(rr.output, "LLM")
            per = {k: v.get("kernel", 0) for k, v in window_records(ctx, out_dir, line).items()} if pre else {}
            ctx.rm(out_dir)
            ctx.log(f"compile={c} {mode} round {r}: rc={rr.rc} kernels_per_process={per} {line[4:400]}")
            return {
                "setting": f"c{c}",
                "mode": mode,
                "round": r,
                "rc": rr.rc,
                "line": line,
                "steps": field(line, "steps_ms"),
                "per_rank": per,
                **phases(line, rr.duration),
            }

        jobs, _ = rounds.run_rounds(ctx.log, MODES, one, lambda js: judge(n, js, gap), warmup=("none",), tag=f"c{c}:")
        alljobs += jobs
    return clock_gap_checked(judge(n, alljobs, gap), gap)
