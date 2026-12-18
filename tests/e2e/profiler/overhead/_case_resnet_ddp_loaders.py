# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Vision training with a heavy input pipeline: ResNet-50 DDP on every GPU (up to 8), 8 data-loader workers per GPU with
CPU augmentation (drivers/resnet_ddp.py), with fork and with forkserver workers.

Configurations, 60 timed steps each, each job limited to 1,200 s: unprofiled (fork, forkserver); rocprofv3
--kernel-trace wrapping every rank (fork, forkserver; per-process output); a torch.profiler schedule window in the
script (fork; skip_first 20, wait 5, warmup 2, active 5: start, recording and stop fall in timed steps 14-21, which the
driver prints and the case checks). The area's rounds (``_rounds.run_rounds``): one discarded unprofiled warm-up job,
then at least 3 rounds of the five configurations in a seeded random order per round, up to 5 while an interval
straddles its limit. A job's value is its images per second over the timed steps; intervals are Student-t intervals on
the paired per-round ratios (rate metric: unprofiled / profiled - 1). Oracle: a failed unprofiled fork job is
INFRA_ERROR, a failed unprofiled forkserver job leaves the forkserver configuration not judged (reported); every
profiled job exits 0 (else ``run_failed``) with a finite loss; the torch.profiler window lies in the timed steps and
recorded GPU events on every rank (``rank_without_gpu_events``; on a host suspended since boot the known clock-domain
defect); every kernel-trace job has kernel records inside the timed steps (the driver's CLOCK_BOOTTIME span) from every
rank and no rank holds fewer than 98% of the median rank's; images per second under kernel trace within 5% of unprofiled
(fork); the torch.profiler window costs at most 1% over the run (the area's limit outside a window, the window being 5
of 60 steps); PASS when the interval's upper end is within the limit, FAIL when its lower end is above it, else
INCONCLUSIVE. Data-loader wait, node CPU seconds, start-up and finalization are reported. forkserver workers under
rocprofv3 are a known defect (they abort with a TypeError raised in signal.signal): a failed kernel_forkserver job is
known only when the unprofiled forkserver jobs passed and its output shows that TypeError, else new. Needs at least 2
GPUs.
"""

from __future__ import annotations

import re
from typing import cast

from tests.common.profiler.verdict import Finding, Verdict
from tests.e2e.profiler import _rounds as rounds
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import (
    clock_gap_checked,
    control_failed,
    drivers,
    exit_finding,
    field,
    first_line,
    gap_known,
    gpu_count_check,
    kernel_loss,
    med,
    num,
    phase_report,
    phases,
    rank_counts,
    ranks,
    torch_check,
    torchrun,
    window_records,
)

KNOWN_KEYS = ("forkserver_workers_crash", "kineto_clock_gap")
CONFIGS = (
    ("none_fork", "fork", "0", False),
    ("none_forkserver", "forkserver", "0", False),
    ("kernel_fork", "fork", "0", True),
    ("kernel_forkserver", "forkserver", "0", True),
    ("tprof_fork", "fork", "1", False),
)
LIMITS = {"kernel": 5.0, "tprof": rounds.OUTSIDE_LIMIT}
STEPS = 60  # timed steps per job
# the forkserver defect's signature in a worker's traceback (rocprofv3's C-level handlers make signal.getsignal()
# return None, and the forkserver restores the handlers it saved)
SIGNAL_TYPEERROR = re.compile(r"TypeError: signal handler must be signal\.SIG_IGN, signal\.SIG_DFL, or a callable")


def finite(j: dict) -> bool:
    return field(j["line"], "finite") == "True"


def window_checks(job: str, line: str, n: int, steps: int, gap: float) -> list[Finding]:
    """The torch.profiler job's checks: its whole window (start, recording, stop) lies inside the timed steps
    (``tprof_window``), and it recorded GPU events on every rank (``rank_without_gpu_events``; the known clock-gap
    defect only on a host suspended since boot)."""
    bad = []
    a, _, b = field(line, "tprof_window").partition(":")
    if not (a.isdigit() and b.isdigit() and int(a) <= int(b) < steps):
        bad.append(
            Finding(job, "window_position", f"tprof_window={field(line, 'tprof_window')} (timed steps 0..{steps - 1})")
        )
    lo, k = num(field(line, "tprof_gpu_events_min")), field(line, "tprof_ranks_without_gpu_events")
    if lo is None or lo <= 0:
        bad.append(
            Finding(job, "rank_without_gpu_events", f"{k or '?'} of {n} ranks without GPU events", gap_known(gap))
        )
    return bad


def judge(n: int, jobs: list[dict], signature: dict[str, bool] | None = None, gap: float = 0.0) -> Verdict:
    """jobs: {"mode" (a configuration tag), "round", "rc", "line", "ips", "per_rank" (kernel jobs: records in the timed
    steps per process), "startup_s", "finalize_s"}; signature: per failed job, whether its output had the forkserver
    TypeError; gap: the host's clock gap (s). A failed none_fork job is INFRA_ERROR; a failed none_forkserver job (the
    forkserver control) leaves the forkserver configuration not judged."""
    ctl = control_failed(jobs, ("none_fork",), ok=finite, where=lambda j: f"{j['mode']}_run{j['round']}")
    if ctl is not None:
        return ctl
    fs_ctl = control_failed(jobs, ("none_forkserver",), ok=finite, where=lambda j: f"{j['mode']}_run{j['round']}")
    control_ok = fs_ctl is None
    bad: list[str] = []
    exits: list[Finding] = []
    win_bad: list[Finding] = []
    for j in jobs:
        job = f"{j['mode']}_run{j['round']}"
        if j["mode"].startswith("none_"):
            continue
        f = exit_finding(j["rc"], job)
        if f is not None:
            exits.append(f)
        elif not finite(j):
            bad.append(f"{job}:rc={j['rc']},finite={field(j['line'], 'finite')}")
        elif j["mode"].startswith("kernel_"):
            bad += [f"{job}_{p}" for p in kernel_loss(rank_counts(j.get("per_rank") or {}, n))]
        elif j["mode"] == "tprof_fork":
            win_bad += window_checks(job, j["line"], n, STEPS, gap)
    good = [j for j in jobs if j["rc"] == 0 and finite(j)]
    none = [j for j in good if j["mode"] == "none_fork"]
    ev = {
        "world": n,
        "images_per_s": med(j["ips"] for j in none),
        "python": next((field(j["line"], "python") for j in good), "?"),
        "loader_wait_ms": med(field(j["line"], "loader_wait_ms") for j in none),
        "cpu_s": med(field(j["line"], "cpu_s") for j in none),
    }
    pev, reported = phase_report(jobs, ("none_fork", "kernel_fork", "tprof_fork"), base="none_fork")
    ev.update(pev)
    comps = {
        "kernel_overhead": rounds.evaluate(good, "none_fork", "kernel_fork", "ips", LIMITS["kernel"], kind="rate"),
        "tprof_window_over_the_run": rounds.evaluate(
            good, "none_fork", "tprof_fork", "ips", LIMITS["tprof"], kind="rate"
        ),
    }
    sig = signature or {}

    def known(job: str) -> str | None:
        return "forkserver_workers_crash" if job.startswith("kernel_forkserver_run") and sig.get(job) else None

    findings = [Finding(f.where, f.check, f.detail, known(f.where)) for f in exits]
    findings += [Finding(x.split(":")[0], "failed", x, known(x.split(":")[0])) for x in bad]
    findings += win_bad
    if not control_ok:
        held = [f for f in findings if f.where.startswith("kernel_forkserver_run")]
        findings = [f for f in findings if not f.where.startswith("kernel_forkserver_run")]
        reported.append(
            f"forkserver configuration not judged: its unprofiled control failed ({fs_ctl.reason if fs_ctl else ''})"
            + (f"; kernel_forkserver items not judged: {[f.label() for f in held]}" if held else "")
        )
    v = rounds.conclude(findings, comps, evidence_=ev, reported=reported)
    if control_ok and any(j["mode"] == "kernel_forkserver" for j in jobs):
        v.mark_checked("forkserver_workers_crash")  # the forkserver configuration ran with a passing control
    return v


def run(ctx: CaseContext) -> Verdict:
    bad = torch_check(ctx, "import torchvision", "torchvision")
    if bad:
        return bad
    n = ranks(ctx)
    bad = gpu_count_check(ctx, n, 2)
    if bad:
        return bad
    gap = float(ctx.facts().get("clock_gap_s") or 0.0)
    sig: dict[str, bool] = {}
    cfg = {c[0]: c for c in CONFIGS}

    def one(tag: str, r: int) -> dict:
        _, method, tp, prof = cfg[tag]
        out = ctx.path(f"t_{tag}_{r}")
        pre = [ctx.rocprofv3, "--kernel-trace", "-d", f"{out}/%pid%", "-o", "run", "--"] if prof else []
        cmd = torchrun(ctx, n, pre, [drivers(ctx, "resnet_ddp.py"), method, tp, str(STEPS)], (29600, 300))
        rr = ctx.run(cmd, cwd=ctx.work, timeout=1200, label=f"{tag}_{r}")
        line = first_line(rr.output, "RESNET")
        per = {k: v.get("kernel", 0) for k, v in window_records(ctx, out, line).items()} if prof else {}
        ctx.rm(out)
        ctx.log(f"{tag} run {r}: rc={rr.rc} kernels_per_process={per} {line}")
        if rr.rc != 0 or field(line, "finite") != "True":
            sig[f"{tag}_run{r}"] = bool(SIGNAL_TYPEERROR.search(rr.output))
        return {
            "mode": tag,
            "round": r,
            "rc": rr.rc,
            "line": line,
            "ips": field(line, "images_per_s"),
            "per_rank": per,
            **phases(line, rr.duration),
        }

    _, v = rounds.run_rounds(
        ctx.log, tuple(cfg), one, lambda js: judge(n, js, sig, gap), warmup=("none_fork",), tag="resnet"
    )
    return clock_gap_checked(cast(Verdict, v), gap)
