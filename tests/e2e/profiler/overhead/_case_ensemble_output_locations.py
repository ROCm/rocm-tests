# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Ensemble of independent single-GPU jobs, one per GPU (up to 8), each under its own rocprofv3 --kernel-trace with the
default (rocpd) output, writing to local disk, to a memory disk (/dev/shm) and, when ROCM_TEST_PROFILER_SHARED_DIR
names one, to a shared filesystem (drivers/ensemble.py starts the jobs together).

Per location: rocprofv3's own start-up (tool initialization) and teardown (output generation, finalization) times,
the median job wall time against the same jobs unprofiled, and the file-metadata system calls and fsyncs of one job
(``strace -f -c``, when strace is installed). opt_app runs 20,000 kernels per job (2,000 for the strace job).
Oracle: every profiled job (and the strace job) exits 0 (a job that crashes after writing its trace fails, one killed at
its limit, two thirds of the stall limit, is ``hung``); every job's trace has all its kernels and every start-up is 1 s
or less; teardown and metadata calls are reported. An unprofiled job that fails (its exit status, or a HIP call) is
INFRA_ERROR; a HIP call that fails only under the profiler is a FAIL.
Needs at least 2 GPUs.
"""

from __future__ import annotations

import os
import re

from tests.common.profiler.node_helper import exit_status
from tests.common.profiler.verdict import FAIL, INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict, exit_findings
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import exit_finding, records, round2, tool_json, visible_gpus

K = 20000
STARTUP_MAX_S = 1.0
# a job (and the strace job) is stopped at this fraction of the case's stall limit, so a hung job is judged as hung
# before the stall watcher stops ensemble.py, which prints only when every job has ended
JOB_LIMIT_FRACTION = 2 / 3
TIMER = re.compile(r"simple_timer.*?(tool initialization|output generation|tool finalization).*?::\s+([0-9.]+) sec")


def max_timers(logs: list[str]) -> dict[str, float | None]:
    """Largest rocprofv3 phase time over the jobs' logs."""
    best: dict[str, float | None] = {"tool initialization": None, "output generation": None, "tool finalization": None}
    for text in logs:
        for name, v in TIMER.findall(text):
            best[name] = max(best[name] or 0.0, float(v))
    return best


def strace_counts(text: str) -> tuple[str, str]:
    """(metadata calls total, fsync calls) from an ``strace -c`` table."""
    meta = fs = ""
    for line in text.splitlines():
        cols = line.split()
        if cols and cols[-1] == "total" and len(cols) >= 4:
            meta = cols[3]
        elif cols and cols[-1] == "fsync" and len(cols) >= 4:
            fs = cols[3]
    return meta, fs or "0"


def hipfail(text: str) -> str:
    m = re.search(r"^HIPFAIL.*$", text, re.M)
    return m.group(0).replace(" ", "_") if m else ""


def job_exits(tag: str, gpus: list[str], res: dict, profiled: bool) -> tuple[list[Finding], str]:
    """(findings, INFRA_ERROR reason) of one location's jobs from ensemble.py's JSON (*res*; {} when it printed none):
    a job of a profiled location that exits non-zero is ``run_failed``, one killed at the time limit ``hung``, one
    without an exit status ``no_exit_status`` (the area's exit-status rule, also after a complete trace); a failed job
    of the unprofiled location is the reason (the profiler is not judged)."""
    rcs, killed = res.get("rc") or {}, {str(g) for g in res.get("killed") or ()}
    runs = [
        {"rc": rcs.get(str(g)), "hung": str(g) in killed, "profiled": profiled, "where": f"{tag}_job{g}"} for g in gpus
    ]
    rep = exit_status.judge_exits(runs)
    return exit_findings(rep.findings), rep.control_reason


def strace_exit(tag: str, rc: int | None, timed_out: bool) -> Finding | None:
    """The strace job (rocprofv3 under strace -f -c): profiled, judged like the ensemble's jobs."""
    return exit_finding(rc, f"strace_{tag}", hung=timed_out)


def run(ctx: CaseContext) -> Verdict:  # noqa: C901 - locations, jobs and their checks
    opt = ctx.binaries["opt_app"]
    gpus = visible_gpus(ctx)[:8]
    n = len(gpus)
    if n < 2:
        return Verdict(UNSUPPORTED, reason=f"needs 2 GPUs, this test has {n}")
    glist = ",".join(gpus)
    limit = int(ctx.case.stall * JOB_LIMIT_FRACTION)

    def ens(tag: str, pre: list[str]) -> tuple[float | None, list[str], dict]:
        res = tool_json(
            ctx, "ensemble.py", ctx.path(tag), glist, str(limit), "--", *pre, opt, "many", str(K), timeout=limit + 600
        )
        logs = [ctx.sh(f"cat {ctx.path(tag)}_{g}.log").stdout for g in gpus]
        return res.get("median_s"), logs, res

    def opt_app_check(tag: str, logs: list[str], args: list[str] | None) -> Verdict | None:
        for g, text in zip(gpus, logs, strict=True):
            h = hipfail(text)
            if not h:
                continue
            if args is None:
                return Verdict(INFRA_ERROR, reason=f"opt_app HIP call failed without the profiler ({tag}_{g}: {h})")
            again = ctx.run(
                [opt, *args], cwd=ctx.work, timeout=600, env={"ROCR_VISIBLE_DEVICES": g}, label=f"{tag}_noprof"
            )
            if again.rc == 0:
                return Verdict(
                    FAIL, findings=[Finding(f"{tag}_{g}", "opt_app_hip_call_fails_only_under_the_profiler", h)]
                )
            return Verdict(INFRA_ERROR, reason=f"opt_app HIP call fails without the profiler too ({tag}_{g}: {h})")
        return None

    base, logs, res = ens("none", [])
    v = opt_app_check("none", logs, None)
    if v:
        return v
    _, why = job_exits("none", gpus, res, profiled=False)
    if why:
        return Verdict(INFRA_ERROR, reason=why)
    ev: dict = {"jobs": n, "wall_s_unprofiled": base}
    exits: list[Finding] = []
    have_strace = ctx.sh("command -v strace").ok
    if not have_strace:
        ev["strace"] = "not run (strace not installed)"
    locs = [("local", ctx.path("out_local")), ("tmpfs", f"/dev/shm/rocm_test_profiler_ens_{os.getpid()}")]
    shared = os.environ.get("ROCM_TEST_PROFILER_SHARED_DIR", "")
    if shared:
        locs.append(("shared", f"{shared}/rocm_test_profiler_ens_{os.getpid()}"))
    bad: list[str] = []
    for tag, root in locs:
        ctx.sh(f"rm -rf {root}; mkdir -p {root}")
        w, logs, res = ens(tag, [ctx.rocprofv3, "--kernel-trace", "-d", f"{root}/{{job}}", "-o", "run", "--"])
        v = opt_app_check(tag, logs, ["many", str(K)])
        if v:
            ctx.sh(f"rm -rf {root}")
            return v
        exits += job_exits(tag, gpus, res, profiled=True)[0]
        t = max_timers(logs)
        incomplete = sum(
            1 for g in gpus if records(ctx, "counts", f"{root}/job{g}").get("rocpd", {}).get("kernel", 0) != K
        )
        st = ctx.path(f"strace_{tag}.txt")
        if have_strace:
            ctx.sh(f"rm -rf {root}/strace; mkdir -p {root}/strace")
            sr = ctx.run(
                [
                    "strace",
                    "-f",
                    "-c",
                    "-o",
                    st,
                    "-e",
                    "trace=%file,fsync,fdatasync,unlink,rename",
                    ctx.rocprofv3,
                    "--kernel-trace",
                    "-d",
                    f"{root}/strace",
                    "-o",
                    "run",
                    "--",
                    opt,
                    "many",
                    "2000",
                ],
                cwd=ctx.work,
                timeout=limit,
                env={"ROCR_VISIBLE_DEVICES": gpus[0]},
                label=f"strace_{tag}",
            )
            f = strace_exit(tag, sr.rc, sr.timed_out)
            if f:
                exits.append(f)
        meta, fsyncs = strace_counts(ctx.sh(f"cat {st} 2>/dev/null").stdout)
        init = t["tool initialization"]
        ctx.log(
            f"{tag}: wall_s={w} (unprofiled {base}) max_startup_s={init} max_output_s={t['output generation']} "
            f"max_finalize_s={t['tool finalization']} incomplete_traces={incomplete} metadata_calls={meta} "
            f"fsyncs={fsyncs}"
        )
        ev.update(
            {
                f"{tag}_wall_s": w,
                f"{tag}_wall_added_s": round2((w or 0) - (base or 0)),
                f"{tag}_max_startup_s": init,
                f"{tag}_max_output_s": t["output generation"],
                f"{tag}_metadata_calls": meta,
                f"{tag}_fsyncs": fsyncs,
                f"{tag}_incomplete": incomplete,
            }
        )
        if incomplete:
            bad.append(f"{tag}:incomplete_traces={incomplete}")
        if not (init if init is not None else 99) <= STARTUP_MAX_S:
            bad.append(f"{tag}:startup_{init}s")
        if tag == "local":
            ctx.rm(root)
        else:
            ctx.sh(f"rm -rf {root}")
    if not shared:
        ev["shared"] = "not run (set ROCM_TEST_PROFILER_SHARED_DIR)"
    return conclude(bad, exits, ev)


def conclude(bad: list[str], exits: list[Finding], ev: dict) -> Verdict:
    """FAIL for a failed exit-status check of a profiled job (``job_exits``, ``strace_exit``) or a location's problem
    (*bad*: incomplete traces, slow start-up), else PASS."""
    metrics = {k: float(x) for k, x in ev.items() if isinstance(x, (int, float))}
    findings = [*exits, *(Finding("", "failed", b) for b in bad)]
    return Verdict(FAIL if findings else PASS, findings=findings, evidence=ev, metrics=metrics)
