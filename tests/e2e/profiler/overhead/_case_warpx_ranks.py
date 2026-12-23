# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""WarpX (AMReX, particle-in-cell) on every GPU (up to 8 MPI ranks): uniform thermal plasma (input written by the test,
_inputs.warpx_plasma), ROCM_TEST_PROFILER_WARPX_STEPS steps (default 2,000; the median step after the first 20 is the
metric): many small kernels plus halo exchange through MPI.

ROCM_TEST_PROFILER_WARPX names a warpx.3d built for HIP on the node (not shipped: the case skips without it). Rank i
uses the test's GPU i. Jobs, each limited to 5,400 s: unprofiled; every rank under rocprofv3 --kernel-trace; under
--sys-trace (queue-replacement path); under the inline system trace (--sys-trace --hip-graph-trace False
--hip-event-trace False); HPCToolkit (hpcrun -e gpu=amd) when installed. Traces are CSV, per rank. The area's rounds
(``_mpi.hpc_rounds``): one discarded unprofiled warm-up job, then 3 rounds (ROCM_TEST_PROFILER_REPEATS) of the
unprofiled, kernel-trace and system-trace jobs in a seeded random order per round, 2 more while an interval straddles
its limit; the inline system trace and HPCToolkit once after the rounds. A job's value is the median of its step times
after the first 20; intervals are Student-t intervals on the paired per-round ratios (``_rounds``).
Oracle: every job finishes with step times; kernel records from every rank; time per step under kernel trace within 5%
and under system trace within 15% of unprofiled: PASS when the interval's upper end is within the limit, FAIL when its
lower end is above it, else INCONCLUSIVE. The inline system trace and HPCToolkit are reported only. The system-trace
modes write about 34 GB of traces: the case is BLOCKED with less than ROCM_TEST_PROFILER_WARPX_DISK_GB (default 50) GB
free in the work directory. A failed unprofiled job is INFRA_ERROR, a profiled job's non-zero exit ``run_failed``
(``_mpi.fom_judge``); a failed HPCToolkit job (third party) is reported. Needs at least 2 GPUs.
"""

from __future__ import annotations

import os
import re

from tests.common.profiler.verdict import BLOCKED, UNSUPPORTED, Verdict, missing_tool
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._inputs import warpx_plasma, write
from tests.e2e.profiler.overhead._mpi import app_path, fom_judge, hpc_rounds, mpirun_cmd, which
from tests.e2e.profiler.overhead._util import drivers, free_gb, gpu_count_check, ranks, records, visible_gpus

LIMITS = {"kernel": 5.0, "sys": 15.0}
MPI_ENV = {"OMPI_MCA_btl": "self,vader", "OMPI_MCA_pml": "ob1"}
DISK_GB = 50.0  # the system-trace modes write about 34 GB of per-rank CSV traces
STEP = re.compile(r"This step = ([0-9.e+-]+) s")


def step_times(text: str) -> list[float]:
    """The per-step times after the first 20."""
    return [float(x) for x in STEP.findall(text)[20:]]


def step_s(text: str) -> str:
    """Lower-middle median of the per-step times after the first 20."""
    v = sorted(step_times(text))
    return str(v[(len(v) + 1) // 2 - 1]) if v else ""


def judge(n: int, jobs: list[dict], ev: dict, hpctk: str) -> Verdict:
    """jobs: {"mode" none|kernel|sys|sys_inline|hpctk, "round", "rc", "step_s", "steps", "ranks_with_kernels"}; a failed
    HPCToolkit job is reported, not judged."""
    rep = [f"hpctoolkit: {hpctk}"] if hpctk else []
    for j in jobs:
        p = []
        if not (j["rc"] == 0 and j["step_s"]):
            p.append(f"rc={j['rc']}")
        elif j["mode"] in ("kernel", "sys", "sys_inline") and not (j.get("ranks_with_kernels") or 0) >= n:
            p.append(f"{j['mode']}_ranks_with_kernels={j.get('ranks_with_kernels')}")
        if p and j["mode"] == "hpctk":
            rep.append(f"hpctoolkit failed: rc={j['rc']}")
            j["drop"] = True
            p = []
        j["problems"], j["fom"] = p, j["step_s"]
    jobs = [j for j in jobs if not j.get("drop")]
    return fom_judge(
        jobs, LIMITS, kind="time", ev=ev, reported_modes=("sys_inline", "hpctk"), reported=rep, steps_key="steps"
    )


def run(ctx: CaseContext) -> Verdict:
    x = app_path(ctx, "ROCM_TEST_PROFILER_WARPX")
    if not x:
        return Verdict(UNSUPPORTED, reason="set ROCM_TEST_PROFILER_WARPX to a warpx.3d built for HIP on the node")
    mpirun = which(ctx, "mpirun")
    if not mpirun:
        return missing_tool("the MPI launcher (mpirun)", rock=False, detail="not found on the node")
    n = ranks(ctx)
    bad = gpu_count_check(ctx, n, 2)
    if bad:
        return bad
    need = float(os.environ.get("ROCM_TEST_PROFILER_WARPX_DISK_GB") or DISK_GB)
    free = free_gb(ctx, ctx.work)
    if free is not None and free < need:
        return Verdict(BLOCKED, reason=f"{free:.0f} GB free in the work directory; the traced modes need {need:.0f} GB")
    steps = os.environ.get("ROCM_TEST_PROFILER_WARPX_STEPS", "2000")
    inp = ctx.path("warpx_plasma.in")
    write(ctx, inp, warpx_plasma())
    rank = [ctx.node.python, drivers(ctx, "rank_exec.py"), "--gpus", ",".join(visible_gpus(ctx)[:n]), "--"]
    mpi = mpirun_cmd(mpirun, n, ["--bind-to", "none"])
    modes = ["none", "kernel", "sys", "sys_inline"]
    hpcrun = which(ctx, "hpcrun")
    hpctk = ""
    if hpcrun:
        modes.append("hpctk")
    else:
        hpctk = "not_installed"
    ev = {"ranks": n, "steps": steps}

    def job(m: str, r: int) -> dict:
        t = ctx.path(f"t_{m}_{r}")
        pre: list[str] = []
        csv = ["--output-format", "csv", "-d", f"{t}/%rank%", "-o", "run", "--"]
        if m == "kernel":
            pre = [ctx.rocprofv3, "--kernel-trace", *csv]
        elif m == "sys":
            pre = [ctx.rocprofv3, "--sys-trace", *csv]
        elif m == "sys_inline":
            pre = [ctx.rocprofv3, "--sys-trace", "--hip-graph-trace", "False", "--hip-event-trace", "False", *csv]
        elif m == "hpctk":
            pre = [hpcrun, "-e", "gpu=amd", "-o", f"{t}/hpctoolkit"]
        app = [x, inp, f"max_step={steps}", "amrex.the_arena_is_managed=0"]
        wd = ctx.path(f"w_{m}_{r}")  # WarpX writes its diagnostics into the working directory: one per job, removed
        ctx.sh(f"mkdir -p {wd}")
        rr = ctx.run([*mpi, *rank, *pre, *app], cwd=wd, timeout=5400, env=MPI_ENV, label=f"{m}_{r}")
        j = {
            "mode": m,
            "round": r,
            "rc": rr.rc,
            "step_s": step_s(rr.output),
            "steps": ",".join(f"{v:.6g}" for v in step_times(rr.output)),
        }
        if m in ("kernel", "sys", "sys_inline"):
            j["ranks_with_kernels"] = records(ctx, "ranks_with_kernels", t).get("ranks")
        ctx.rm(t, wd)
        ctx.log(f"{m} round {r}: rc={j['rc']} step_s={j['step_s']} ranks_with_kernels={j.get('ranks_with_kernels')}")
        return j

    once = [m for m in modes if m not in ("none", *LIMITS)]
    _, v = hpc_rounds(
        ctx.log, tuple(LIMITS), once, job, lambda js: judge(n, js, ev, hpctk), tag="warpx", default_rounds=3
    )
    return v
