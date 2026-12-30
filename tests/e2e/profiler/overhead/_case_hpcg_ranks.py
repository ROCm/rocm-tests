# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""HPCG on every GPU (up to 8 MPI ranks, rocHPCG): unprofiled, kernel trace on every rank, counters on rank 0.

ROCM_TEST_PROFILER_ROCHPCG names the rochpcg binary on the node (not shipped; the case skips without it);
ROCM_TEST_PROFILER_MPIRUN the launcher of the MPI it was built with (default mpirun; a UCX build of Open MPI runs
GPU-aware). Grid ROCM_TEST_PROFILER_HPCG_NX^3 per rank (default 192), timed phase ROCM_TEST_PROFILER_HPCG_SECONDS
(default 60). Ranks are spread evenly over the NUMA nodes when those divide the rank count. Jobs, each limited to 6 x
seconds + 3,600 s: unprofiled; every rank under rocprofv3 --kernel-trace (CSV, ``-d .../%rank%``); rank 0 under
``rocprof-compute profile --set launch_stats`` (single-pass counters), the other ranks unprofiled. The area's rounds
(``_mpi.hpc_rounds``): one discarded unprofiled warm-up job, then 5 rounds (ROCM_TEST_PROFILER_REPEATS) of the
unprofiled and the kernel-trace job in a seeded random order per round, 2 more while the interval straddles the limit;
the counter job once after the rounds.
Oracle: every job passes HPCG's own validation (no "INVALID RUN") with a figure of merit (Total GFLOP/s); the kernel
trace has records from every rank; the counter job writes counter rows; GFLOP/s under kernel trace within 5% of
unprofiled: PASS when the upper end of the paired interval is within it, FAIL when its lower end is above it, else
INCONCLUSIVE. The counter job's slowdown is reported only. rocprof-compute writes tens of GB for this job, so it runs
only with ROCM_TEST_PROFILER_HPCG_COUNTER_DISK_GB (default 40) GB free in the work directory (else it is left out and
reported), and a counter job that stops on a full disk is INFRA_ERROR. A failed unprofiled job is INFRA_ERROR, a
profiled job's non-zero exit ``run_failed`` (``_mpi.fom_judge``). Needs at least 2 GPUs.
"""

from __future__ import annotations

import json
import os
import re

from tests.common.profiler.verdict import INFRA_ERROR, UNSUPPORTED, Verdict, missing_tool
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._mpi import (
    app_path,
    bind_ppr,
    fom_judge,
    hpc_rounds,
    mpi_transport,
    mpirun_cmd,
    topo,
    which,
)
from tests.e2e.profiler.overhead._util import drivers, free_gb, gpu_count_check, ranks, records

LIMIT = 5.0


def figures(text: str) -> dict:
    tot = re.search(r"Total *= *([0-9.]+) GFlop", text)
    fin = re.search(r"Final *= *([0-9.]+) GFlop", text)
    return {
        "invalid": text.count("INVALID RUN"),
        "total_gflops": tot.group(1) if tot else "",
        "final_gflops": fin.group(1) if fin else "",
    }


COUNTER_DISK_GB = 40.0
DISK_FULL = re.compile(r"database or disk is full|No space left on device")


def judge(n: int, jobs: list[dict], ev: dict, reported: list[str] | None = None) -> Verdict:
    """jobs: {"mode" none|kernel|counters, "round", "rc", "invalid", "total_gflops", "disk_full", "ranks_with_kernels"
    (kernel), "counter_rows" (counters)}."""
    full = [f"{j['mode']}_{j['round']}" for j in jobs if j["rc"] != 0 and j.get("disk_full")]
    if full:
        return Verdict(INFRA_ERROR, reason=f"the work directory's disk filled up during: {','.join(full)}", evidence=ev)
    for j in jobs:
        p = []
        if not (j["rc"] == 0 and j["invalid"] == 0 and j["total_gflops"]):
            p.append(f"rc={j['rc']},invalid={j['invalid']}")
        elif j["mode"] == "kernel" and not (j.get("ranks_with_kernels") or 0) >= n:
            p.append(f"kernel_ranks_with_kernels={j.get('ranks_with_kernels')}")
        elif j["mode"] == "counters" and not (j.get("counter_rows") or 0) > 0:
            p.append("no_counter_rows")
        j["problems"], j["fom"] = p, j["total_gflops"]
    return fom_judge(jobs, {"kernel": LIMIT}, ev=ev, reported_modes=("counters",), reported=reported or [])


def run(ctx: CaseContext) -> Verdict:
    x = app_path(ctx, "ROCM_TEST_PROFILER_ROCHPCG")
    if not x:
        return Verdict(UNSUPPORTED, reason="set ROCM_TEST_PROFILER_ROCHPCG to a rochpcg binary on the node")
    mpirun = which(ctx, os.environ.get("ROCM_TEST_PROFILER_MPIRUN", "mpirun"))
    if not mpirun:
        return missing_tool("the MPI launcher (mpirun)", rock=False, detail="not found on the node")
    n = ranks(ctx)
    bad = gpu_count_check(ctx, n, 2)
    if bad:
        return bad
    sec = os.environ.get("ROCM_TEST_PROFILER_HPCG_SECONDS", "60")
    nx = os.environ.get("ROCM_TEST_PROFILER_HPCG_NX", "192")
    aware, margs, menv = mpi_transport(ctx, mpirun)
    rock = ctx.node.rock_dir
    env = {**menv, "ROCM_PATH": rock, "PYTHONPATH": f"{rock}/share/amd_smi"}
    mpi = mpirun_cmd(
        mpirun, n, [*margs, *bind_ppr(n, int(topo(ctx).get("numa_nodes") or 0))], ("ROCM_PATH", "PYTHONPATH")
    )
    rc_dir = ctx.path("rc")
    rank0 = json.dumps(
        [
            os.path.join(os.path.dirname(ctx.rocprofv3), "rocprof-compute"),
            "profile",
            "-n",
            "hpcg",
            "--no-roof",
            "--set",
            "launch_stats",
            "--",
        ]
    )
    need = float(os.environ.get("ROCM_TEST_PROFILER_HPCG_COUNTER_DISK_GB") or COUNTER_DISK_GB)
    free = free_gb(ctx, ctx.work)
    once = ["counters"]
    reported = []
    if free is not None and free < need:
        once = []
        reported.append(
            f"counters (rank 0, rocprof-compute) not run: {free:.0f} GB free in the work directory, needs {need:.0f}"
        )
    ev = {"ranks": n, "grid": f"{nx}^3", "seconds": sec, "gpu_aware_mpi": aware, "free_gb": free}

    def job(m: str, r: int) -> dict:
        t = ctx.path(f"t_{m}_{r}")
        if m == "counters":
            ctx.rm(rc_dir)
        pre: list[str] = []
        if m == "kernel":
            pre = [ctx.rocprofv3, "--kernel-trace", "--output-format", "csv", "-d", f"{t}/%rank%", "-o", "run", "--"]
        elif m == "counters":
            pre = [ctx.node.python, drivers(ctx, "rank_exec.py"), "--rank0", rank0, "--rank0-cwd", rc_dir, "--"]
        rr = ctx.run(
            [*mpi, *pre, x, nx, nx, nx, sec], cwd=ctx.work, timeout=int(sec) * 6 + 3600, env=env, label=f"{m}_{r}"
        )
        j = {"mode": m, "round": r, "rc": rr.rc, **figures(rr.output), "disk_full": bool(DISK_FULL.search(rr.output))}
        if m == "kernel":
            j["ranks_with_kernels"] = records(ctx, "ranks_with_kernels", t).get("ranks")
        if m == "counters":
            j["counter_rows"] = records(ctx, "counter_rows", rc_dir).get("rows")
        ctx.rm(t)
        ctx.log(f"{m} round {r}: {j}")
        return j

    _, v = hpc_rounds(ctx.log, ("kernel",), once, job, lambda js: judge(n, js, ev, reported), tag="hpcg")
    return v
