# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""LAMMPS with Kokkos (HIP) on every GPU (up to 8 MPI ranks): Lennard-Jones melt with about 2 million atoms per GPU
(input written by the test, _inputs.lammps_lj, scaled to the rank count), ROCM_TEST_PROFILER_LAMMPS_STEPS steps (default
6,000, about 10 minutes on MI325X).

ROCM_TEST_PROFILER_LAMMPS names an lmp built with KOKKOS for HIP on the node (not shipped: the case skips without it);
ROCM_TEST_PROFILER_MPIRUN the MPI launcher (default mpirun; a UCX build of Open MPI runs GPU-aware). Rank i uses the
test's GPU i. Jobs, each limited to 7,200 s: unprofiled; every rank under rocprofv3 --kernel-trace (CSV, per rank);
every rank under --kernel-trace with --collection-period 90:30:100 (30 s windows every 2 minutes; a run whose
unprofiled loop ends before the first window ends, 120 s, leaves the periodic jobs not judged); rank 0 alone under
--kernel-trace, the other ranks unprofiled. The area's rounds (``_mpi.hpc_rounds``): one discarded unprofiled warm-up
job, then 3 rounds (ROCM_TEST_PROFILER_REPEATS) of the unprofiled, kernel-trace and periodic jobs in a seeded random
order per round, 2 more while an interval straddles its limit; the one-rank job once after the rounds.
Oracle: every job finishes with a performance line; kernel records from every profiled rank; timesteps per second under
kernel trace within 5% and with the periodic windows within 1% over the run (window tier) of unprofiled: PASS when the
upper end of the paired interval (``_rounds``) is within the limit, FAIL when its lower end is above it, else
INCONCLUSIVE. The
one-rank job's rate is reported. For the one-rank variant, the unprofiled ranks' MPI time (LAMMPS "Comm" average and
maximum) against the unprofiled job is reported. A failed periodic job also reports the profiler's teardown warnings
about omitted records (a known candidate cause, not judged as known). A failed unprofiled job is INFRA_ERROR, a
profiled job's non-zero exit ``run_failed`` (``_mpi.fom_judge``). Needs at least 2 GPUs.
"""

from __future__ import annotations

import json
import os
import re

from tests.common.profiler.verdict import UNSUPPORTED, Verdict, missing_tool
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._inputs import lammps_lj, write
from tests.e2e.profiler.overhead._mpi import app_path, fom_judge, hpc_rounds, mpi_transport, mpirun_cmd, which
from tests.e2e.profiler.overhead._util import drivers, gpu_count_check, ranks, records, visible_gpus

XYZ = {8: ("8", "8", "16"), 4: ("8", "8", "8"), 2: ("8", "8", "4")}
LIMITS = {"kernel": 5.0, "period": 1.0}
PERIOD = (90, 30, 100)  # --collection-period delay:duration:repeat in seconds
FIRST_WINDOW_END_S = PERIOD[0] + PERIOD[1]
TEARDOWN = re.compile(r"queue_interposition\.cpp:1033|Completion monitor retired")


def parse_log(text: str) -> dict:
    out = {"timesteps_per_s": "", "loop_s": "", "comm_avg_s": "", "comm_max_s": "", "atoms": ""}
    for line in text.splitlines():
        f = line.split()
        if line.startswith("Performance:"):
            for i in range(2, len(f)):
                if f[i].startswith("timesteps/s"):
                    out["timesteps_per_s"] = f[i - 1]
        elif line.startswith("Loop time of") and len(f) > 3:
            out["loop_s"] = f[3]
        elif line.startswith("Comm ") and len(f) > 6:
            out["comm_avg_s"], out["comm_max_s"] = f[4], f[6]
        elif not out["atoms"] and re.match(r"^Created [0-9]+ atoms", line):
            out["atoms"] = f[1]
    return out


def judge(n: int, jobs: list[dict], ev: dict) -> Verdict:
    """jobs: {"mode" none|kernel|period|one, "round", "rc", parse_log fields, "ranks_with_kernels" (profiled),
    "teardown_warnings" (period)}. When the unprofiled loop is shorter than the end of the first collection window,
    the periodic jobs are not judged (INCONCLUSIVE: the run ends before or inside the first window)."""
    ev = dict(ev)
    loops = [float(j["loop_s"]) for j in jobs if j["mode"] == "none" and j["rc"] == 0 and j.get("loop_s")]
    loop = sorted(loops)[len(loops) // 2] if loops else None
    short = loop is not None and loop < FIRST_WINDOW_END_S
    ev["loop_s_none"] = loop
    for j in jobs:
        p = []
        if not (j["rc"] == 0 and j["timesteps_per_s"]):
            p.append(f"rc={j['rc']}")
        elif short and j["mode"] == "period":
            pass
        elif j["mode"] != "none" and not (j.get("ranks_with_kernels") or 0) >= (1 if j["mode"] == "one" else n):
            p.append(f"{j['mode']}_ranks_with_kernels={j.get('ranks_with_kernels')}")
        if p and j["mode"] == "period":
            ev["period_teardown_warnings"] = j.get("teardown_warnings") or 0
            ev["period_note"] = "a lost launch under collection periods can hang collectives (candidate cause)"
        j["problems"], j["fom"] = p, j["timesteps_per_s"]
    none = [j for j in jobs if j["mode"] == "none" and not j["problems"]]
    one = [j for j in jobs if j["mode"] == "one" and not j["problems"]]
    if none:
        ev["comm_avg_max_s_none"] = f"{none[0].get('comm_avg_s')}/{none[0].get('comm_max_s')}"
    if one:
        ev["comm_avg_max_s_one_rank"] = f"{one[0].get('comm_avg_s')}/{one[0].get('comm_max_s')}"
    if short:
        why = (
            f"period: the unprofiled loop ({loop} s) ends before the first collection window ends "
            f"({FIRST_WINDOW_END_S} s; more steps with ROCM_TEST_PROFILER_LAMMPS_STEPS)"
        )
        gated = {m: lim for m, lim in LIMITS.items() if m != "period"}
        return fom_judge(jobs, gated, ev=ev, reported_modes=("one",), not_judged=[why])
    return fom_judge(jobs, LIMITS, ev=ev, reported_modes=("one",))


def run(ctx: CaseContext) -> Verdict:
    x = app_path(ctx, "ROCM_TEST_PROFILER_LAMMPS")
    if not x:
        return Verdict(
            UNSUPPORTED, reason="set ROCM_TEST_PROFILER_LAMMPS to an lmp built with KOKKOS for HIP on the node"
        )
    mpirun = which(ctx, os.environ.get("ROCM_TEST_PROFILER_MPIRUN", "mpirun"))
    if not mpirun:
        return missing_tool("the MPI launcher (mpirun)", rock=False, detail="not found on the node")
    n = ranks(ctx)
    bad = gpu_count_check(ctx, n, 2)
    if bad:
        return bad
    steps = os.environ.get("ROCM_TEST_PROFILER_LAMMPS_STEPS", "6000")
    xx, yy, zz = XYZ.get(n, ("8", "4", "4"))
    aware, margs, menv = mpi_transport(ctx, mpirun)
    deck = ctx.path("lj.in")
    write(ctx, deck, lammps_lj())
    gpus = ",".join(visible_gpus(ctx)[:n])
    mpi = mpirun_cmd(mpirun, n, [*margs, "--bind-to", "none"])
    rank = [ctx.node.python, drivers(ctx, "rank_exec.py"), "--gpus", gpus]
    ev = {"ranks": n, "steps": steps, "gpu_aware_mpi": aware}

    def job(m: str, r: int) -> dict:
        mm = m
        t = ctx.path(f"t_{m}_{r}")
        wrap = [*rank, "--"]
        if mm == "kernel":
            wrap += [ctx.rocprofv3, "--kernel-trace", "--output-format", "csv", "-d", f"{t}/%rank%", "-o", "run", "--"]
        elif mm == "period":
            wrap += [
                ctx.rocprofv3,
                "--kernel-trace",
                "--collection-period",
                ":".join(map(str, PERIOD)),
                "--output-format",
                "csv",
                "-d",
                f"{t}/%rank%",
                "-o",
                "run",
                "--",
            ]
        elif mm == "one":
            r0 = [ctx.rocprofv3, "--kernel-trace", "--output-format", "csv", "-d", f"{t}/0", "-o", "run", "--"]
            wrap = [*rank, "--rank0", json.dumps(r0), "--"]
        log = ctx.path(f"{m}_{r}.lammps.log")
        app = [
            x,
            "-k",
            "on",
            "g",
            "1",
            "-sf",
            "kk",
            "-pk",
            "kokkos",
            "neigh",
            "half",
            "newton",
            "on",
            "gpu/aware",
            aware,
            "-in",
            deck,
            "-var",
            "x",
            xx,
            "-var",
            "y",
            yy,
            "-var",
            "z",
            zz,
            "-var",
            "steps",
            steps,
            "-log",
            log,
        ]
        rr = ctx.run([*mpi, *wrap, *app], cwd=ctx.work, timeout=7200, env=menv, label=f"{m}_{r}")
        j = {"mode": m, "round": r, "rc": rr.rc, **parse_log(ctx.sh(f"cat {log} 2>/dev/null").stdout)}
        if mm != "none":
            j["ranks_with_kernels"] = records(ctx, "ranks_with_kernels", t).get("ranks")
        if mm == "period":
            j["teardown_warnings"] = len([ln for ln in rr.output.splitlines() if TEARDOWN.search(ln)])
        ctx.rm(t)
        ctx.log(f"{m} round {r}: {j}")
        if j.get("atoms"):
            ev["atoms"] = j["atoms"]
        return j

    _, v = hpc_rounds(
        ctx.log, tuple(LIMITS), ("one",), job, lambda js: judge(n, js, ev), tag="lammps", default_rounds=3
    )
    return v
