# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""rocSHMEM host-stream API tracing (--rocshmem-trace) on two MPI ranks.

rocprofiler-sdk's rocSHMEM demo (built from the source the ROCm install ships, with the static rocSHMEM library) calls
each function of rocSHMEM's host-stream API table at least once. It runs on 2 ranks with mpirun (two GPUs), first
without a profiler (must succeed and make its rocSHMEM calls, else INFRA_ERROR), then under --rocshmem-trace
--kernel-trace with JSON output, one directory per rank. Oracle: the traced run exits 0 and writes readable output;
every rank has kernel records (a profiled rank without them is a failure: the rank was not traced) and rocSHMEM API
records for every function of the table the tool reports (at least 9). Without the demo (its source or rocSHMEM not
in this ROCm, no MPI) or without mpirun the case is a TEST PLATFORM skip. The launcher is
ROCM_TEST_PROFILER_ROCSHMEM_MPIRUN (else mpirun on PATH): the Open MPI the demo was built with, with the shared-memory
BTL vader (Open MPI 4).
"""

from __future__ import annotations

import os

from tests.common.profiler.command import join
from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict, missing_tool
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import check, read_problem, run_exit, with_problems

PROGRAM = "rocshmem-demo"
MPIRUN_ENV = "ROCM_TEST_PROFILER_ROCSHMEM_MPIRUN"
MCA = {"OMPI_MCA_btl": "self,vader", "OMPI_MCA_pml": "ob1"}
EXPORT = ("PATH", "LD_LIBRARY_PATH", "HSA_DISABLE_COREDUMP_ON_EXCEPTION", "OMPI_MCA_btl", "OMPI_MCA_pml")
MIN_FUNCTIONS = 9


def judge(rc: int, ranks: list[dict]) -> tuple[str, str]:
    """('PASS' | 'FAIL', reason); the traced run's exit status is also judged by run_exit (with its console)."""
    if rc != 0:
        return "FAIL", "traced_run_failed"
    if not ranks:
        return "FAIL", "no_trace_written"
    if any(r["kernels"] == 0 for r in ranks):
        return "FAIL", "a_traced_rank_has_no_kernel_records"
    if any(not (r["table"] >= MIN_FUNCTIONS and r["functions"] == r["table"]) for r in ranks):
        return "FAIL", "rocSHMEM_API_calls_missing_from_the_trace"
    return "PASS", ""


def run(ctx: CaseContext) -> Verdict:
    missing = ctx.missing_optional(PROGRAM)
    if missing is not None:
        return missing
    exe = ctx.optional_program(PROGRAM)
    launcher = os.environ.get(MPIRUN_ENV) or "mpirun"
    if not ctx.sh(f"command -v {join([launcher])}").ok:
        return missing_tool("mpirun (MPI)", rock=False, detail=f"not installed on the node ({MPIRUN_ENV}: {launcher})")
    rock = ctx.node.rock_dir
    env = {
        **MCA,
        "LD_LIBRARY_PATH": f"{rock}/lib:{rock}/lib/rocm_sysdeps/lib:{ctx.node.base_env.get('LD_LIBRARY_PATH', '')}",
    }
    mpirun = [launcher, "-np", "2", "--bind-to", "none"]
    if int(ctx.facts().get("euid", -1)) == 0:
        mpirun.append("--allow-run-as-root")
    for k in EXPORT:
        mpirun += ["-x", k]
    plain = ctx.run([*mpirun, exe], cwd=ctx.work, timeout=300, env=env, label="plain")
    if plain.rc != 0:
        return Verdict(INFRA_ERROR, reason=f"the demo fails without a profiler (rc {plain.rc})")
    if "no node-local rank" in plain.output or "no HIP devices" in plain.output:
        return Verdict(INFRA_ERROR, reason="the demo skipped its rocSHMEM calls (see the plain run)")
    d = ctx.path("t")
    rr = ctx.run(
        [
            *mpirun,
            ctx.rocprofv3,
            "--rocshmem-trace",
            "--kernel-trace",
            "-f",
            "json",
            "-d",
            f"{d}/%rank%",
            "-o",
            "run",
            "--",
            exe,
        ],
        cwd=ctx.work,
        timeout=300,
        env=env,
        label="traced",
    )
    res = check(ctx, "rocshmem", d)
    ranks = res.get("ranks", [])
    ctx.rm(d)
    ev = {"rc": rr.rc, "ranks": ranks}
    ctx.log(str(ev))
    status, why = judge(rr.rc, ranks)
    problems = [read_problem("traced", res)]
    if status == "FAIL":
        ex = run_exit(rr, "traced") if why == "traced_run_failed" else None
        f = ex if isinstance(ex, Finding) else Finding("traced", why, str(ranks))
        return with_problems(Verdict.from_findings([f], evidence=ev), problems)
    return with_problems(Verdict.from_findings([], evidence=ev), problems)
