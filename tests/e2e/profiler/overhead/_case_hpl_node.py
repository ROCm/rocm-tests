# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""HPL on every GPU (rocHPL, up to 8 ranks, P x Q grid, NB 512, N filling ROCM_TEST_PROFILER_HPL_FRAC of the GPU memory,
default 0.65, lowered in steps of 0.1 down to 0.3 while rocHPL cannot allocate the matrix).

ROCM_TEST_PROFILER_ROCHPL names rocHPL's build directory on the node (run_rochpl and mpirun_rochpl; not shipped: the
case skips without it). The profiler wraps the rochpl binary only, not the run_rochpl shell script (a patched copy of
run_rochpl in the work directory). Jobs, each limited to 3,600 s: unprofiled; every rank under rocprofv3 --kernel-trace
(CSV, per rank); rank 0 under rocprofv3 --pmc SQ_WAVES GRBM_GUI_ACTIVE, the other ranks unprofiled; site telemetry only
(every GPU's gpu_metrics read every 0.1 s). The unprofiled size probe is the discarded warm-up job; then the area's
rounds (``_mpi.hpc_rounds``): 5 rounds (ROCM_TEST_PROFILER_REPEATS) of the unprofiled, kernel-trace and telemetry jobs
in a seeded random order per round, 2 more while an interval straddles its limit; the counter job once after the rounds.
Oracle: every job passes HPL's residual check with a score; the kernel trace has records from every rank; the counter
job writes counter rows; GFLOPS under kernel trace within 5% and under telemetry within 0.5% of unprofiled: PASS when
the upper end of the paired interval is within the limit, FAIL when its lower end is above it, else INCONCLUSIVE. The
rank-0 counter job's GFLOPS is reported only. A failed unprofiled job (also an "HPL ERROR" in it or in the size probe)
is INFRA_ERROR; an "HPL ERROR" or non-zero exit in a profiled job is a finding. Ranks: the largest grid in GRIDS (2, 4
or 8 ranks) that fits on the test's GPUs; fewer than 2 GPUs is a TEST PLATFORM skip.
"""

from __future__ import annotations

import json
import math
import os
import posixpath
import re

from tests.common.profiler.verdict import INFRA_ERROR, UNSUPPORTED, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._mpi import fom_judge, hpc_rounds, mpirun_cmd, ompi_ucx, topo, which
from tests.e2e.profiler.overhead._util import drivers, gpu_count_check, ranks, records, tool_json

NB = 512
GRIDS = {8: (2, 4), 4: (2, 2), 2: (1, 2)}
LIMITS = {"kernel": 5.0, "telemetry": 0.5}


def grid_ranks(gpus: int) -> int:
    """Ranks of the largest grid in GRIDS that fits on *gpus* GPUs (at least 2 GPUs)."""
    return max(k for k in GRIDS if k <= gpus)


def n_for(frac: float, n: int, vram: int) -> int:
    x = math.sqrt(frac * n * vram / 8)
    return int(x / NB) * NB


def result(text: str, rc: int) -> dict:
    g = re.search(r"Final Score: *([0-9.e+]+) GFLOPS", text)
    return {
        "rc": rc,
        "passed": text.count("Residual Check: PASSED"),
        "failed": text.count("Residual Check: FAILED"),
        "gflops": g.group(1) if g else "",
    }


def judge(n: int, jobs: list[dict], ev: dict) -> Verdict:
    """jobs: {"mode" none|kernel|telemetry|counters, "round", "rc", "passed", "failed", "gflops", "hpl_error",
    "ranks_with_kernels" (kernel), "counter_rows" (counters)}; an "HPL ERROR" in an unprofiled job is INFRA_ERROR, in a
    profiled job a finding."""
    for j in jobs:
        p = []
        if j.get("hpl_error"):
            p.append(f"hpl_error={j['hpl_error']}")
        elif not (j["rc"] == 0 and j["passed"] >= 1 and j["failed"] == 0 and j["gflops"]):
            p.append(f"rc={j['rc']},passed={j['passed']}")
        elif j["mode"] == "kernel" and not (j.get("ranks_with_kernels") or 0) >= n:
            p.append(f"kernel_ranks_with_kernels={j.get('ranks_with_kernels')}")
        elif j["mode"] == "counters" and not (j.get("counter_rows") or 0) > 0:
            p.append("no_counter_rows")
        j["problems"], j["fom"] = p, j["gflops"]
    return fom_judge(jobs, LIMITS, ev=ev, reported_modes=("counters",))


def run(ctx: CaseContext) -> Verdict:  # noqa: C901 - size probe, then the jobs
    d = os.environ.get("ROCM_TEST_PROFILER_ROCHPL", "")
    if not d or not ctx.sh(f"test -x {d}/run_rochpl").ok:
        return Verdict(UNSUPPORTED, reason="set ROCM_TEST_PROFILER_ROCHPL to the rocHPL build directory on the node")
    mpi = tool_json(ctx, "hpl_tools.py", "mpi", f"{d}/mpirun_rochpl").get("mpi", "")
    if not mpi or not ctx.sh(f"test -x {mpi}").ok:
        mpi = which(ctx, "mpiexec")
    gpus = ranks(ctx)
    bad = gpu_count_check(ctx, gpus, 2)
    if bad:
        return bad
    n = grid_ranks(gpus)
    p, q = GRIDS[n]
    tp = topo(ctx)
    vram = min((x["mem_bank_bytes"] for x in tp.get("gpus", []) if x["mem_bank_bytes"] > 0), default=0)
    vram = vram or min(tp.get("vram_total") or [0])
    if not vram:
        return Verdict(INFRA_ERROR, reason="no GPU memory size in the KFD topology or mem_info_vram_total")
    frac = float(os.environ.get("ROCM_TEST_PROFILER_HPL_FRAC", "0.65"))
    big_n = n_for(frac, n, vram)
    args = ["--map-by", "node", "--rank-by", "slot", "--bind-to", "none"]
    if ctx.sh(f"{mpi} --version 2>/dev/null | grep -q open-mpi").ok and ompi_ucx(ctx, mpi):
        args = ["--mca", "pml", "ucx", "--mca", "btl", "^vader,tcp,openib,uct", *args]
    script = ctx.path("run_rochpl")
    if not tool_json(ctx, "hpl_tools.py", "patch", f"{d}/run_rochpl", script).get("patched"):
        return Verdict(INFRA_ERROR, reason="run_rochpl launch line not found")
    pmc_dir = ctx.path("pmc")
    pmc_prefix = f"{ctx.rocprofv3} --pmc SQ_WAVES GRBM_GUI_ACTIVE --output-format csv -d {pmc_dir} -o run --"

    def job(m: str, r: int = 0) -> dict:
        t = ctx.path(f"t_{m}_{r}")
        ctx.rm(t, pmc_dir)
        env = {"PROFILER_TEST_PROF_PREFIX": ""}
        wrap: list[str] = []
        if m == "kernel":
            env["PROFILER_TEST_PROF_PREFIX"] = (
                f"{ctx.rocprofv3} --kernel-trace --output-format csv -d {t}/%rank% -o run --"
            )
        elif m == "counters":
            wrap = [
                ctx.node.python,
                drivers(ctx, "rank_exec.py"),
                "--rank0-env",
                f"PROFILER_TEST_PROF_PREFIX={pmc_prefix}",
                "--",
            ]
        cmd = [
            *mpirun_cmd(mpi, n, args, ("PROFILER_TEST_PROF_PREFIX",)),
            *wrap,
            script,
            "-P",
            str(p),
            "-Q",
            str(q),
            "-N",
            str(big_n),
            "--NB",
            str(NB),
        ]
        if m == "telemetry":
            cmd = [ctx.node.python, drivers(ctx, "hpl_tools.py"), "telemetry", "--", *cmd]
        rr = ctx.run(cmd, cwd=ctx.work, timeout=3600, env=env, label=f"{m}_{r}")
        j = {"mode": m, "round": r, **result(rr.output, rr.rc)}
        e = re.search(r"HPL ERROR[^>]*>>>[^<]*", rr.output)
        j["hpl_error"] = re.sub(r"[^A-Za-z0-9.]", "_", e.group(0))[:120] if e else ""
        j["alloc_failed"] = "Device memory allocation failed" in rr.output
        if m == "kernel":
            j["ranks_with_kernels"] = records(ctx, "ranks_with_kernels", t).get("ranks")
        if m == "counters":
            j["counter_rows"] = records(ctx, "counter_rows", pmc_dir).get("rows")
        ctx.rm(t)
        ctx.log(f"{m} round {r}: {json.dumps(j)}")
        return j

    while True:
        r = job("none")
        if not r["alloc_failed"]:
            break
        ctx.log(f"N={big_n} (fill {frac}) does not fit")
        frac = round(frac - 0.1, 2)
        if frac < 0.3:
            return Verdict(INFRA_ERROR, reason="rocHPL cannot allocate even at fill 0.3", evidence={"ranks": n})
        big_n = n_for(frac, n, vram)
    if r["hpl_error"]:
        return Verdict(INFRA_ERROR, reason=f"rocHPL error: {r['hpl_error']}", evidence={"ranks": n, "N": big_n})
    ev = {
        "ranks": n,
        "gpus": gpus,
        "grid": f"{p}x{q}",
        "N": big_n,
        "NB": NB,
        "hbm_fill": frac,
        "mpi": posixpath.basename(mpi),
    }
    _, v = hpc_rounds(ctx.log, tuple(LIMITS), ("counters",), job, lambda js: judge(n, js, ev), tag="hpl", warmup=())
    return v
