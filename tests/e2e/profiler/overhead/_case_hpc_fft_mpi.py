# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Distributed 2D FFT with MPI (hpc_fft_mpi, rocFFT): 8192 x 8192 complex grid, one slab per rank and GPU, transpose
through MPI_Alltoall staged in pinned host buffers, 40 transforms.

ROCM_TEST_PROFILER_MPI_RANKS ranks (default: every GPU of the test, at most 8); ranks are bound to their GPU's NUMA node
when the GPUs come in equal NUMA blocks in index order (unbound ranks cross sockets and make the transform time vary by
tens of percent). The area's rounds (``_rounds.run_rounds``): one discarded unprofiled warm-up run, then
ROCM_TEST_PROFILER_REPEATS rounds (default 5) of an unprofiled run and a ``rocprofv3 --kernel-trace`` run (CSV, one
trace directory per rank ``-d .../%rank%``) in a seeded random order per round, 2 more while the interval straddles the
limit; each run limited to 900 s. Oracle: an unprofiled run that fails or computes a wrong FFT is INFRA_ERROR; every
profiled run exits 0 (else ``run_failed``) with a correct FFT result; every profiled run writes one trace
per rank, all with the same number of kernel records; time per transform under kernel trace within 2% of unprofiled
(lightweight tier): PASS when the upper end of the paired interval is within it, FAIL when its lower end is above it,
else INCONCLUSIVE. Rank skew and the wall time added by trace writing are reported. Needs hpc_fft_mpi (MPI and rocFFT at
build time) and at least 2 GPUs.
"""

from __future__ import annotations

import os

from tests.common.profiler.verdict import UNSUPPORTED, Finding, Verdict, missing_tool
from tests.e2e.profiler import _rounds as rounds
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._mpi import bind_blocks, mpirun_cmd, topo, which
from tests.e2e.profiler.overhead._util import (
    control_failed,
    exit_finding,
    field,
    first_line,
    med,
    records,
    round2,
    visible_gpus,
)

LIMIT = 2.0


def trace_ok(per_dir: dict, np: int) -> bool:
    counts = set(per_dir.values())
    return len(per_dir) == np and len(counts) == 1 and next(iter(counts)) > 0


def judge(np: int, jobs: list[dict], extra: dict) -> Verdict:
    """jobs: {"mode" none|kernel, "round", "rc", "line", "wall_s", "per_dir" (kernel: kernel records per rank)}."""
    ctl = control_failed(jobs, ok=lambda j: field(j["line"], "check") == "ok")
    if ctl is not None:
        return ctl
    bad: list[Finding] = []
    for j in jobs:
        tag = f"{j['mode']}_{j['round']}"
        f = exit_finding(j["rc"], tag) if j["mode"] != "none" else None
        if f is not None:
            bad.append(f)
        elif field(j["line"], "check") != "ok":
            bad.append(Finding(tag, "check", f"check={field(j['line'], 'check')} rc={j['rc']}"))
        if j["mode"] == "kernel" and not trace_ok(j["per_dir"], np):
            per = j["per_dir"]
            bad.append(Finding(tag, "trace", f"trace_dirs={len(per)},counts={sorted(set(per.values()))}"))
        j["ms"] = field(j["line"], "ms_per_transform")
    by = {m: [j for j in jobs if j["mode"] == m] for m in ("none", "kernel")}
    ev = {
        "ranks": np,
        "ms_per_transform": med(j["ms"] for j in by["none"]),
        "kernel_ms_per_transform": med(j["ms"] for j in by["kernel"]),
        "skew_pct_none": med(field(j["line"], "skew_pct") for j in by["none"]),
        "skew_pct_kernel": med(field(j["line"], "skew_pct") for j in by["kernel"]),
        "wall_added_s": round2(
            (med(j["wall_s"] for j in by["kernel"]) or 0.0) - (med(j["wall_s"] for j in by["none"]) or 0.0)
        ),
        **extra,
    }
    comps = {"kernel_overhead": rounds.evaluate(jobs, "none", "kernel", "ms", LIMIT)}
    return rounds.conclude(bad, comps, evidence_=ev)


def run(ctx: CaseContext) -> Verdict:
    missing = ctx.missing_optional("hpc_fft_mpi")
    if missing is not None:
        return missing
    b = ctx.optional_program("hpc_fft_mpi")
    mpirun = which(ctx, "mpirun")
    if not mpirun:
        return missing_tool("the MPI launcher (mpirun)", rock=False, detail="not found on the node")
    gpus = visible_gpus(ctx)
    np = int(os.environ.get("ROCM_TEST_PROFILER_MPI_RANKS") or min(len(gpus), 8))
    if np < 2:
        return Verdict(UNSUPPORTED, reason=f"needs 2 GPUs, this test has {len(gpus)}")
    numa = {g["index"]: g["numa"] for g in topo(ctx).get("gpus", [])}
    bind = bind_blocks([numa.get(int(g), -1) for g in gpus[:np]])
    mpi = mpirun_cmd(mpirun, np, bind)
    n = max(rounds.MIN_ROUNDS, repeats(5))
    extra = {"binding": "_".join(bind)}

    def one(m: str, r: int) -> dict:
        d = ctx.path(f"t_{m}_{r}")
        pre = (
            []
            if m == "none"
            else [ctx.rocprofv3, "--kernel-trace", "-f", "csv", "-d", f"{d}/%rank%", "-o", "run", "--"]
        )
        rr = ctx.run([*mpi, *pre, b, "8192", "40"], cwd=ctx.work, timeout=900, label=f"{m}_{r}")
        line = first_line(rr.output, "FFT")
        per = records(ctx, "per_dir_kernels", d) if m == "kernel" else {}
        ctx.rm(d)
        ctx.log(f"{m} round {r}: {line} kernel_counts_per_rank={sorted(set(per.values()))}")
        return {"mode": m, "round": r, "rc": rr.rc, "line": line, "wall_s": rr.duration, "per_dir": per}

    _, v = rounds.run_rounds(
        ctx.log,
        ("none", "kernel"),
        one,
        lambda js: judge(np, js, extra),
        warmup=("none",),
        tag="fft",
        min_rounds=n,
        rounds_cap=n + 2,
    )
    return v
