# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Laghos (MFEM, Lagrangian hydrodynamics) with Caliper built in, on every GPU of the node, in one of two memory
variants (the case's argument): Sedov blast 3D, ROCM_TEST_PROFILER_LAGHOS_RS serial refinements (default 2), t_final
0.6, partial assembly. The metric is Laghos's own "Major kernels total time" (the timed solver work).

  apu   MI300A with unified memory: MFEM device hip:uvm, HSA_XNACK=1 (any other GPU: TEST PLATFORM skip)
  dgpu  any discrete Instinct (CDNA) GPU with explicit device memory: MFEM device hip, XNACK as the node has it

ROCM_TEST_PROFILER_LAGHOS names a Laghos built with Caliper on the node for the node's GPU target (its
data/cube01_hex.mesh next to it; not shipped: the case skips without it). The tests do not build it; the build used for
gfx942 (MI300X, MI325X and MI300A share the target) is: Caliper (``-DWITH_MPI=On -DWITH_ROCPROFILER=On``), Adiak
(``-DENABLE_MPI=On -DBUILD_SHARED_LIBS=On``), hypre 2.31.0 (``./configure CC=mpicc CXX=mpicxx --disable-fortran``),
METIS 4.0.3, MFEM (``make phip HIP_ARCH=gfx942 HIP_DIR=<rocm> MPICXX=mpicxx``; Laghos needs fem/qinterp from after MFEM
4.8) and Laghos (``make MFEM_DIR=../mfem CALIPER_DIR=<caliper> ADIAK_DIR=<adiak>``), with the MPI in PATH. Rank i runs
on GPU i, bound to its NUMA node when there are as many NUMA nodes as ranks. Modes: unprofiled (Caliper compiled in,
CALI_CONFIG unset); Caliper on (runtime-report with call counts); all three of the scenario (Caliper on and forwarding
its regions as ROCTx ranges, every rank under rocprofv3 --marker-trace, every GPU's gpu_metrics read every 0.1 s); two
rocprofiler-sdk clients in one process (rocprofv3 --kernel-trace --memory-copy-trace and Caliper's GPU activity tracing,
rocm.gputime); Caliper's GPU activity tracing alone. The area's rounds (``_rounds.run_rounds``): one discarded
unprofiled warm-up run, then at least 3 rounds (ROCM_TEST_PROFILER_REPEATS raises the minimum) of the five modes in a
seeded random order per round, up to 5 while an interval straddles its limit. Each job is limited to 1,800 s.
Oracle: an unprofiled run that fails is INFRA_ERROR; every profiled run exits 0 (else ``run_failed``) and every run
ends with the same energy as the first; Caliper's report is present (with GPU time where asked) and
its calls agree over ranks; rocprofv3 records from every rank; the ROCTx ranges per rank and region equal Caliper's call
counts (the loop region is one range); Caliper's activity records on rank 0 equal rocprofv3's kernel and copy records on
rank 0, and equal what Caliper records without rocprofv3. Time against unprofiled: Caliper on within 2%, all three
within 5%: PASS when the upper end of the paired interval is within the limit, FAIL when its lower end is above it,
else INCONCLUSIVE; the two-client and Caliper-GPU modes are reported only. Needs at least 2 GPUs.
"""

from __future__ import annotations

import os
import posixpath
import re
import statistics

from tests.common.profiler.verdict import INFRA_ERROR, UNSUPPORTED, Finding, Verdict, missing_tool
from tests.e2e.profiler import _rounds as rounds
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._mpi import app_path, mpirun_cmd, topo, which
from tests.e2e.profiler.overhead._util import (
    control_failed,
    drivers,
    exit_finding,
    gpu_count_check,
    nums,
    ranks,
    tool_json,
    visible_gpus,
)

MODES = ("none", "cali", "all3", "two_sdk", "cali_gpu")
LIMITS = {"cali": 2.0, "all3": 5.0}
# memory variant: MFEM device, environment
VARIANTS = {"apu": ("hip:uvm", {"HSA_XNACK": "1"}), "dgpu": ("hip", {})}
CALI = {
    "cali": "runtime-report(region.count)",
    "all3": "runtime-report(region.count),roctx",
    "two_sdk": "runtime-report(rocm.gputime)",
    "cali_gpu": "runtime-report(rocm.gputime)",
}


def median(values) -> float | None:
    """Median with the mean of the two middle values for an even count (this case's definition)."""
    v = nums(values)
    return statistics.median(v) if v else None


def solver(text: str) -> tuple[str, str]:
    """(Major kernels total time, |e| of the last step line)."""
    tt = re.search(r"^Major kernels total time \(seconds\): *([0-9.]*)", text, re.M)
    steps = [x for x in text.splitlines() if x.startswith("step")]
    e = re.search(r"\|e\| = *([0-9.e+-]*)", steps[-1]) if steps else None
    return (tt.group(1) if tt else ""), (e.group(1) if e else "")


def judge_run(m: str, tag: str, r: dict, n: int, state: dict) -> list[str]:  # noqa: C901 - the per-mode checks
    """Checks of one job (state carries the first energy and Caliper's rank-0 record count)."""
    bad: list[str] = []
    if not (r["rc"] == 0 and r["tt"]):
        return [f"{tag}:rc={r['rc']}"]
    state.setdefault("times", {}).setdefault(m, []).append(r["tt"])
    if state.get("energy") is None:
        state["energy"] = r["energy"]
    elif r["energy"] != state["energy"]:
        bad.append(f"{tag}_energy_{r['energy']}_vs_{state['energy']}")
    if m == "none":
        return bad
    c = r.get("check", {})
    if c.get("report") != 1:
        bad.append(f"{tag}_no_caliper_report")
    if c.get("calls_differ_by_rank"):
        bad.append(f"{tag}_caliper_calls_differ_by_rank:{c['calls_differ_by_rank']}")
    if m in ("all3", "two_sdk") and c.get("ranks") != n:
        bad.append(f"{tag}_rocprofv3_ranks={c.get('ranks')}_of_{n}")
    if m == "all3" and not (c.get("marker_mismatch") == "none" and (c.get("regions") or 0) > 0):
        bad.append(f"{tag}_marker_ranges_vs_caliper_calls:{c.get('marker_mismatch')}")
    if m == "two_sdk":
        if c.get("ranks_with_kernels") != n:
            bad.append(f"{tag}_ranks_with_kernels={c.get('ranks_with_kernels')}")
        if str(c.get("cali_records_r0")) != str(c.get("rocprofv3_records_r0")):
            bad.append(f"{tag}_caliper_{c.get('cali_records_r0')}_vs_rocprofv3_{c.get('rocprofv3_records_r0')}")
    if m in ("two_sdk", "cali_gpu"):
        if not float(c.get("cali_gpu_s") or 0) > 0:
            bad.append(f"{tag}_caliper_gpu_time_0")
        if state.get("r0") is None:
            state["r0"] = c.get("cali_records_r0")
        elif c.get("cali_records_r0") != state["r0"]:
            bad.append(f"{tag}_caliper_records_r0_{c.get('cali_records_r0')}_vs_{state['r0']}")
    return bad


def conclude(bad: list[str], jobs: list[dict], ev: dict, exits: list[Finding] | None = None) -> Verdict:
    """jobs: {"mode", "round", "rc", "tt"} of every run (warm-up excluded); exits: failed exit-status checks of the
    profiled jobs (``_util.exit_finding``)."""
    ok = [j for j in jobs if j["rc"] == 0 and nums([j["tt"]])]
    ev = dict(ev, solver_s=median(j["tt"] for j in ok if j["mode"] == "none"))
    comps = {
        "caliper": rounds.evaluate(ok, "none", "cali", "tt", LIMITS["cali"]),
        "all_three": rounds.evaluate(ok, "none", "all3", "tt", LIMITS["all3"]),
    }
    reported = []
    for m, name in (("two_sdk", "two_sdk_clients"), ("cali_gpu", "caliper_gpu")):
        c = rounds.evaluate(ok, "none", m, "tt", None)
        ev.update(rounds.evidence(name, c))
        reported.append(f"{name}: {c['text']} (reported only)")
    findings = [*(exits or ()), *(Finding("", "failed", x) for x in bad)]
    return rounds.conclude(findings, comps, evidence_=ev, reported=reported)


def judge(jobs: list[dict], n: int, ev: dict) -> Verdict:
    """The verdict of the jobs so far (*ev*: the case's evidence, updated): a failed unprofiled job is INFRA_ERROR; a
    profiled job that exits non-zero is ``run_failed``; then each job's checks (``judge_run``) and the comparisons."""
    ctl = control_failed(jobs, ok=lambda j: bool(j["tt"]))
    if ctl is not None:
        ctl.evidence = dict(ev)
        return ctl
    state: dict = {}
    bad: list[str] = []
    exits: list[Finding] = []
    for j in jobs:
        f = exit_finding(j["rc"], f"{j['mode']}_{j['round']}") if j["mode"] != "none" else None
        if f is not None:
            exits.append(f)
            continue
        bad += judge_run(j["mode"], f"{j['mode']}_{j['round']}", j, n, state)
        c = j.get("check", {})
        if j["mode"] == "all3" and "regions" not in ev:
            ev["regions"] = c.get("regions")
        if j["mode"] == "two_sdk" and "kernel_records_r0" not in ev:
            ev["kernel_records_r0"], ev["caliper_records_r0"] = c.get("rocprofv3_records_r0"), c.get("cali_records_r0")
    ev["energy"] = state.get("energy")
    return conclude(bad, jobs, ev, exits)


def run(ctx: CaseContext) -> Verdict:  # noqa: C901 - rounds of five modes and their settings
    variant = ctx.case.args[0] if ctx.case.args else "apu"
    device, venv = VARIANTS[variant]
    lag = app_path(ctx, "ROCM_TEST_PROFILER_LAGHOS")
    if not lag:
        return Verdict(UNSUPPORTED, reason="set ROCM_TEST_PROFILER_LAGHOS to a Laghos built with Caliper on the node")
    hw = ctx.hw()
    names = ctx.sh(f"{ctx.node.rock_dir}/bin/rocminfo 2>/dev/null | grep 'Marketing Name:'").stdout
    apu = "MI300A" in names if names.strip() else bool(hw.get("apu"))
    if variant == "apu" and not apu:
        return Verdict(UNSUPPORTED, reason="needs an APU (MI300A) for unified memory")
    if variant == "dgpu" and (apu or hw.get("family") != "cdna"):
        return Verdict(UNSUPPORTED, reason="needs a discrete Instinct GPU (explicit device memory)")
    mpirun = which(ctx, os.environ.get("ROCM_TEST_PROFILER_MPIRUN", "mpirun"))
    if not mpirun:
        return missing_tool("the MPI launcher (mpirun)", rock=False, detail="not found on the node")
    mesh = posixpath.join(posixpath.dirname(lag), "data", "cube01_hex.mesh")
    if not ctx.sh(f"test -f {mesh}").ok:
        return Verdict(INFRA_ERROR, reason=f"no {mesh}")
    n = ranks(ctx)
    bad = gpu_count_check(ctx, n, 2)
    if bad:
        return bad
    rs = os.environ.get("ROCM_TEST_PROFILER_LAGHOS_RS", "2")
    numa_nodes = int(topo(ctx).get("numa_nodes") or 0)
    bind = ["--map-by", "numa", "--bind-to", "numa"] if numa_nodes >= n else ["--bind-to", "none"]
    rank = [ctx.node.python, drivers(ctx, "rank_exec.py"), "--gpus", ",".join(visible_gpus(ctx)[:n]), "--"]
    ev: dict = {"ranks": n, "rs": rs, "bind": bind[-1], "variant": variant, "mfem_device": device}

    def one(m: str, r: int) -> dict:
        tag = f"{m}_{r}"
        t = ctx.path(f"t_{tag}")
        env = dict(venv)
        exports = list(venv)
        if os.environ.get("DEBUG_CLR_AQL_DEV_QUEUE"):
            env["DEBUG_CLR_AQL_DEV_QUEUE"] = os.environ["DEBUG_CLR_AQL_DEV_QUEUE"]
            exports.append("DEBUG_CLR_AQL_DEV_QUEUE")
        if m in CALI:
            env.update(CALI_CONFIG=CALI[m], CALI_LOG_VERBOSITY="1")
            exports += ["CALI_CONFIG", "CALI_LOG_VERBOSITY"]
        pre: list[str] = []
        if m == "all3":
            pre = [ctx.rocprofv3, "--marker-trace", "-d", f"{t}/%rank%", "-o", "run", "--"]
        elif m == "two_sdk":
            pre = [ctx.rocprofv3, "--kernel-trace", "--memory-copy-trace", "-d", f"{t}/%rank%", "-o", "run", "--"]
        app = [lag, "-p", "1", "-dim", "3", "-m", mesh, "-rs", rs, "-tf", "0.6", "-pa", "-d", device, "-f"]
        cmd = [*mpirun_cmd(mpirun, n, bind, tuple(exports)), *rank, *pre, *app]
        if m == "all3":
            cmd = [ctx.node.python, drivers(ctx, "hpl_tools.py"), "telemetry", "--", *cmd]
        log = ctx.path(f"{tag}.log")
        rr = ctx.run(cmd, cwd=ctx.work, timeout=1800, env=env, log=log, label=tag)
        tt, energy = solver(rr.output)
        res = {"mode": m, "round": r, "rc": rr.rc, "tt": tt, "energy": energy}
        if m in CALI:
            res["check"] = tool_json(ctx, "caliper_check.py", log, t if pre else "-", "1" if m == "all3" else "0")
        ctx.rm(t)
        ctx.log(f"{m} round {r}: {res}")
        return res

    _, v = rounds.run_rounds(
        ctx.log,
        MODES,
        one,
        lambda js: judge(js, n, ev),
        warmup=("none",),
        tag=f"laghos_{variant}",
        min_rounds=max(rounds.MIN_ROUNDS, repeats(3)),
    )
    return v
