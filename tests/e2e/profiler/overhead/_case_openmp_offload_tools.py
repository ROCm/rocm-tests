# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""OpenMP-offload walker code on every GPU (up to 8 MPI ranks): omp_walkers (8 small target regions and a reduction per
step, an MPI_Allreduce per 10-step block), ROCM_TEST_PROFILER_OMP_STEPS steps (default 20,000, about 12 s), under
rocprofv3, OMPT tracing, rocprof-sys sampling and TAU.

Rank i uses the test's GPU i; ranks are spread evenly over the NUMA nodes when those divide the rank count. Jobs, each
limited to 2,400 s and run in their own output directory: unprofiled; every rank under rocprofv3 --kernel-trace (CSV);
under --kernel-trace --ompt-trace (OpenMP tool interface); under rocprof-sys-sample (call-stack sampling, rocpd output);
TAU (tau_exec -T rocm -rocm) when installed. Score-P is reported (it needs an instrumented build). The area's rounds
(``_mpi.hpc_rounds``): one discarded unprofiled warm-up job, then 3 rounds (ROCM_TEST_PROFILER_REPEATS) of the
unprofiled and the kernel-trace job in a seeded random order per round, 2 more while the interval straddles its limit;
the report-only tools once after the rounds.
Oracle: every job finishes with the unprofiled energy (relative difference below 1e-6); kernel records from every rank,
no rank holding fewer than 98% of the median rank's. A step is launch-bound (under a millisecond), so kernel-trace time
is judged against the cost per kernel dispatch of --kernel-trace measured in the same session (``_util.reference``, the
area's ``_reference_cost`` with api_overhead_bench's launch and stream-query loops): FAIL only when the added step
time's paired interval lies above twice kernels per rank per step x that cost, PASS when its upper end is
within it, else INCONCLUSIVE; the 5% tier limit is reported with its interval. A reference loop that fails without a
profiler is INFRA_ERROR, under it a failure. An unprofiled job that fails, or whose target regions ran on the host
(offloaded=0), is INFRA_ERROR; under a tool a host fallback is a FAIL. The overhead of OpenMP tracing, rocprof-sys
sampling and TAU is reported only; a failed job of rocprofv3 (--kernel-trace, --ompt-trace) or rocprof-sys is a FAIL
(``run_failed``; a --ompt-trace job that aborts with exit 134 and rocprofv3's out-of-order correlation id fatal line is
the known defect), a failed TAU job (third party) a reported line. Needs omp_walkers (amdclang and MPI at build time)
and at least 2 GPUs.
"""

from __future__ import annotations

import os
import re

from tests.common.profiler.node_helper import exit_status
from tests.common.profiler.verdict import FAIL, INFRA_ERROR, Finding, Verdict, missing_tool
from tests.e2e.profiler import _rounds as rounds
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._mpi import bind_ppr, hpc_rounds, mpirun_cmd, topo, which
from tests.e2e.profiler.overhead._util import (
    drivers,
    du_bytes,
    exit_finding,
    field,
    first_line,
    gpu_count_check,
    kernel_loss,
    med,
    num,
    rank_counts,
    ranks,
    records,
    reference,
    round2,
    visible_gpus,
)

LIMIT = 5.0
MPI_ENV = {"OMPI_MCA_btl": "self,vader", "OMPI_MCA_pml": "ob1"}
KNOWN_KEYS = ("ompt_trace_target_reduction_abort",)
# report-only third-party tools: a failed job is a reported line; a failed job of a ROCm tool (rocprofv3 --ompt-trace,
# rocprof-sys-sample) is a finding, known only on its defect's signature
THIRD_PARTY = ("tau",)
OMPT_ABORT = r"correlation_id\.cpp:[0-9]+\] pop_latest_correlation_id is happening out of order"
TOOL_SIGNATURES = {"ompt": (("ompt_trace_target_reduction_abort", OMPT_ABORT, (134,)),)}


def judge(n: int, jobs: list[dict], other: list[str], steps: int = 0, ref=None) -> Verdict:  # noqa: C901 - jobs, cost
    """jobs: {"mode" none|kernel|ompt|sample|tau, "round", "rc", "line", "per_rank" (kernel mode: kernel records per
    rank), "error_line"}; steps: steps per job; ref: the measured --kernel-trace reference
    (``_reference_cost.Reference``)."""
    bad, hostfb, e0 = [], [], None
    found: list[Finding] = []  # failed runs of rocprofv3 and rocprof-sys (judged like the gated modes)
    reported: list[str] = []
    ev: dict = {"ranks": n, "other": " ".join(other)}
    good = []
    for j in jobs:
        m, line, tag = j["mode"], j["line"], f"{j['mode']}_{j['round']}"
        if field(line, "offloaded") == "0":
            if m == "none":
                return Verdict(INFRA_ERROR, reason=f"OpenMP host fallback without a profiler ({tag})", evidence=ev)
            hostfb.append(tag)
            continue
        if m == "none" and (j["rc"] != 0 or not field(line, "step_ms_median")):
            why = exit_status.describe(j["rc"]) if j["rc"] != 0 else "exit 0 without a step time"
            return Verdict(INFRA_ERROR, reason=f"unprofiled job {tag} failed: {why}", evidence=ev)
        if j["rc"] != 0 or not field(line, "step_ms_median"):
            err = j.get("error_line") or ""
            if m in THIRD_PARTY:
                reported.append(
                    f"{m} (third-party, report-only) failed: {exit_status.describe(j['rc'])}, no step time; {err}"
                )
            else:
                ef = exit_finding(j["rc"], tag, text=err, known=TOOL_SIGNATURES.get(m, ()))
                found.append(ef or Finding(tag, "no_result", f"exit 0 without a step time; {err}"))
            continue
        e = num(field(line, "energy"))
        e0 = e if e0 is None else e0
        if e is None or e0 is None or abs(e - e0) > 1e-6 * abs(e0) + 1e-12:
            bad.append(f"{tag}_energy_{field(line, 'energy')}_vs_{e0}")
        if m == "kernel":
            bad += [f"{tag}_{p}" for p in kernel_loss(rank_counts(j.get("per_rank") or {}, n))]
        j["step"] = field(line, "step_ms_median")
        good.append(j)
    if hostfb:
        f = [Finding(m, "openmp_host_fallback_only_under_tool", "target regions ran on the host") for m in hostfb]
        return Verdict(
            FAIL, findings=f + found + [Finding("", "failed", b) for b in bad], evidence=ev, reported=reported
        )
    not_judged = []
    if ref is not None and ref.unmeasurable:
        not_judged.append(f"kernel_dispatch_cost ({ref.problem})")
    elif ref is not None and not ref.known and not ref.profiled_failed:
        return Verdict(INFRA_ERROR, reason=f"the kernel-trace reference loop: {ref.problem}", evidence=ev)
    elif ref is None or not ref.known:
        bad.append(
            f"kernel_reference_loop_failed_under_the_profiler: {ref.problem if ref is not None else 'not measured'}"
        )
    kj = [j for j in good if j["mode"] == "kernel"]
    kps = med((med(list(rank_counts(j.get("per_rank") or {}, n).values())) or 0) / steps for j in kj) if steps else None
    ev.update(step_ms=med(j["step"] for j in good if j["mode"] == "none"), energy=e0, kernels_per_step=kps)
    comps: dict[str, dict] = {}
    if ref is not None and ref.known and kps:
        ref_us = ref.cost_us(kps)
        comps["kernel_dispatch_cost"] = c = rounds.added_cost(
            good, "none", "kernel", "step", round(2e-3 * (ref_us or 0), 5)
        )
        ev["kernel_added_us_per_dispatch"] = round2(1e3 * c["point"] / kps) if c["point"] is not None else None
        ev["kernel_reference_us_per_dispatch"] = round2((ref_us or 0) / kps)
    elif not bad:
        bad.append(f"kernel trace gave no comparable step time or kernel count (kernels per step {kps})")
    tier = rounds.evaluate(good, "none", "kernel", "step", LIMIT)
    ev.update(rounds.evidence("kernel_tier", tier))
    reported.append(f"kernel: {tier['text']} against the {LIMIT}% tier limit (reported)")
    for m in ("ompt", "sample", "tau"):
        if any(j["mode"] == m for j in good):
            c = rounds.evaluate(good, "none", m, "step", None)
            ev.update(rounds.evidence(f"{m}_overhead", c))
            reported.append(f"{m}: {c['text']} (reported only)")
    return rounds.conclude(
        [*found, *(Finding("", "failed", x) for x in bad)],
        comps,
        evidence_=ev,
        reported=reported,
        not_judged=not_judged,
    )


# a failed job's cause, most specific first: a fatal log line of the tool (glog "F<mmdd> ..."), an assertion, a signal,
# an error line (the launcher's own "the job has been aborted" line is skipped)
ERROR_LINES = (r"^F[0-9]{4} ", r"Assertion|assert", r"Segmentation|signal [0-9]+|core dumped|fault", r"\berror\b")


def first_error(text: str) -> str:
    """The first line of *text* that names why the job failed, by ERROR_LINES order, else ''."""
    for rx in ERROR_LINES:
        for x in text.splitlines():
            if re.search(rx, x, re.I) and "Per user-direction" not in x:
                return x.strip()[:200]
    return ""


def run(ctx: CaseContext) -> Verdict:  # noqa: C901 - programs, reference, every job
    missing = ctx.missing_optional("omp_walkers")
    if missing is not None:
        return missing
    b = ctx.optional_program("omp_walkers")
    mpirun = which(ctx, "mpirun")
    if not mpirun:
        return missing_tool("the MPI launcher (mpirun)", rock=False, detail="not found on the node")
    bench = ctx.binaries["api_overhead_bench"]
    n = ranks(ctx)
    bad = gpu_count_check(ctx, n, 2)
    if bad:
        return bad
    ref = reference(ctx, ["--kernel-trace", "--output-format", "csv"], label="ref_kernel", bench=bench)
    steps = os.environ.get("ROCM_TEST_PROFILER_OMP_STEPS", "20000")
    mpi = mpirun_cmd(mpirun, n, bind_ppr(n, int(topo(ctx).get("numa_nodes") or 0)))
    rank = [ctx.node.python, drivers(ctx, "rank_exec.py"), "--gpus", ",".join(visible_gpus(ctx)[:n]), "--"]
    sample = os.path.join(os.path.dirname(ctx.rocprofv3), "rocprof-sys-sample")
    modes = ["none", "kernel", "ompt", "sample"]
    other: list[str] = []
    tau = which(ctx, "tau_exec")
    if tau:
        modes.append("tau")
    else:
        other.append("tau=not_installed")
    other.append("scorep=installed_needs_an_instrumented_build" if which(ctx, "scorep") else "scorep=not_installed")

    def job(m: str, r: int) -> dict:
        t = ctx.path(f"t_{m}_{r}")
        ctx.rm(t)
        ctx.sh(f"mkdir -p {t}")
        pre: list[str] = []
        if m == "kernel":
            pre = [ctx.rocprofv3, "--kernel-trace", "--output-format", "csv", "-d", f"{t}/%rank%", "-o", "run", "--"]
        elif m == "ompt":
            pre = [ctx.rocprofv3, "--kernel-trace", "--ompt-trace", "-d", f"{t}/%rank%", "-o", "run", "--"]
        elif m == "sample":
            pre = ["env", f"ROCPROFSYS_OUTPUT_PATH={t}", "ROCPROFSYS_USE_ROCPD=1", sample, "--"]
        elif m == "tau":
            pre = [tau, "-T", "rocm", "-rocm"]
        rr = ctx.run([*mpi, *rank, *pre, b, steps], cwd=t, timeout=2400, env=dict(MPI_ENV), label=f"{m}_{r}")
        j = {"mode": m, "round": r, "rc": rr.rc, "line": first_line(rr.output, "OMPW")}
        if rr.rc != 0:
            sig = re.search(rf"^.*{OMPT_ABORT}.*$", rr.output, re.M) if m == "ompt" else None
            j["error_line"] = sig.group(0).strip()[:200] if sig else first_error(rr.output)
        if m == "kernel":
            j["per_rank"] = records(ctx, "rank_kernels", t).get("per_dir", {})
        if m == "ompt":
            j["ompt_dbs"] = ctx.sh(f"find {t} -name '*.db' | wc -l").stdout.strip()
        j["output_bytes"] = du_bytes(ctx, t)
        ctx.rm(t)
        ctx.log(f"{m} round {r}: {j}")
        return j

    once = [m for m in modes if m not in ("none", "kernel")]
    _, v = hpc_rounds(
        ctx.log, ("kernel",), once, job, lambda js: judge(n, js, other, int(steps), ref), tag="omp", default_rounds=3
    )
    return v
