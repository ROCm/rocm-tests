# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Peak host memory per profiling mode (measurement).

Maximum resident set size of the profiled process tree (wait4, as /usr/bin/time %M) on feat_app: no profiler, kernel
trace, system trace, host-trap PC sampling with one GPU visible, thread trace and SPM (the last three where the GPU
supports them). Host-trap PC sampling with every GPU of the node visible is its own case
(rpo_58_host_memory_pcs_all_gpus: no profiler and that mode), which holds every GPU: a one-GPU case must not open the
GPUs given to other tests. Passes when every mode was measured (exit status 0 and a maximum resident set
size); the numbers are reported as metrics. The unprofiled run without a measurement is INFRA_ERROR, a profiled mode
without one (crash, abort, nothing measured) a new failure. The SPM mode takes one session of the node's per-boot SPM
budget first (``ProfilerNode.spm_budget``, shared by every SPM case; ROCM_TEST_PROFILER_SPM_MAX caps it, 0 allows
none; whether the count is per container is in the evidence): when the budget is used up (or its file cannot be
written) the SPM mode is not measured and the case is INCONCLUSIVE with that reason (the other modes' numbers are kept
as metrics), unless another mode already failed.
"""

from __future__ import annotations

from tests.common.profiler.hw_profile import supports
from tests.common.profiler.verdict import INCONCLUSIVE, PASS, UNSUPPORTED, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import DRIVERS, measurement_verdict, run_problem

PCS = [
    "--pc-sampling-beta-enabled",
    "--pc-sampling-unit",
    "time",
    "--pc-sampling-method",
    "host_trap",
    "--pc-sampling-interval",
    "1000",
]
OPTS = {
    "none": None,
    "kernel": ["--kernel-trace"],
    "sys": ["--sys-trace"],
    "pcs_1gpu": PCS,
    "pcs_all": PCS,
    "att": ["--att", "--kernel-include-regex", "k_scratch"],
    "spm": [
        "--spm-beta-enabled",
        "--spm",
        "SQ_WAVES",
        "--spm-sample-interval",
        "8192",
        "--spm-sample-interval-unit",
        "sclk_cycles",
    ],
}


ALL_GPUS_CASE = "rpo_58_host_memory_pcs_all_gpus"


def modes(hw: dict, every_gpu: bool = False) -> list[str]:
    """The modes of the one-GPU case, or (every_gpu) of the case that holds every GPU: no profiler and PC sampling with
    every GPU visible."""
    if every_gpu:
        return ["none", "pcs_all"] if supports("pcs_host_trap", hw) else ["none"]
    m = ["none", "kernel", "sys"]
    if supports("pcs_host_trap", hw):
        m.append("pcs_1gpu")
    if supports("att", hw):
        m.append("att")
    if supports("spm", hw):
        m.append("spm")
    return m


def run(ctx: CaseContext) -> Verdict:
    app = ctx.binaries["feat_app"]
    driver = ctx.staged_path(DRIVERS, "fidelity_driver.py")
    ev, metrics, problems, reported, not_measured = {}, {}, [], [], []
    hw = ctx.hw()
    every = ctx.case.id == ALL_GPUS_CASE
    if every and not supports("pcs_host_trap", hw):
        return Verdict(UNSUPPORTED, reason=f"host-trap PC sampling not supported on {hw.get('gfx')}")
    for m in modes(hw, every):
        if m == "spm":
            b = ctx.node.spm_budget("take", "profiler fidelity tests")
            ev["spm_budget"] = f"{b.get('count')}/{b.get('max')} container_local={b.get('container_local')}"
            if b.get("error"):
                not_measured.append(
                    f"spm mode not run: {b['error']} (set ROCM_TEST_PROFILER_SPM_BUDGET_FILE to a writable file)"
                )
                continue
            if not b.get("ok"):
                used = f"{b.get('count')}/{b.get('max')}"
                not_measured.append(f"spm mode not run: the SPM session budget of this boot is used ({used})")
                continue
        d = ctx.path(f"t_{m}")
        cmd = [app] if OPTS[m] is None else [ctx.rocprofv3, *OPTS[m], "-d", d, "-o", "run", "--", app]
        unset = ["--unset", "ROCR_VISIBLE_DEVICES"] if m == "pcs_all" else []
        _, r = ctx.node.python_script(
            driver,
            ["maxrss", "--timeout", "900", "--log", ctx.path(f"{m}.log"), *unset, "--", *cmd],
            timeout=1200,
            label=m,
            cwd=ctx.work,
        )
        kb = int(r.get("maxrss_kb") or 0)
        mb = kb // 1024
        why = f"killed ({r['killed']})" if r.get("killed") else ""
        problems.append(run_problem(m, profiled=m != "none", rc=r.get("rc"), value=kb or None, why=why))
        ctx.log(f"mode={m} rc={r.get('rc')} max_rss_mb={mb}")
        ev[f"{m}_mb"], ev[f"{m}_rc"] = mb, r.get("rc")
        if kb:
            metrics[f"host_memory_{m}_mb"] = float(mb)
        ctx.rm(d)
    v = measurement_verdict(
        [x for x in problems if x], evidence={**ev, "kind": "measurement"}, metrics=metrics, reported=reported
    )
    if v.status == PASS and not_measured:
        return Verdict(
            INCONCLUSIVE,
            reason="not measured: " + "; ".join(not_measured),
            evidence=v.evidence,
            metrics=metrics,
            reported=reported,
        )
    v.reported += not_measured
    return v
