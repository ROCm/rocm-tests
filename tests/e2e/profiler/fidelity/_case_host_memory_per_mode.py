# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Peak host memory per profiling mode (measurement).

Maximum resident set size of the profiled process tree (wait4, as /usr/bin/time %M) on feat_app: no profiler, kernel
trace, system trace, host-trap PC sampling with one GPU visible and with every GPU visible, thread trace and SPM (the
last three where the GPU supports them). Passes when every mode was measured (exit status 0 and a maximum resident set
size); the numbers are reported as metrics. The unprofiled run without a measurement is INFRA_ERROR, a profiled mode
without one (crash, abort, nothing measured) a new failure. The SPM mode takes one session of the node's per-boot SPM
budget first (``ProfilerNode.spm_budget``, shared by every SPM case; ROCM_TEST_PROFILER_SPM_MAX caps it, 0 allows
none): when the budget is used up the SPM mode is left out and reported.
"""

from __future__ import annotations

from tests.common.profiler.hw_profile import supports
from tests.common.profiler.verdict import Verdict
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


def modes(hw: dict) -> list[str]:
    m = ["none", "kernel", "sys"]
    if supports("pcs_host_trap", hw):
        m += ["pcs_1gpu", "pcs_all"]
    if supports("att", hw):
        m.append("att")
    if supports("spm", hw):
        m.append("spm")
    return m


def run(ctx: CaseContext) -> Verdict:
    app = ctx.binaries["feat_app"]
    driver = ctx.staged_path(DRIVERS, "fidelity_driver.py")
    ev, metrics, problems, reported = {}, {}, [], []
    hw = ctx.hw()
    for m in modes(hw):
        if m == "spm":
            b = ctx.node.spm_budget("take", "profiler fidelity tests")
            if b.get("error"):
                reported.append(
                    f"spm mode not run: {b['error']} (set ROCM_TEST_PROFILER_SPM_BUDGET_FILE to a writable file)"
                )
                continue
            if not b.get("ok"):
                used = f"{b.get('count')}/{b.get('max')}"
                reported.append(f"spm mode not run: the SPM session budget of this boot is used ({used})")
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
    return measurement_verdict(
        [x for x in problems if x], evidence={**ev, "kind": "measurement"}, metrics=metrics, reported=reported
    )
