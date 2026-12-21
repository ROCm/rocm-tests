# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""rocprof-sys KFD events in its database.

feat_app (managed memory, HSA_XNACK=1) under rocprof-sys-run with rocpd output (ROCPROFSYS_USE_ROCPD=1) and the ROCm
domains hip, kernel, memory and kfd_events (``--rocm=hip,kernel,memory,kfd_events``: KFD events are an opt-in domain,
and a bare ``--rocm`` replaces ROCPROFSYS_ROCM_DOMAINS with the default domains). Oracle: a rocpd database is written
and holds KFD page-fault or page-migration records (rocprof-sys region categories rocm_kfd_page_fault,
rocm_kfd_page_migrate and their rocm_kfd_event_* forms; KFD_* as rocprofv3 names them is counted too). The workload
makes GPU page faults only with XNACK: TEST PLATFORM skip on GPUs without it, and without rocprof-sys in --rock-dir.
rocprof-sys-run must exit 0 (a non-zero exit or a signal is a new failure, also when the database has the records) and
its databases must be readable.
"""

from __future__ import annotations

from tests.common.profiler.command import join
from tests.common.profiler.hw_profile import supports
from tests.common.profiler.verdict import UNSUPPORTED, Finding, Verdict, missing_tool
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import check, read_problem, run_exit, with_problems

ROCM = "--rocm=hip,kernel,memory,kfd_events"
PATTERNS = ("rocm_kfd_%page_fault%", "rocm_kfd_%page_migrate%", "KFD_PAGE_FAULT%", "KFD_PAGE_MIGRATE%")


def kfd_records(counts: dict) -> int:
    return sum(int(counts.get(p, 0)) for p in PATTERNS)


def run(ctx: CaseContext) -> Verdict:
    hw = ctx.hw()
    if not supports("xnack", hw):
        return Verdict(UNSUPPORTED, reason=f"XNACK (GPU page-fault retry) not supported on {hw.get('gfx')}")
    rs = f"{ctx.node.rock_dir}/bin/rocprof-sys-run"
    if not ctx.sh(f"test -x {join([rs])}").ok:
        return missing_tool("rocprof-sys-run", rock=True, detail=f"no {rs}")
    d = ctx.path("rs")
    env = {"HSA_XNACK": "1", "ROCPROFSYS_USE_ROCPD": "1", "ROCPROFSYS_OUTPUT_PATH": d}
    rr = ctx.run([rs, ROCM, "--", ctx.binaries["feat_app"]], cwd=ctx.work, timeout=600, env=env, label="run")
    c = check(ctx, "kfd_regions", d, *PATTERNS)
    ctx.rm(d)
    k = kfd_records(c)
    ctx.log(f"rc={rr.rc} kfd_records={k} dbs={c.get('dbs')} by_category={c}")
    ev = {"rc": rr.rc, "kfd_records": k}
    problems = [run_exit(rr, "run"), read_problem("run", c)]
    if not c.get("dbs"):
        v = Verdict.from_findings([Finding("", "no_rocpd_database", f"rc {rr.rc}")], evidence=ev)
    else:
        v = Verdict.from_findings([] if k > 0 else [Finding("", "no_KFD_records", f"rc {rr.rc}")], evidence=ev)
    return with_problems(v, problems)
