# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""KFD event records under a page-fault storm.

feat_app's managed-memory phase with HSA_XNACK=1 under --kfd-trace --kfd-dropped-events-trace (rocpd). The reference is
the driver's own count: calls of kfd_smi_event_page_fault_start (the function that emits each KFD page-fault event) for
this process, counted with bpftrace when the node has it and root or passwordless sudo (the application waits on a gate
file, so its pid is known before the probe starts). Oracle: KFD page-fault records are present; with a reference they
match it within 10% or the difference appears as dropped-event records. Without a reference the presence check alone
decides; a probe that saw no fault of the process is INCONCLUSIVE. The profiled run must exit 0 (a non-zero exit, a
signal or no exit status is a new failure, also with complete records) and its databases must be readable.
"""

from __future__ import annotations

from tests.common.profiler.hw_profile import supports
from tests.common.profiler.verdict import INCONCLUSIVE, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import DRIVERS, check, driver_exit, read_problem, with_problems


def judge(pf: int, dropped: int, ref: int | None, pid: int) -> tuple[str, str]:
    """('pass' / 'fail' / 'inconclusive', reason)."""
    if pf <= 0:
        return "fail", "no_page_fault_records"
    if ref is None:
        return "pass", "no_reference_count"
    if ref == 0:
        return "inconclusive", f"the probe saw no faults of pid {pid} (reference not usable)"
    if dropped > 0 or 0.9 * ref <= pf <= 1.1 * ref:
        return "pass", ""
    return "fail", "records_differ_from_driver_count_without_dropped_events"


def run(ctx: CaseContext) -> Verdict:
    hw = ctx.hw()
    if not supports("xnack", hw):
        return Verdict(UNSUPPORTED, reason=f"XNACK (GPU page-fault retry) not supported on {hw.get('gfx')}")
    d = ctx.path("t")
    cmd = [
        ctx.rocprofv3,
        "--kfd-trace",
        "--kfd-dropped-events-trace",
        "-d",
        d,
        "-o",
        "run",
        "--",
        ctx.binaries["feat_app"],
    ]
    _, r = ctx.node.python_script(
        ctx.staged_path(DRIVERS, "fidelity_driver.py"),
        ["fault", "--seconds", "30", "--go", ctx.path("go"), "--log", ctx.path("run.log"), "--", *cmd],
        timeout=900,
        label="fault_storm",
        cwd=ctx.work,
    )
    c = check(ctx, "kfd_regions", d, "KFD_PAGE_FAULT%", "%DROPPED%")
    pf, dr, ref = int(c.get("KFD_PAGE_FAULT%", 0)), int(c.get("%DROPPED%", 0)), r.get("ref")
    ctx.rm(d)
    ctx.log(f"kfd_page_fault_records={pf} dropped_event_records={dr} bpftrace_vm_faults={ref} probe={r.get('probe')}")
    ev = {
        "rc": r.get("rc"),
        "kfd_page_fault_records": pf,
        "dropped_records": dr,
        "reference_faults": ref,
        "probe": r.get("probe"),
    }
    problems = [driver_exit(r, "fault_storm"), read_problem("fault_storm", c)]
    state, why = judge(pf, dr, ref, int(r.get("pid") or 0))
    if state == "inconclusive":
        return with_problems(Verdict(INCONCLUSIVE, reason=why, evidence=ev), problems)
    if state == "fail":
        v = Verdict.from_findings([Finding("", why, f"records={pf} dropped={dr} reference={ref}")], evidence=ev)
        return with_problems(v, problems)
    if why:
        ev["note"] = why
    return with_problems(Verdict.from_findings([], evidence=ev), problems)
