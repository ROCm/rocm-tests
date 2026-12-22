# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""PC sampling and --pmc in one process (risky: run only on a host that can be power-cycled).

rocprofiler-sdk keeps PC sampling and counter collection out of one context because counter collection re-enables
clock gating, which can hang the GPU while PC sampling runs; the SDK documents the combination as unsupported. Oracle:
no hang and no new GPU fault lines in the kernel log; then the run is refused (the shared refusal rule,
``refusal_outcome``: a non-zero exit that is not a crash or time limit, a refusal message from rocprofv3 or the SDK, the
program did not run), or it exits 0 with exact counters. A run that is accepted with exact counters is reported (the
documented-unsupported combination ran), not judged; any other non-zero exit (a crash, also one with exact counters)
is a finding.
"""

from __future__ import annotations

from tests.common.profiler.node_helper.refusal import refusal_outcome
from tests.common.profiler.verdict import PASS, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler._counters import need_counters
from tests.e2e.profiler.perturbation._util import drive, gpus, need_feature, no_result, run_exits


def judge(res: dict) -> Verdict:
    c = res.get("counter") or {}
    ev = {"rc": res.get("rc"), "hung": res.get("hung"), "new_fault_lines": res.get("faults"), "counters": c}
    if res.get("faults") is None:
        ev["new_fault_lines"] = "not_checked (kernel log not readable)"
    if res.get("hung") or (res.get("faults") or 0) > 0:
        what = "hung" if res.get("hung") else "gpu_fault_lines"
        return Verdict.from_findings(
            [Finding("pmc_pcs", what, f"hung {res.get('hung')}, faults {res.get('faults')}")], evidence=ev
        )
    text = res.get("tail") or res.get("msg") or ""
    rf = refusal_outcome(res.get("rc"), text, program_ran=bool(res.get("ran")))
    if rf.refused:
        return Verdict(PASS, evidence={**ev, "refused": rf.message})
    exits, _ = run_exits([{"rc": res.get("rc"), "profiled": True, "where": "pmc_pcs", "text": text}])
    if exits:
        f = list(exits)
        if c.get("off_mode", 1) != 0:
            f.append(Finding("pmc_pcs", "counters_wrong_or_missing", f"rc {res.get('rc')}, SQ_WAVES summary {c}"))
        return Verdict.from_findings(f, evidence={**ev, "refusal_rule": rf.why})
    if c.get("off_mode", 1) == 0:
        return Verdict(
            PASS,
            reported=[
                "rocprofv3 ran PC sampling together with --pmc, which rocprofiler-sdk documents as unsupported; "
                "counters exact, no fault (not judged)"
            ],
            evidence=ev,
        )
    return Verdict.from_findings(
        [Finding("pmc_pcs", "counters_wrong_or_missing", f"rc {res.get('rc')}, SQ_WAVES summary {c}")], evidence=ev
    )


def run(ctx: CaseContext) -> Verdict:
    v = need_counters(ctx, "SQ_WAVES") or need_feature(ctx, "pcs_host_trap")
    if v:
        return v
    res, tail = drive(
        ctx, "pmc_pcs_one_process.py", {"bin": ctx.binaries["pmc_fixed"], "gpu": gpus(ctx)[0]}, timeout=1800
    )
    if res is None:
        return no_result("pmc_pcs_one_process.py", tail)
    return judge(res)
