# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Per-dispatch counters under queue oversubscription.

pmc_fixed (fixed SQ_WAVES per dispatch, 3,000 dispatches) runs under --pmc SQ_WAVES SQ_WAVES_SAVED SQ_WAVES_RESTORED
while two neighbour processes oversubscribe the hardware queues (GPU_MAX_HW_QUEUES=64, 4 streams of 64 x 256-thread
workgroups each). Oracle: the profiled run completes with every dispatch, and every dispatch whose SQ_WAVES differs from
the solo value has SQ_WAVES_RESTORED > 0 (preemption explains it). Two open counter behaviours are reported, not judged:

- ``counter_undercount_unpreempted`` (gfx9): an unpreempted dispatch (SAVED = RESTORED = 0) short of the solo value by
  at most one workgroup's waves (256 threads / wave size), at most 1 per 1,000 dispatches;
- ``counter_neighbour_waves_counted`` (RDNA, gfx1x): values above the solo value by a whole number of the neighbours'
  workgroups (256 threads / wave size), i.e. the neighbours' waves counted into the profiled dispatch.

Any other unexplained value (other amounts, more dispatches, a dispatch without SQ_WAVES) is a failure.
"""

from __future__ import annotations

from tests.common.profiler.verdict import INFRA_ERROR, PASS, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler._counters import need_counters
from tests.e2e.profiler.perturbation._util import drive, no_result, opt_app_verdict

N = 3000
WG_THREADS = 256  # pmc_fixed's and the neighbours' workgroup size


def classify(unexplained: list[dict], solo: float, dispatches: int, gfx: str, wave_size: int) -> dict:
    """Split the unexplained dispatches into the two report-only signatures and the rest."""
    wg = WG_THREADS // max(1, int(wave_size))
    under, neighbour, other = [], [], []
    for v in unexplained:
        x = v.get("SQ_WAVES")
        if x is None:
            other.append(v)
        elif gfx.startswith("gfx9") and 0 < solo - x <= wg and v.get("SQ_WAVES_SAVED", 0) == 0:
            under.append(v)
        elif gfx.startswith("gfx1") and x > solo and (x - solo) % wg == 0:
            neighbour.append(v)
        else:
            other.append(v)
    if len(under) > max(1, dispatches // 1000):
        other, under = other + under, []
    return {"under": under, "neighbour": neighbour, "other": other}


def judge(res: dict, gfx: str = "", wave_size: int = 64) -> Verdict:
    v = opt_app_verdict(res.get("opt_app"))
    if v:
        return v
    ev = {k: res.get(k) for k in ("rc", "dispatches", "solo_value", "off_value", "unexplained")}
    if not res.get("dispatches"):
        return Verdict(INFRA_ERROR, reason="no counter rows from the profiled run", evidence=ev)
    if not (res.get("rc") == 0 and res.get("done") and int(res["dispatches"]) >= N):
        return Verdict.from_findings(
            [
                Finding(
                    "pmc",
                    "profiled_run_incomplete",
                    f"rc {res.get('rc')}, DONE {res.get('done')}, " f"{res['dispatches']} of {N} dispatches",
                )
            ],
            evidence=ev,
        )
    solo, d = float(res["solo_value"]), int(res["dispatches"])
    c = classify(res.get("unexplained_values") or [], solo, d, gfx, wave_size)
    reported = []
    if c["under"]:
        vals = sorted({int(x["SQ_WAVES"]) for x in c["under"]})
        reported.append(
            f"counter_undercount_unpreempted: {len(c['under'])} of {d} dispatches read {vals} waves "
            f"(solo {solo:g}) without being preempted (not judged)"
        )
    if c["neighbour"]:
        ex = sorted({int(x["SQ_WAVES"] - solo) for x in c["neighbour"]})
        reported.append(
            f"counter_neighbour_waves_counted: {len(c['neighbour'])} of {d} dispatches above the solo value "
            f"by whole neighbour workgroups (excess {ex[:8]}{' ...' if len(ex) > 8 else ''}; not judged)"
        )
    ev.update(
        undercount_unpreempted=len(c["under"]),
        neighbour_waves_counted=len(c["neighbour"]),
        other=len(c["other"]),
        other_values=[x.get("SQ_WAVES") for x in c["other"][:8]],
    )
    if not c["other"]:
        return Verdict(PASS, reported=reported, evidence=ev)
    return Verdict.from_findings(
        [
            Finding(
                "pmc",
                "wrong_values_not_explained_by_preemption",
                f"{len(c['other'])} of {res.get('off_value')} off-value dispatches have no restored waves and match "
                f"neither reported signature (values {ev['other_values']})",
            )
        ],
        reported=reported,
        evidence=ev,
    )


def run(ctx: CaseContext) -> Verdict:
    v = need_counters(ctx, "SQ_WAVES", "SQ_WAVES_RESTORED", "SQ_WAVES_SAVED")
    if v:
        return v
    spec = {"pmc_fixed": ctx.binaries["pmc_fixed"], "opt_app": ctx.binaries["opt_app"]}
    res, tail = drive(ctx, "pmc_oversubscription.py", spec, timeout=1800)
    if res is None:
        return no_result("pmc_oversubscription.py", tail)
    hw = ctx.hw()
    return judge(res, hw.get("gfx", ""), int(hw.get("wave_size") or 64))
