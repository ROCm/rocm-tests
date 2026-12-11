# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Per-dispatch counters (rocprofv3 --pmc) in two processes on one GPU at the same time.

pmc_fixed launches 2,000 kernels of a fixed size, so SQ_WAVES is the same for every dispatch; both processes start
launching together (barrier file). SQ_WAVES_RESTORED is collected with it where the GPU has it: a process starting or
exiting on the GPU preempts the other's queues (by design on the same GPU), and a preempted dispatch counts its restored
waves again, as the ROCm counter reference documents; such a dispatch (SQ_WAVES - SQ_WAVES_RESTORED = solo value) is
reported, not counted as wrong. Oracle: in the pair on one GPU every other dispatch reports the solo value; the first
process must have all its dispatches (a refused second session may write nothing). A pair on two GPUs is reported as a
control when the case is given two GPUs.
"""

from __future__ import annotations

from tests.common.profiler.verdict import INFRA_ERROR, PASS, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler._counters import need_counters
from tests.e2e.profiler.perturbation._util import checked, drive, gpus, hw_counter, no_result

DISP = 2000
KEYS = ("n", "wrong", "explained", "unexplained", "xcc_share")


def judge(res: dict, disp: int = DISP, restored_counter: str = "") -> Verdict:
    ref = (res.get("solo") or {}).get("a", {}).get("mode")
    if ref is None:
        return Verdict(INFRA_ERROR, reason="no counter rows in the solo run")
    t = {k: sum(int((res.get(p) or {}).get(k, 0)) for p in ("pair_a", "pair_b")) for k in KEYS}
    ev = {
        "solo_value": ref,
        "pair_dispatches": t["n"],
        "pair_wrong": t["wrong"],
        "preempted_restored_waves": t["explained"],
        "pair_wrong_unexplained": t["unexplained"],
        "unexplained_xcc_share_multiples": t["xcc_share"],
        "restored_counter": restored_counter or "unavailable",
        "pair_rc": (res.get("pair") or {}).get("rc"),
    }
    if "two_gpus" in res:
        ev["two_gpu_offmode"] = res["two_gpus"].get("a", {}).get("off_mode")
    reported = []
    if t["n"] < disp:
        return Verdict.from_findings(
            [Finding("pair_same_gpu", "pair_recorded_fewer_dispatches_than_one_process", f"{t['n']} < {disp}")],
            evidence=ev,
        )
    if t["explained"] > 0:
        reported.append(
            f"{t['explained']} preempted dispatches count their restored waves again (documented counter behaviour)"
        )
    if t["unexplained"] == 0:
        return Verdict(PASS, reported=reported, evidence=ev)
    return Verdict.from_findings(
        [
            Finding(
                "pair_same_gpu",
                "counter_values_differ_from_solo",
                f"{t['unexplained']} of {t['n']} dispatches off the solo value {ref:g} "
                f"({t['xcc_share']} in multiples of one XCC's share)",
                "concurrent_counter_sessions",
            )
        ],
        reported=reported,
        evidence=ev,
    )


def run(ctx: CaseContext) -> Verdict:
    v = need_counters(ctx, "SQ_WAVES")
    if v:
        return v
    rs = hw_counter(ctx, "SQ_WAVES_RESTORED")
    spec = {
        "bin": ctx.binaries["pmc_fixed"],
        "disp": DISP,
        "spin": 20000,
        "restored": rs,
        "num_xcc": ctx.hw().get("num_xcc") or 1,
        "gpus": gpus(ctx),
    }
    res, tail = drive(ctx, "pmc_two_process.py", spec, timeout=900)
    if res is None:
        return no_result("pmc_two_process.py", tail)
    return checked(judge(res, DISP, rs), "concurrent_counter_sessions")
