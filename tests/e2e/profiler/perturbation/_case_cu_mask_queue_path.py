# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""HIP CU masks under each rocprofv3 queue path.

cumask_filter_bench times a CU-bound kernel on a full stream and on a stream masked to MASK_CUS CUs
(hipExtStreamCreateWithCUMask); the masked stream is several times slower when the mask is honoured. Process-wide
masks: the same kernel (grid fixed at 8 blocks per CU of the whole GPU) on a plain stream with ROC_GLOBAL_CU_MASK
(applied by HIP through the queue-create descriptor) and with HSA_CU_MASK (applied by ROCr when the hardware queue is
created, below the profiler's queue interception: the control), timed against the same run without a mask. Modes:
--kernel-trace (inline path), and on the queue-replacement path --sys-trace, --hip-runtime-trace and --pmc SQ_WAVES.
Oracle: in every mode every masked/unmasked ratio stays at least half of the unprofiled ratio (and at least 1.5).

Mask size from the hardware profile: 16 CUs on GPUs with 64 or more CUs, else an eighth of the CUs (even, at least 2),
rounded up to a multiple of the XCC count (KFD spreads the mask over the XCCs and an XCC left without a CU runs
unrestricted); at most half the CUs, else not applicable. ROC_GLOBAL_CU_MASK is judged only up to 32 CUs (longer masks
select the wrong CUs, a separate HIP defect); an unprofiled ratio below 2.5 cannot be judged (not applicable). Every
run's exit status is judged by the shared rule: a profiled run that does not exit 0 is a finding, an unprofiled one
INFRA_ERROR.
"""

from __future__ import annotations

from tests.common.profiler.verdict import INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import (
    checked,
    drive,
    hw_counter,
    median,
    no_result,
    run_exits,
    with_exit_findings,
)

KNOWN_LOSS = {
    f"{v}_{m}" for v in ("stream", "roc_global") for m in ("sys", "hip_runtime", "pmc")
}  # the queue-replacement path drops HIP's queue-create CU masks


def mask_cus(cus: int, nx: int) -> int:
    m = 16 if cus >= 64 else (cus // 8 // 2 * 2 if cus // 8 > 2 else 2)
    return (m + nx - 1) // nx * nx


def eratio(env: dict, mode: str, v: str) -> float | None:
    a, b = median(env.get(f"{mode}.{v}") or []), median(env.get(f"{mode}.plain") or [])
    if a is None or b is None or b <= 0:
        return None
    return round(a / b, 2)


def _ok(x: float, b: float) -> bool:
    return x >= b / 2 and x >= 1.5


def env_failures(res: dict, modes: list[str], mc: int, cus: int, ev: dict) -> list[str]:
    """Process-wide masks (ROC_GLOBAL_CU_MASK, HSA_CU_MASK): modes whose ratio is lost; notes go into ev."""
    env, bad = res.get("env", {}), []
    for v in ("roc_global", "hsa"):
        if v == "roc_global" and mc > 32:
            ev["roc_global_not_judged"] = "mask over 8 hex digits selects wrong CUs"
            continue
        eb = eratio(env, "none", v)
        ev[f"{v}_ratio_unprofiled"] = eb
        if eb is None:
            note = " (HIP rejects any ROC_GLOBAL_CU_MASK below 32 CUs)" if v == "roc_global" and cus < 32 else ""
            ev[f"{v}_not_judged"] = f"fails without profiler{note}: {res.get('first_line', {}).get(v, '')}"
            continue
        if eb < 2.5:
            ev[f"{v}_not_judged"] = "mask effect too small"
            continue
        for m in modes[1:]:
            x = eratio(env, m, v)
            ev[f"{v}_ratio_{m}_trace"] = x
            if x is None:
                bad.append(f"{v}_{m}_no_timing")
            elif not _ok(x, eb):
                bad.append(f"{v}_{m}")
    return bad


def judge(res: dict, modes: list[str], mc: int, cus: int, nx: int) -> Verdict:
    """The runs' exit status first (shared rule), then the masked/unmasked ratios."""
    exits, ctl = run_exits(res.get("runs") or [])
    if ctl:
        return ctl
    return with_exit_findings(_judge(res, modes, mc, cus, nx), exits)


def _judge(res: dict, modes: list[str], mc: int, cus: int, nx: int) -> Verdict:
    st = res.get("stream", {})
    b = median(st.get("none") or [])
    if b is None:
        return Verdict(INFRA_ERROR, reason="no ratio from the unprofiled run")
    ev: dict = {"mask_cus": mc, "xccs": nx, "ratio_unprofiled": b}
    if b < 2.5:
        return Verdict(UNSUPPORTED, reason=f"mask effect too small to judge on this GPU (unprofiled ratio {b})")
    bad: list[str] = []
    for m in modes[1:]:
        x = median(st.get(m) or [])
        ev[f"ratio_{m}_trace"] = x
        ev[f"queue_replacement_warnings_{m}"] = res.get("warnings", {}).get(m)
        if x is None:
            bad.append(f"stream_{m}_no_timing")
        elif not _ok(x, b):
            bad.append(f"stream_{m}")
    bad += env_failures(res, modes, mc, cus, ev)
    if not bad:
        return Verdict(PASS, evidence=ev)
    return Verdict.from_findings(
        [
            (
                Finding("cu_mask", x, "masked/unmasked ratio lost", "queue_replacement_queue_properties")
                if x in KNOWN_LOSS
                else Finding("cu_mask", x, "masked/unmasked ratio lost or no timing")
            )
            for x in bad
        ],
        evidence=ev,
    )


def run(ctx: CaseContext) -> Verdict:
    hw = ctx.hw()
    cus, nx = int(hw.get("cu_count") or 0), int(hw.get("num_xcc") or 1)
    mc = mask_cus(cus, nx)
    if not (nx <= mc <= cus // 2):
        return Verdict(
            UNSUPPORTED,
            reason=f"no mask with a CU on every XCC and at most half the CUs (cus={cus} xccs={nx} mask_cus={mc})",
        )
    modes = ["none", "kernel", "sys", "hip_runtime"] + (["pmc"] if hw_counter(ctx, "SQ_WAVES") else [])
    spec = {"bin": ctx.binaries["cumask_filter_bench"], "mask_cus": mc, "cus": cus, "modes": modes}
    res, tail = drive(ctx, "cu_mask_queue_path.py", spec, timeout=2400)
    if res is None:
        return no_result("cu_mask_queue_path.py", tail)
    return checked(judge(res, modes, mc, cus, nx), "queue_replacement_queue_properties")
