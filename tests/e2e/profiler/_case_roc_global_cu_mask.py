# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""HIP's ROC_GLOBAL_CU_MASK against ROCr's HSA_CU_MASK for the same CUs (no profiler).

Profiler CU-mask tests and users restrict a HIP application's CUs with ROC_GLOBAL_CU_MASK (bit n = CU n). cu_mask_check
prints the result of every HIP call, multiProcessorCount and the distinct CUs its kernel ran on (hardware ID per wave;
on RDNA a work-group processor = 2 CUs). Cases by GPU size (distinct CUs without a mask):
  fewer than 32 CUs   ROC_GLOBAL_CU_MASK 0x3 and 0xf: HIP must start (hipGetDeviceCount) and run the kernel; reference
                      HSA_CU_MASK=0:0-3
  16 CUs or more      8 CUs at bits 0-7 (2 hex digits, control), 32-39 (10 digits, 40 CUs or more) and 64-71 (18
                      digits, more than 72 CUs), and every CU but CU 0: each must run on as many CUs, spread over the
                      XCCs the same way, as HSA_CU_MASK for the same CUs (masks whose CUs the GPU lacks are not run)
A GPU with 16 to 31 CUs runs both sets. Which masks run, and so whether the long-mask symptom can show, depends on the
GPU's CU count: a 32-CU GPU runs only masks of up to 8 hex digits. On a GPU with fewer than 32 CUs a mask that makes
hipGetDeviceCount fail is the known defect; on a larger GPU a start-up failure is new.
Masks of 8 CUs give each of up to 8 XCCs one CU (a mask with fewer CUs than XCCs leaves XCCs unrestricted, which would
hide this check). A failing HSA_CU_MASK reference or unmasked run is INFRA_ERROR.
On GPUs where HIP runs in WGP mode (gfx10 and later except gfx1250 and later, unless GPU_ENABLE_WGP_MODE=0, which the
case unsets) HIP turns mask bit n into CUs 2n and 2n+1, so the references there are CUs 0-15 for bits 0-7, CUs 64-79 for
bits 32-39 (only on GPUs with 80 CUs or more), CUs 128-143 for bits 64-71 (144 or more) and every WGP but WGP 0. A wrong
result of a mask longer than 8 hex digits is the known defect only on GPUs without WGP mode, where it was analysed.
"""

from __future__ import annotations

import re

from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler._context import CaseContext

SMALL = (("0x3", "0:0-3"), ("0xf", "0:0-3"))  # (ROC_GLOBAL_CU_MASK, HSA_CU_MASK reference); RDNA: one bit per CU pair
MASK_VARS = ("ROC_GLOBAL_CU_MASK", "HSA_CU_MASK", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_ENABLE_WGP_MODE")
WGP_LONG = (("bits_32_39", 32), ("bits_64_71", 64))  # (case, first mask bit) of the long masks


def parse(txt: str) -> dict:
    """{started, cus, per_xcc, mp, first_fail, correct} from cu_mask_check's console."""
    m = re.search(r"kernel ran on (\d+) CUs", txt)
    x = re.search(r"distinct CUs \(per XCC:([\d ]*)\)", txt)
    f = re.search(r"first failing HIP call: (\w+)", txt)
    mp = re.search(r"multiProcessorCount=(\d+)", txt)
    return dict(
        started="hipGetDeviceCount        -> hipSuccess" in txt,
        cus=int(m.group(1)) if m else None,
        per_xcc=" ".join(x.group(1).split()) if x else "",
        mp=int(mp.group(1)) if mp else None,
        first_fail=f.group(1) if f else "",
        correct="results correct" in txt,
    )


def wgp_mode(gfx: str) -> bool:
    """HIP's default WGP mode: on for gfx10 and later, off for gfx1250 and later."""
    m = re.fullmatch(r"gfx(\d+)([0-9a-f])([0-9a-f])", gfx or "")
    if not m or int(m.group(1)) < 10:
        return False
    return not (int(m.group(1)) == 12 and int(m.group(2), 16) >= 5)


def long_cases(cus: int, wgp: bool = False) -> list[tuple[str, str, str]]:
    """(name, ROC_GLOBAL_CU_MASK, HSA_CU_MASK) for a GPU with 16 CUs or more (masks whose CUs the GPU lacks are left
    out); wgp: HIP maps each bit to 2 CUs."""
    if wgp:
        out = [("bits_0_7", "0xff", "0:0-15")]
        for name, bit in WGP_LONG:
            if cus >= 2 * (bit + 8):
                out.append((name, "0xff" + "0" * (bit // 4), f"0:{2 * bit}-{2 * bit + 15}"))
        out.append(("all_but_wgp0", hex((1 << (cus // 2)) - 2), f"0:2-{cus - 1}"))
        return out
    out = [("bits_0_7", "0xff", "0:0-7")]
    if cus >= 40:
        out.append(("bits_32_39", "0xff" + "0" * 8, "0:32-39"))
    if cus > 72:
        out.append(("bits_64_71", "0xff" + "0" * 16, "0:64-71"))
    out.append(("all_but_cu0", "0x" + "f" * (cus // 4 - 1) + "e", f"0:1-{cus - 1}"))
    return out


def judge_small(res: dict) -> list[tuple[str, str]]:
    """res: {mask: (roc parse, hsa parse)}."""
    bad = []
    for mask, (r, h) in res.items():
        if not r["started"]:
            bad.append(
                (
                    f"startup_fails_{mask}",
                    f"ROC_GLOBAL_CU_MASK={mask}: {r['first_fail'] or 'no result'} failed; "
                    f"HSA_CU_MASK ran on {h['cus']} CUs",
                )
            )
        elif not r["correct"]:
            bad.append((f"wrong_results_{mask}", f"ROC_GLOBAL_CU_MASK={mask}: kernel results wrong"))
    return bad


def judge_long(res: dict) -> list[tuple[str, str]]:
    """res: {name: (mask, roc parse, hsa parse)}."""
    bad = []
    for name, (mask, r, h) in res.items():
        same = r["started"] and r["correct"] and r["cus"] == h["cus"] and r["per_xcc"] == h["per_xcc"]
        if not r["started"]:
            bad.append(
                (
                    f"startup_fails_{name}",
                    f"ROC_GLOBAL_CU_MASK={mask}: {r['first_fail'] or 'no result'} failed; "
                    f"HSA_CU_MASK for the same CUs ran on {h['cus']} CUs",
                )
            )
        elif not same:
            bad.append(
                (
                    f"wrong_cus_{name}",
                    f"ROC_GLOBAL_CU_MASK={mask} ({len(mask) - 2} hex digits): {r['cus']} CUs "
                    f"(per XCC {r['per_xcc'] or '-'}), HSA_CU_MASK for the same CUs: {h['cus']} "
                    f"(per XCC {h['per_xcc'] or '-'}); multiProcessorCount={r['mp']}",
                )
            )
    return bad


def wgp_skipped(cus: int) -> list[str]:
    """Long masks not run on a WGP-mode GPU because their CUs are beyond the GPU's CU count."""
    return [f"{name}(CUs {2 * bit}-{2 * bit + 15})" for name, bit in WGP_LONG if cus < 2 * (bit + 8)]


def known_key(check: str, mask_len: int | None = None, wgp: bool = False, small: bool = True) -> str | None:
    """Known when it is the defect's symptom: start-up failure on a small GPU (fewer than 32 CUs), wrong CUs beyond 8
    hex digits on a GPU without WGP mode."""
    if check.startswith("startup_fails_"):
        return "roc_global_cu_mask" if small else None
    if check.startswith("wrong_cus_") and mask_len is not None and mask_len > 8 and not wgp:
        return "roc_global_cu_mask"
    return None


def run(ctx: CaseContext) -> Verdict:
    exe = ctx.binaries["cu_mask_check"]

    def one(name: str, **mask: str) -> dict:
        rr = ctx.run(
            [exe],
            cwd=ctx.work,
            timeout=120,
            env=mask,
            unset=[k for k in MASK_VARS if k not in mask],
            stderr_after=True,
            label=name,
        )
        r = parse(rr.output)
        ctx.log(
            f"{name:28} rc={rr.rc} started={int(r['started'])} cus={r['cus']} per_xcc=[{r['per_xcc']}] mp={r['mp']} "
            + " | ".join(line for line in rr.output.splitlines() if line.startswith("RESULT"))[:200]
        )
        return r

    ref = one("no_mask")
    if not (ref["started"] and ref["correct"] and ref["cus"]):
        return Verdict(INFRA_ERROR, reason="cu_mask_check fails without a mask")
    cus = ref["cus"]
    ev = {"cus_unmasked": cus, "per_xcc_unmasked": ref["per_xcc"].replace(" ", "+") or "-"}
    wgp, lens = False, {}
    found: list[tuple[str, str, str | None]] = []
    cases = []
    if cus < 32:
        h = one("hsa_0-3", HSA_CU_MASK="0:0-3")
        if not (h["started"] and h["correct"]):
            return Verdict(INFRA_ERROR, reason="the HSA_CU_MASK reference fails", evidence=ev)
        small_res = {m: (one(f"roc_{m}", ROC_GLOBAL_CU_MASK=m), h) for m, _ in SMALL}
        found += [(c, d, known_key(c)) for c, d in judge_small(small_res)]
        cases.append("small_gpu:" + ",".join(m for m, _ in SMALL))
    if cus < 16:
        ev["long_masks"] = f"not run: {cus} CUs"
    else:
        wgp = wgp_mode(str(ctx.hw().get("gfx", "")))
        if wgp:
            ev["wgp_mode"] = "two CUs per mask bit"
            if wgp_skipped(cus):
                ev["not_run"] = ",".join(wgp_skipped(cus)) + f"_beyond_{cus}_CUs"
        res = {}
        for name, m, hm in long_cases(cus, wgp):
            h = one(f"hsa_{name}", HSA_CU_MASK=hm)
            if not (h["started"] and h["correct"]):
                return Verdict(INFRA_ERROR, reason=f"the HSA_CU_MASK reference fails ({hm})", evidence=ev)
            res[name] = (m, one(f"roc_{name}", ROC_GLOBAL_CU_MASK=m), h)
            lens[name] = len(m) - 2
        found += [
            (c, d, known_key(c, lens.get(c.split("_", 2)[2] if c.startswith("wrong_cus_") else ""), wgp, cus < 32))
            for c, d in judge_long(res)
        ]
        cases.append(",".join(f"{n}:{lens[n]}digits" for n in res))
    ev["cases"] = ";".join(cases)
    v = Verdict.from_findings([Finding("", c, d, k) for c, d, k in found], evidence=ev)
    if cus < 32 or (not wgp and any(n > 8 for n in lens.values())):
        return v.mark_checked("roc_global_cu_mask")
    why = "a WGP-mode GPU (two CUs per mask bit)" if wgp else "no mask longer than 8 hex digits fits this GPU"
    return v.mark_not_applicable("roc_global_cu_mask", f"the long-mask symptom cannot occur on {why}")
