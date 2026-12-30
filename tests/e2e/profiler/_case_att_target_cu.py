# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Thread trace of a small kernel, made deterministic, and a target CU that does not exist.

Thread trace records the waves of one CU (--att-target-cu, default 1) on each selected shader engine; a kernel with few
workgroups often runs no wave there, and the trace is empty by design. Waves are forced onto the traced CU with
HSA_CU_MASK: mask bit i maps to XCC i % n_xcc, SE (i / n_xcc) % SEs per XCC, logical CU i / (n_xcc * SEs per XCC)
(logical = enabled CUs only), while --att-target-cu is a physical CU slot. A calibration run (a kernel filling the GPU,
target CU 0, every SE) finds the SEs where slot 0 is enabled, so logical CU 0 = slot 0 there. Runs (att_big, 64
workgroups = 256 waves unless noted):
  forced: HSA_CU_MASK=<logical CU 0 of one such SE per XCC> --att-target-cu 0 --att-shader-engine-mask <those SEs>,
    3 runs: every selected SE has data and the trace holds all 256 waves;
  absent CU (only where an SE has fewer than 16 CU slots): --att-target-cu <CUs per SE> (no such CU slot on any SE),
    every SE, a kernel filling the GPU: refused or a warning names the target CU; accepted with every SE empty and no
    message, or accepted with waves traced, is reported (not judged); an application abort or crash, a run that does
    not exit (600 s) or a non-zero exit without a message naming the target CU is a new finding;
  default settings (report only): traced waves of the small kernel with no thread-trace options.
GPUs with WGPs (RDNA, gfx10+ except gfx125x): a CU mask must enable both CUs of a WGP (the runtime refuses a half pair
and the queue stays unmasked), --att-target-cu selects a WGP and --att-simd-select one of its SIMDs (2 x simd_per_cu).
The forced runs there use HSA_CU_MASK=0:0,1 (WGP 0 of SE0 in the driver's pairwise mapping) and SE0, one run per SIMD
select: every run has data on SE0 and waves on its SIMD, and together they hold all waves (64 workgroups x 256 / wave
size: 512 at wave32).
"""

from __future__ import annotations

import re

from tests.common.profiler.hw_profile import se_mask, shell_rc, supports
from tests.common.profiler.verdict import INFRA_ERROR, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext

NOISE = re.compile(r"simple_timer|Opened result")


def field(text: str, key: str) -> str:
    m = re.search(rf"{key}=([^ ]*)", text)
    return m.group(1) if m else ""


def forced_mask(nx: int, spx: int, empty: set[int]) -> tuple[int, list[int]]:
    """(SE mask, HSA_CU_MASK CUs): per XCC the first SE whose CU slot 0 is enabled, and logical CU 0 of that SE."""
    mask, cus = 0, []
    for x in range(nx):
        for s in range(spx):
            if x * spx + s in empty:
                continue
            mask |= 1 << (x * spx + s)
            cus.append(x + nx * s)
            break
    return mask, cus


def wgp_plan(hw: dict) -> tuple[int, int] | None:
    """(SIMD selects per WGP, waves of the 64-workgroup kernel) on a GPU with WGPs, None on others."""
    gfx = hw.get("gfx", "")
    if hw.get("family") != "rdna" or gfx.startswith("gfx125"):
        return None
    return 2 * int(hw.get("simd_per_cu") or 2), 64 * 256 // int(hw.get("wave_size") or 32)


def wgp_failures(runs: list[tuple[int, str, str]], total: int) -> list[str]:
    """runs: (rc, empty SEs, traced waves) per SIMD select. A run fails without data on SE0 or without waves on its
    SIMD; together they must hold every wave."""
    bad = [
        f"forced_simd{s}"
        for s, (rc, empty, w) in enumerate(runs)
        if not (rc == 0 and empty == "-" and w.isdigit() and int(w) > 0)
    ]
    got = sum(int(w) for _, _, w in runs if w.isdigit())
    if got != total:
        bad.append(f"forced_total_{got}_of_{total}")
    return bad


def absent_state(log: str, traced_waves: str) -> str:
    """reported (a warning or error names the target CU), silent_empty (nothing traced, nothing said) or traced."""
    lines = [x for x in log.splitlines() if not NOISE.search(x)]
    if any(
        re.search(r"warn|error|invalid", x, re.I) and re.search(r"target.?cu|compute unit|\bCU\b", x, re.I)
        for x in lines
    ):
        return "reported"
    return "silent_empty" if traced_waves == "0" else "traced"


def absent_check(rc: int, state: str) -> tuple[str, str] | None:
    """The finding of the absent-target-CU run (rc in shell form), None when it is acceptable: refused with a message,
    or exit 0 (an empty or traced run is reported by the caller)."""
    if rc in (124, 137):
        return "absent_cu_hung", f"no exit within the time limit (rc {rc})"
    if rc in (134, 139):
        return "absent_cu_aborts", f"the application aborted (rc {rc}, signal {rc - 128})"
    if rc != 0 and state != "reported":
        return "absent_cu_failed_without_message", f"exit {rc} and no message names the target CU"
    return None


def absent_run(ctx: CaseContext, att, cus: int, hw: dict, findings: list[Finding]) -> str:
    """The run with a target CU slot that does not exist: its state (absent_state, with the exit status when not 0);
    a finding of absent_check is appended to *findings*."""
    d, rc, log = att(
        "absent_cu",
        None,
        ["--att-target-cu", str(cus), "--att-shader-engine-mask", se_mask("all", hw)],
        ["1", "2432", "2000"],
    )
    x = ctx.tool("att_check.py", "se", d)
    ctx.log(f"target CU {cus} (no such slot): rc={rc} {x}")
    state = absent_state(log, field(x, "traced_waves"))
    bad = absent_check(rc, state)
    if bad:
        findings.append(Finding("absent_cu", bad[0], f"--att-target-cu {cus}: {bad[1]}; {x}"))
    ctx.rm(d)
    return f"{state}(rc {rc})" if rc else state


def wgp_forced_runs(ctx: CaseContext, att, nsimd: int, total: int) -> tuple[list[Finding], list[str]]:
    """The forced runs on a GPU with WGPs: WGP 0 of SE0, one run per SIMD select."""
    ctx.log(f"WGP GPU: HSA_CU_MASK=0:0,1 (WGP 0 of SE0), SE mask 0x1, SIMD selects 0-{nsimd - 1}, waves in all {total}")
    runs, forced = [], []
    for s in range(nsimd):
        d, rc, _ = att(
            f"forced_simd{s}",
            {"HSA_CU_MASK": "0:0,1"},
            ["--att-target-cu", "0", "--att-shader-engine-mask", "0x1", "--att-simd-select", str(s)],
            ["1", "64", "2000"],
        )
        x = ctx.tool("att_check.py", "se", d)
        ctx.log(f"forced run, SIMD {s}: rc={rc} {x}")
        runs.append((rc, field(x, "empty_se"), field(x, "traced_waves")))
        forced.append(field(x, "traced_waves"))
        ctx.rm(d)
    detail = f"traced waves per SIMD {forced}, expected {total} in all"
    return [Finding(b, "forced_trace_incomplete", detail) for b in wgp_failures(runs, total)], forced


def run(ctx: CaseContext) -> Verdict:
    hw = ctx.hw()
    if not supports("att", hw):
        return Verdict(UNSUPPORTED, reason=f"thread trace not supported on {hw.get('gfx') or 'this GPU'}")
    exe = ctx.binaries["att_big"]
    g = (ctx.facts().get("rocr_visible_devices") or "0").split(",")[0]
    topo = ctx.tool("profile_tools.py", "topology", g).split()
    if len(topo) != 3:
        return Verdict(INFRA_ERROR, reason=f"GPU {g} not visible in the KFD topology of this node or container")
    nx, se, cus = int(topo[0] or 1), int(topo[1] or 0), int(topo[2] or 16)
    spx = se // nx

    def att(name: str, env: dict | None, opts: list[str], args: list[str]):
        d = ctx.path(name)
        rr = ctx.run(
            [ctx.rocprofv3, "--att", *opts, "-d", d, "-o", "run", "--", exe, *args],
            cwd=ctx.work,
            timeout=600,
            env=env,
            label=name,
        )
        return d, shell_rc(rr.rc), rr.output

    d, rc, _ = att(
        "calib", None, ["--att-target-cu", "0", "--att-shader-engine-mask", se_mask("all", hw)], ["1", "2432", "2000"]
    )
    x = ctx.tool("att_check.py", "se", d)
    empty = {int(v) for v in field(x, "empty_se").split(",") if v.isdigit()}
    ctx.rm(d)
    if rc != 0:
        return Verdict(INFRA_ERROR, reason=f"calibration run failed (rc {rc})")
    mask, cul = forced_mask(nx, spx, empty)
    if len(cul) != nx:
        return Verdict(INFRA_ERROR, reason=f"an XCC has no shader engine with CU slot 0 (empty SEs {sorted(empty)})")
    hsa = "0:" + ",".join(map(str, cul))
    ctx.log(
        f"gpu={g} xcc={nx} shader_engines={se} cu_slots_per_se={cus} se_without_cu_slot_0={sorted(empty)} "
        f"se_mask=0x{mask:x} HSA_CU_MASK={hsa}"
    )
    findings, forced = [], []
    plan = wgp_plan(hw)
    if plan is not None:
        if 0 in empty:
            return Verdict(INFRA_ERROR, reason=f"SE0 has no WGP slot 0 (empty SEs {sorted(empty)})")
        findings, forced = wgp_forced_runs(ctx, att, *plan)
    for r in (1, 2, 3) if plan is None else ():
        d, rc, _ = att(
            f"forced_r{r}",
            {"HSA_CU_MASK": hsa},
            ["--att-target-cu", "0", "--att-shader-engine-mask", f"0x{mask:x}"],
            ["1", "64", "2000"],
        )
        x = ctx.tool("att_check.py", "se", d)
        ctx.log(f"forced run {r}: rc={rc} {x}")
        w = field(x, "traced_waves")
        forced.append(w)
        if not (rc == 0 and field(x, "empty_se") == "-" and w == "256"):
            findings.append(Finding(f"forced_r{r}", "forced_trace_incomplete", f"rc {rc}, {x}"))
        ctx.rm(d)
    reported: list[str] = []
    absent = absent_run(ctx, att, cus, hw, findings) if cus < 16 else "skipped"
    d, _, _ = att("default_small", None, [], ["1", "64", "2000"])
    dflt = field(ctx.tool("att_check.py", "se", d), "traced_waves")
    ctx.rm(d)
    if absent == "silent_empty":
        reported.append(
            f"a target CU that does not exist ({cus}) is accepted: every SE empty, exit 0, no message "
            "(reported, not judged)"
        )
    elif absent == "traced":
        reported.append(
            f"a target CU that does not exist ({cus}) is accepted and waves are traced (reported, not judged)"
        )
    return Verdict.from_findings(
        findings,
        reported=reported,
        metrics={"absent_target_cu_accepted_silently": float(absent == "silent_empty")},
        evidence={
            "forced_traced_waves": ",".join(forced),
            "absent_target_cu": f"{cus}:{absent}",
            "default_small_traced_waves": dflt,
        },
    )
