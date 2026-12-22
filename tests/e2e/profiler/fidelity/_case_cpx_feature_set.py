# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The rocprofv3 feature set in a CPX compute partition (risky: switches the node's partition mode).

19 feature configurations on feat_app (traces, counters, PC sampling, thread trace, SPM and combinations) run in SPX,
then in CPX on partition 0, and kernel trace, --pmc and PC sampling also with 8 partitions visible. The case switches
the compute partition mode of every GPU with amd-smi (node-wide; root or passwordless sudo, no other GPU users) and
always switches back to the mode it found. Bare metal only: a container started in SPX does not see the render nodes CPX
adds (TEST PLATFORM skip in a container); after the switch ROCr (rocminfo) must list more GPU agents than in SPX.
Oracle: every configuration exits 0 in SPX (a configuration that fails in SPX is a failure, not a reference); every
configuration gives the same exit code and the same kernel records in CPX as in SPX, and the mode found is restored.
spm_ok takes one session of the shared per-boot SPM budget per matrix run (SPX, CPX); when a run's session is refused,
spm_ok is left out of both and reported.
"""

from __future__ import annotations

from tests.common.profiler.priv import require_root_or_sudo
from tests.common.profiler.verdict import INFRA_ERROR, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._feat_matrix import CFGS, SPM_CFG, feat_matrix, rows, with_spm_budget
from tests.e2e.profiler.fidelity._util import DRIVERS, wait_idle

MODES = ("SPX", "CPX", "DPX", "QPX")


def compare(spx: dict, cpx: dict, cpx8: dict, skip=()) -> tuple[list[str], list[str], list[str]]:
    """(configurations whose (rc, kernels) differ in CPX, the same with 8 partitions visible, configurations that
    exit non-zero in SPX); *skip*: configurations left out of a run (not compared)."""
    key = {k: (v[0], v[2]) for k, v in spx.items() if k not in skip}
    diff = [k for k in key if k not in cpx or (cpx[k][0], cpx[k][2]) != key[k]]
    diff8 = [k for k, v in cpx8.items() if k not in skip and (v[0], v[2]) != key.get(k)]
    failed = [k for k, v in key.items() if v[0] != 0]
    return diff, diff8, failed


def run(ctx: CaseContext) -> Verdict:  # noqa: C901 - the script's steps in order
    driver = ctx.staged_path(DRIVERS, "partition_driver.py")
    rock = ctx.node.rock_dir

    def state() -> dict:
        return ctx.node.python_script(driver, ["state", "--rock", rock], timeout=300, label="state")[1]

    def switch(m: str) -> bool:
        r = ctx.node.python_script(driver, ["switch", "--rock", rock, "--mode", m], timeout=900, label=f"switch_{m}")[1]
        ctx.log(f"switch to {m}: {r}")
        return bool(r.get("ok"))

    s0 = state()
    if s0.get("in_container"):
        return Verdict(
            UNSUPPORTED, reason="needs bare metal: a container started in SPX does not see the CPX render " "nodes"
        )
    require_root_or_sudo(ctx.facts(), "amd-smi set the compute partition mode")
    others, _ = wait_idle(ctx, 10)
    if others:
        return Verdict(INFRA_ERROR, reason=f"other GPU processes running (pids {others})")
    orig = s0.get("mode", "")
    if orig not in MODES:
        return Verdict(UNSUPPORTED, reason=f"no single partition mode reported ({orig})")
    ev: dict = {"mode_found": orig}
    try:
        if orig != "SPX" and not switch("SPX"):
            return Verdict(INFRA_ERROR, reason="could not switch to SPX", evidence=ev)
        spx_names, spx_skip = with_spm_budget(ctx, CFGS, "profiler fidelity CPX case, SPX run")
        spx = rows(feat_matrix(ctx, ctx.path("spx"), "0", spx_names, "spx"))
        s1 = state()
        if not switch("CPX"):
            return Verdict(INFRA_ERROR, reason="could not switch to CPX", evidence=ev)
        s2 = state()
        ev.update(
            gpus_spx=s1.get("kfd_gpus"),
            gpus_cpx=s2.get("kfd_gpus"),
            rocr_gpus_spx=s1.get("rocr_gpus"),
            rocr_gpus_cpx=s2.get("rocr_gpus"),
        )
        if int(s2.get("rocr_gpus") or 0) <= int(s1.get("rocr_gpus") or 0):
            return Verdict(INFRA_ERROR, reason="ROCr does not see the CPX partitions", evidence=ev)
        cpx_names = [n for n in CFGS if n != SPM_CFG] if spx_skip else CFGS
        cpx_names, cpx_skip = with_spm_budget(ctx, cpx_names, "profiler fidelity CPX case, CPX run")
        cpx = rows(feat_matrix(ctx, ctx.path("cpx"), "0", cpx_names, "cpx"))
        cpx8 = rows(feat_matrix(ctx, ctx.path("cpx8"), "0,1,2,3,4,5,6,7", ("kt", "pmc", "pcs_1ms"), "cpx8"))
    finally:
        if state().get("mode") != orig and not switch(orig):
            ctx.log(f"WARNING: could not restore partition mode {orig}")
        ctx.rm(ctx.path("spx"), ctx.path("cpx"), ctx.path("cpx8"))
    after = state().get("mode")
    reported = [x for x in (spx_skip, cpx_skip) if x]
    diff, diff8, failed = compare(spx, cpx, cpx8, {SPM_CFG} if reported else ())
    ev.update(
        mode_after=after,
        configs_spx=len(spx),
        configs_cpx=len(cpx),
        differ_cpx=diff,
        differ_cpx_8_visible=diff8,
        failed_spx=failed,
    )
    ctx.log(str(ev))
    if after != orig:
        return Verdict.from_findings(
            [Finding("", "partition_mode_not_restored", f"{after} (found {orig})")], evidence=ev
        )
    if int(ev.get("gpus_cpx") or 0) <= int(ev.get("gpus_spx") or 0):
        return Verdict(INFRA_ERROR, reason="CPX did not add partitions", evidence=ev)
    if not spx or not cpx:
        return Verdict(INFRA_ERROR, reason="the feature matrix gave no rows", evidence=ev)
    bad = [Finding("spx", "configuration_fails_in_spx", f"{k}: exit {spx[k][0]}") for k in failed]
    bad += [Finding("cpx", "records_differ_from_spx", k) for k in diff]
    bad += [Finding("cpx_8_visible", "records_differ_from_spx", k) for k in diff8]
    return Verdict.from_findings(bad, evidence=ev, reported=reported)
