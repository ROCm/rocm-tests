# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""GPU clock and power while a profiled process holds the GPU idle (measurement).

opt_app idle runs one kernel, sleeps 10 s, runs one more; amd-smi samples power and the gfx clock during the sleep. A
process with queues keeps the compute power profile, so the idle clock stays high without a profiler. Measured: the
idle gfx clock under --pmc, --kernel-trace and host-trap PC sampling against the unprofiled idle clock. A drop below
half is reported (an open question, not judged), the numbers are report metrics. Another process on the GPU under test
would set its clock: the GPU must be idle (INFRA_ERROR otherwise). When amd-smi reports no gfx clock for the GPU (some
APUs) the case cannot measure (BLOCKED). Every run's exit status is judged by the shared rule: a profiled run that does
not exit 0 is a finding, an unprofiled one INFRA_ERROR.
"""

from __future__ import annotations

from tests.common.profiler.verdict import BLOCKED, INFRA_ERROR, PASS, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler._counters import need_counters
from tests.e2e.profiler.perturbation._util import (
    drive,
    gpus,
    need_feature,
    no_result,
    opt_app_verdict,
    run_exits,
    with_exit_findings,
)

PCS_OPTS = [
    "--pc-sampling-beta-enabled",
    "--pc-sampling-unit",
    "time",
    "--pc-sampling-method",
    "host_trap",
    "--pc-sampling-interval",
    "1000",
]


def judge(res: dict, modes: list[str]) -> Verdict:
    if res.get("idle_wait_left"):
        return Verdict(INFRA_ERROR, reason=f"other processes on the GPU under test (pids {res['idle_wait_left']})")
    exits, ctl = run_exits(res.get("runs") or [])
    if ctl:
        return ctl
    return with_exit_findings(_judge(res, modes), exits)


def _judge(res: dict, modes: list[str]) -> Verdict:
    v = opt_app_verdict(res.get("opt_app"))
    if v:
        return v
    clk = {m: (res.get("modes", {}).get(m) or {}).get("clk") for m in modes}
    pw = {m: (res.get("modes", {}).get(m) or {}).get("power") for m in modes}
    if clk.get("none") is None:
        return Verdict(BLOCKED, reason=f"amd-smi gave no gfx clock for GPU {res.get('bdf')} (cannot measure here)")
    ev = {**{f"idle_MHz_{m}": clk[m] for m in modes}, **{f"idle_W_{m}": pw[m] for m in modes}, "kind": "measurement"}
    metrics = {f"idle_gfx_mhz_{m}": float(clk[m]) for m in modes if clk[m] is not None}
    bad = [m for m in modes[1:] if not (clk[m] is not None and clk[m] >= clk["none"] / 2)]
    reported = [f"idle gfx clock below half of the unprofiled clock under {','.join(bad)} (not judged)"] if bad else []
    return Verdict(PASS, reported=reported, evidence=ev, metrics=metrics)


def run(ctx: CaseContext) -> Verdict:
    v = need_counters(ctx, "SQ_WAVES")
    if v:
        return v
    modes = ["none", "kernel", "pmc"] + ([] if need_feature(ctx, "pcs_host_trap") else ["pcs"])
    spec = {"bin": ctx.binaries["opt_app"], "gpu": gpus(ctx)[0], "modes": modes, "pcs_opts": PCS_OPTS}
    res, tail = drive(ctx, "pmc_idle_clock.py", spec, timeout=900)
    if res is None:
        return no_result("pmc_idle_clock.py", tail)
    return judge(res, modes)
