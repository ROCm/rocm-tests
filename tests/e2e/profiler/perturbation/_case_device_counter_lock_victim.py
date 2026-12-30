# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Device-wide counter session next to an unprofiled victim.

A root rocprof-sys device-counter session (ROCPROFSYS_GPU_PERF_COUNTERS, takes the KFD device lock) runs on a process
that only holds the GPU, while a victim runs 400,000 tiny kernels. Three cycles; each runs 5 pairs of victim runs, one
without a session and one next to its own session, the order alternating inside the pairs: slowdown = median(with) /
median(without) - 1. Every cycle checks that every session counted (its SQ_WAVES total > 0: the positive control),
exited 0, and that the victim exited 0 (a victim failing next to the session is a finding, alone INFRA_ERROR). Oracle:
PASS when the median slowdown over the cycles is within 2%; FAIL when every cycle is above 2%; INCONCLUSIVE otherwise
(the node's own drift is as large as the effect). Not applicable on a kernel without the KFD profiler interface: there
rocprofiler-sdk takes no device lock; nor where the session runs without CAP_PERFMON and CAP_SYS_ADMIN (a container
started without them): KFD then refuses the device lock (the SDK warns "could not be locked for profiling due to lack of
permissions") and the victim runs next to an unlocked session. The victim (400,000 tiny kernels) is timed from start to
exit without a polling step. Other processes on the GPU under test would add their own drift: that GPU must be idle
(processes on the node's other GPUs are reported). Needs root or passwordless sudo.
"""

from __future__ import annotations

from tests.common.profiler.command import join
from tests.common.profiler.priv import require_root_or_sudo
from tests.common.profiler.verdict import INCONCLUSIVE, INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import drive, gpus, kv, median, no_result, opt_app_verdict, run_exits


def no_lock(res: dict) -> str:
    """Why the session could not take the KFD device lock ('' when it could or the evidence does not tell)."""
    caps, pw = res.get("session_caps"), res.get("perm_warning")
    blind = bool(caps) and not caps.get("perfmon") and not caps.get("sys_admin")
    if not blind and not pw:
        return ""
    return (
        "the device-counter session cannot lock the device here: "
        + (
            "it runs without CAP_PERFMON and CAP_SYS_ADMIN, so KFD refuses the lock"
            if blind
            else "KFD refused the lock"
        )
        + (f"; SDK warning in {pw[0]}: {pw[1][:200]}" if pw else "")
    )


def judge(res: dict, ki: dict | None = None) -> Verdict:  # noqa: C901 - the checks in their order
    ki = ki or {}
    if res.get("idle_wait_left"):
        return Verdict(INFRA_ERROR, reason=f"other processes on the GPU under test (pids {res['idle_wait_left']})")
    why = no_lock(res)
    if why:
        return Verdict(UNSUPPORTED, reason=why, evidence={"session_caps": res.get("session_caps"), **ki})
    elsewhere = res.get("other_gpu_processes_on_the_node") or []
    reported = [f"GPU processes on the node's other GPUs at the start (not judged): {elsewhere}"] if elsewhere else []
    slow, findings = [], []
    for i, c in enumerate(res.get("cycles", []), 1):
        v = opt_app_verdict(res.get("opt_app", [])[i - 1 : i])
        if v:
            return v
        alone_rc = [rc for rc in c.get("rc_alone") or () if rc != 0]
        if alone_rc:
            return Verdict(INFRA_ERROR, reason=f"cycle {i}: the victim failed without the session (rc {alone_rc})")
        session = {"rc": c.get("daemon_rc"), "profiled": True, "where": f"cycle{i}_session"}
        exits, _ = run_exits([{**session, "text": c.get("daemon_tail", "")}] if "daemon_rc" in c else [])
        if not c.get("session_started"):
            if exits:
                return Verdict.from_findings(exits, reported=reported)
            return Verdict(INFRA_ERROR, reason=f"cycle {i}: the counter session did not start")
        findings += exits
        with_rc = [rc for rc in c.get("rc_with") or () if rc != 0]
        if with_rc:
            findings.append(
                Finding(
                    f"cycle{i}", "unprofiled_victim_fails_next_to_the_device_counter_session", f"victim rc {with_rc}"
                )
            )
        if "session_total" in c and not (c["session_total"] or 0) > 0:
            findings.append(
                Finding(
                    f"cycle{i}",
                    "device_counter_session_counted_nothing",
                    f"SQ_WAVES total {c['session_total']} (positive control: the victim's waves)",
                )
            )
        if c.get("hipfail"):
            return Verdict.from_findings(
                [
                    Finding(
                        f"cycle{i}", "unprofiled_victim_hip_call_fails_next_to_the_device_counter_session", c["hipfail"]
                    )
                ]
            )
        slow.append(round(100 * (median(c["with"]) / median([*c["alone"], *c.get("alone_after", [])]) - 1), 1))
    if findings:
        return Verdict.from_findings(findings, reported=reported, evidence={"slowdown_pct_per_cycle": slow, **ki})
    if not slow:
        return Verdict(INFRA_ERROR, reason="no cycle completed")
    m, lo = median(slow), min(slow)
    ev = {"slowdown_pct_per_cycle": slow, "median_slowdown_pct": m, **ki}
    metrics = {"device_counter_victim_slowdown_pct": float(m)}
    if m <= 2:
        return Verdict(PASS, evidence=ev, metrics=metrics, reported=reported)
    if lo > 2:
        return Verdict.from_findings(
            [Finding("victim", "every_cycle_slower_with_the_device_counter_session", f"slowdowns {slow} %")],
            evidence=ev,
            metrics=metrics,
            reported=reported,
        )
    return Verdict(
        INCONCLUSIVE, reason=f"cycles disagree (slowdowns {slow} %)", evidence=ev, metrics=metrics, reported=reported
    )


def run(ctx: CaseContext) -> Verdict:
    if not ctx.sh(f"test -x {join([ctx.node.rock_dir + '/bin/rocprof-sys-run'])}").ok:
        return Verdict(INFRA_ERROR, reason="rocprof-sys-run not found in --rock-dir")
    require_root_or_sudo(ctx.facts(), "the device-wide counter session runs as root")
    pi = kv(ctx.tool("perf_level_info.py", "info", gpus(ctx)[0]))
    ki = {"kfd_ioctl": pi.get("kfd_ioctl", ""), "kfd_profiler": pi.get("kfd_profiler", "")}
    if ki["kfd_ioctl"] not in ("", "NA") and ki["kfd_profiler"] == "none":
        return Verdict(
            UNSUPPORTED,
            reason=f"no KFD device lock on this kernel (no KFD profiler interface, KFD ioctl "
            f"{ki['kfd_ioctl']}): rocprofiler-sdk takes no device lock",
            evidence=ki,
        )
    spec = {
        "pmc_fixed": ctx.binaries["pmc_fixed"],
        "opt_app": ctx.binaries["opt_app"],
        "gpu": gpus(ctx)[0],
        "tools": ctx.src,
    }
    res, tail = drive(ctx, "device_counter_lock_victim.py", spec, timeout=1800)
    if res is None:
        return no_result("device_counter_lock_victim.py", tail)
    return judge(res, ki)
