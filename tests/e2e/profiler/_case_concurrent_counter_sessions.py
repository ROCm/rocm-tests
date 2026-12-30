# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Concurrent counter collection on one GPU: a device-wide counting session next to rocprofv3 --pmc users.

A device session (root rocprof-sys-run with ROCPROFSYS_GPU_PERF_COUNTERS=SQ_WAVES around an idle process, the way a site
counter daemon runs) and per-dispatch rocprofv3 --pmc SQ_WAVES users of pmc_fixed (4,000 dispatches of exactly 1,216
waves). Orders, ROCM_TEST_PROFILER_REPEATS times (default 2): session + unprofiled user (control), session + --pmc user,
--pmc user (40,000 dispatches) first + session second, session + two unprofiled users (control), session + two --pmc
users, two device sessions + an unprofiled user (both should count it). Oracle per order: the session total is within 5%
of the launched waves (reverse order: at least 1,000,000) and at least 99.75% of every --pmc user's rows read 1,216, or
the conflict is reported (a process whose console names the other session is exempt). Both device sessions must count
the unprofiled user. Every process of an order must exit 0: a --pmc user or a device session that fails or hangs (killed
at the driver's 900 s limit, exit status 124) is a new finding, and the order's other failures are then not tagged as
the known defect; an unprofiled user that fails, or a session that never printed READY, means the case cannot judge
(INFRA_ERROR). A control total that is off means the device session does not work here (INFRA_ERROR); near zero
from a session without CAP_PERFMON and CAP_SYS_ADMIN (no KFD device lock, so other processes' waves are not counted) is
not applicable; on RDNA without KFD profiler interface v2 at a GPU performance level other than profile_standard that is
a documented precondition not met (not applicable), when the SDK's warning naming the fix is in the consoles. The case
never changes the performance level.
"""

from __future__ import annotations

from tests.common.profiler.command import join
from tests.common.profiler.priv import require_root_or_sudo
from tests.common.profiler.verdict import FAIL, INFRA_ERROR, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler._counters import fixed_waves, need_counters

ORDERS = ("plain1", "pmc1", "pmc_first", "plain2", "pmc2", "two_sessions")


def ok_total(t, w: int) -> bool:
    return t is not None and 0.95 * w <= t <= 1.05 * w


def field(line: str, key: str) -> str:
    for part in line.split():
        if part.startswith(key + "="):
            return part[len(key) + 1 :]
    return ""


def precondition(rdna: bool, t, expected: int, pl: str) -> tuple[str, str]:
    """('precondition', why) when a near-zero control total on RDNA is the documented performance-level precondition not
    met, else ('new', why) (the device session does not work)."""
    if not rdna:
        return "new", ""
    if t is None or not t < 0.05 * expected:
        return "new", f"control_total_{t}_of_{expected}"
    lvl, needed = field(pl, "level"), field(pl, "perf_level_needed")
    if needed == "1" and lvl and lvl not in ("unknown", "profile_standard"):
        return "precondition", f"gpu_perf_level_{lvl}_not_profile_standard (documented; set profile_standard to judge)"
    if needed == "1" and lvl == "profile_standard":
        return "new", "device_counting_reads_0_at_profile_standard"
    return "new", f"device_counting_reads_0(perf_level={lvl or 'unknown'},perf_level_needed={needed or 'NA'})"


def no_counting_privilege(res: dict, t, expected: int) -> str:
    """Why a near-zero control total is the node's missing privilege ('' otherwise): the device session ran without
    CAP_PERFMON and CAP_SYS_ADMIN, so KFD refuses the device lock that turns counting on for every process's queues
    (a container started without those capabilities). A zero total with either capability stays a failure."""
    caps = res.get("session_caps")
    if not caps or caps.get("perfmon") or caps.get("sys_admin") or t is None or not t < 0.05 * expected:
        return ""
    pw = res.get("perm_warning")
    return (
        f"device-wide counting cannot see other processes' waves here (control total {t} of {expected}): the counting "
        "session runs without CAP_PERFMON and CAP_SYS_ADMIN, so KFD refuses its device lock"
        + (f"; SDK warning in {pw[0]}:{pw[1]}: {pw[2][:200]}" if pw else "")
    )


def order_failures(order: str, run: int, r: dict, w: int) -> list[str]:
    """Failures of a --pmc or two-session order (controls are judged by the caller)."""
    t, bad = r.get("total"), []
    if order.startswith("pmc"):
        _n, lim = (40000, 39900) if order == "pmc_first" else (4000, 3990)
        okd = {
            "pmc1": ok_total(t, 4000 * w),
            "pmc2": ok_total(t, 8000 * w),
            "pmc_first": t is not None and t >= 1000000,
        }[order]
        if not okd and not r.get("loud_sys"):
            bad.append(f"{order}_r{run}:session_total_{t}")
        if r.get("exact", 0) < lim and not r.get("loud_user"):
            bad.append(f"{order}_r{run}:user_exact_{r.get('exact')}")
        if order == "pmc2" and r.get("exact2", 0) < lim and not r.get("loud_user2"):
            bad.append(f"{order}_r{run}:user2_exact_{r.get('exact2')}")
        if r.get("ru") != 0:
            bad.append(f"{order}_r{run}:user_rc_{r.get('ru')}")
    elif order == "two_sessions":
        if not ok_total(t, 4000 * w):
            bad.append(f"two_sessions_r{run}:first_{t}")
        if not ok_total(r.get("total2"), 4000 * w):
            bad.append(f"two_sessions_r{run}:second_{r.get('total2')}")
    return bad


def exit_failures(order: str, run: int, r: dict) -> list[str]:
    """Exit-status failures of the order's profiled processes (--pmc users, device sessions); rc None (not run in this
    order) is skipped."""
    bad = []
    if order.startswith("pmc"):
        for k, nm in (("ru", "user"), ("ru2", "user2")):
            if k in r and r[k] != 0:
                bad.append(f"{order}_r{run}:{nm}_rc_{r[k]}")
    for k, nm in (("rd", "session"), ("rd2", "session2")):
        if r.get(k) not in (None, 0):
            bad.append(f"{order}_r{run}:{nm}_rc_{r[k]}")
    return bad


def unprofiled_failure(order: str, r: dict) -> str:
    """Why an unprofiled user of the order failed ('' when none did): the case cannot judge (INFRA_ERROR)."""
    if order.startswith("pmc"):
        return ""
    keys = ("ru", "ru2") if order.endswith("2") else ("ru",)
    bad = [f"{k}={r.get(k)}" for k in keys if r.get(k) not in (None, 0)]
    return f"unprofiled user failed in {order} ({', '.join(bad)})" if bad else ""


def order_findings(order: str, run: int, r: dict, w: int) -> list[Finding]:
    """The order's findings: exit-status failures (new) and the oracle's failures, which are the known defect only
    when no process of the order failed."""
    ex = exit_failures(order, run, r)
    items = order_failures(order, run, r, w)
    items = [b for b in items if not b.split(":", 1)[1].startswith("user_rc_")]  # judged by exit_failures
    out = [Finding(b.split(":", 1)[0], b.split(":", 1)[1], b) for b in ex]
    return out + [Finding(b.split(":", 1)[0], b.split(":", 1)[1], b, None if ex else known_key(b)) for b in items]


def known_key(item: str) -> str | None:
    """A device session next to --pmc users reads too little and the users' values go wrong; two --pmc users on the GPU
    get wrong values. Two device sessions or a user that fails are not that defect."""
    order, check = item.split(":", 1)
    if order.startswith("pmc") and (
        check.startswith("session_total_") or check.startswith("user_exact_") or check.startswith("user2_exact_")
    ):
        return "concurrent_counter_sessions"
    return None


def control_verdict(
    ctx: CaseContext, order: str, res: dict, want: int, rdna: bool, pl: str, ev: dict
) -> Verdict | None:
    """None when a control order's session counted the unprofiled user(s), else why the case cannot judge."""
    t = res.get("total")
    if ok_total(t, want):
        return None
    kind, why = precondition(rdna, t, want, pl)
    if kind == "precondition":
        warn = res.get("warning")
        if not warn:
            return Verdict(
                FAIL,
                findings=[
                    Finding(
                        order,
                        "documented_perf_level_warning_missing",
                        f"control total {t} of {want}; {why}; no console carries the SDK's performance-level warning",
                    )
                ],
            )
        ctx.log(f"SDK warning: {warn[0]}:{warn[1]}: {warn[3]}")
        return Verdict(UNSUPPORTED, reason=f"{why}; SDK warning in {warn[0]}:{warn[1]} (level {warn[2]})", evidence=ev)
    blind = no_counting_privilege(res, t, want)
    if blind:
        return Verdict(UNSUPPORTED, reason=blind, evidence=dict(ev, session_caps=res["session_caps"]))
    return Verdict(
        INFRA_ERROR,
        reason=f"device session does not count the unprofiled user(s) ({order}, total {t} of {want}) {why}",
        evidence=ev,
    )


def run(ctx: CaseContext) -> Verdict:
    v = need_counters(ctx, "SQ_WAVES")
    if v:
        return v
    if not ctx.sh(f"test -x {join([ctx.node.rock_dir + '/bin/rocprof-sys-run'])}").ok:
        return Verdict(INFRA_ERROR, reason="rocprof-sys-run not found in --rock-dir")
    require_root_or_sudo(ctx.facts(), "the device-wide counting session runs as root")
    hw = ctx.hw()
    g = (ctx.facts().get("rocr_visible_devices") or "0").split(",")[0]
    w = fixed_waves(hw)
    rdna = hw.get("gfx", "").startswith("gfx1")
    pl = ctx.tool("perf_level_info.py", "info", g)
    ctx.log(pl)
    ev: dict = {}
    if rdna:
        ev.update(perf_level=field(pl, "level"), kfd_profiler=field(pl, "kfd_profiler"))
        if field(pl, "perf_level_needed") == "1":
            doc = ctx.tool("perf_level_info.py", "doctor")
            ctx.log(doc)
            ev["doctor_perf_level_lines"] = field(doc, "perf_level_lines")
    findings: list[Finding] = []
    for r in range(1, repeats(2) + 1):
        for order in ORDERS:
            _, res = ctx.node.python_script(
                f"{ctx.src}/counter_sessions_driver.py",
                [
                    "--order",
                    order,
                    "--dir",
                    ctx.path(f"{order}_r{r}"),
                    "--gpu",
                    g,
                    "--bin",
                    ctx.binaries["pmc_fixed"],
                    "--rocprofv3",
                    ctx.rocprofv3,
                    "--waves",
                    str(w),
                    "--tools",
                    ctx.src,
                    "--sys-run",
                    ctx.node.rock_dir + "/bin/rocprof-sys-run",
                ],
                timeout=3600,
                stall=ctx.case.stall,
                label=f"{order}_r{r}",
            )
            if not res.get("session_started", True):
                return Verdict(INFRA_ERROR, reason=f"device session did not start (order {order}, run {r})")
            t = res.get("total")
            ctx.log(f"order={order} run={r} " + " ".join(f"{k}={res.get(k)}" for k in sorted(res) if k != "warning"))
            ev[f"{order}_r{r}_total"] = t
            why = unprofiled_failure(order, res)
            if why:
                return Verdict(INFRA_ERROR, reason=f"{why}, run {r}", evidence=ev)
            if order in ("plain1", "plain2") and not exit_failures(order, r, res):  # a failed session is a finding
                cv = control_verdict(ctx, order, res, (4000 if order == "plain1" else 8000) * w, rdna, pl, ev)
                if cv:
                    return cv
            findings += order_findings(order, r, res, w)
    return Verdict.from_findings(findings, evidence=ev).mark_checked("concurrent_counter_sessions")
