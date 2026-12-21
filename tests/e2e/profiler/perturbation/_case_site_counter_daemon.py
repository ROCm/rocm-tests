# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A site counter daemon next to a user's counter job, on the whole node.

One root rocprof-sys device-counter session (ROCPROFSYS_GPU_PERF_COUNTERS=SQ_WAVES, the way a site counter daemon
samples devices) on every GPU, while a user process per GPU launches 4,000 kernels of a fixed wave count, plainly, under
rocprofv3 --pmc, and under --pmc with no daemon (the control for the users' values); 2 runs. Oracle: with the users'
--pmc both are right (the daemon's total within 1% of the waves launched; the users' share of wrong dispatches no higher
than in the control plus 0.1 point) or one of them is refused loudly (rocprofv3 refuses a user with a message, by the
shared ``refusal_outcome`` rule, or a console line names the other counter session while every run exits 0); never
wrong values with nothing said. A crash or other non-zero exit of a user under --pmc or of the daemon is a finding,
never "loud"; control users (unprofiled, or under --pmc without the daemon) that fail or write no rows are INFRA_ERROR.
The daemon holds the GPUs for max(90 s, 60 s + 3x a timed user run under --pmc) and must still run when the last user
ends. Other warning lines are counted and reported. Device counting is
node-wide: every GPU must be idle. Needs root or passwordless sudo.

On RDNA GPUs without KFD profiler interface v2, device counting needs the GPU performance level profile_standard (the
rocprofv3 documentation's "Setting GPU performance level for PMC profiling"): at another level a plain daemon total of
about 0 is that documented precondition not met (not applicable, with the SDK's warning quoted); a missing warning is a
failure. The case never changes the performance level.
"""

from __future__ import annotations

from tests.common.profiler.command import join
from tests.common.profiler.node_helper.refusal import refusal_outcome
from tests.common.profiler.priv import require_root_or_sudo
from tests.common.profiler.verdict import FAIL, INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler._counters import fixed_waves, need_counters
from tests.e2e.profiler.perturbation._util import checked, drive, gpus, kv, no_result, run_exits

MODES = ("plain", "pmc", "pmc_alone")


def aggregate(rows: list[dict]) -> dict:
    agg: dict = {}
    for r in rows:
        a = agg.setdefault(
            r["mode"],
            {
                "ok_daemon": True,
                "failed": 0,
                "seen": 0,
                "wrong": 0,
                "totals": [],
                "zero": True,
                "low": True,
                "named": 0,
                "warn": 0,
            },
        )
        t, e = r.get("total"), r.get("expected_waves")
        a["totals"].append(t)
        a["zero"] &= t is not None and e is not None and t < 0.05 * e
        a["low"] &= t is not None and e is not None and t < 0.95 * e
        a["failed"] += int((r.get("daemon_rc") or 0) != 0) + int(r.get("users_failed") or 0)
        a["seen"] += int(r.get("user_dispatches") or 0)
        a["wrong"] += int(r.get("user_wrong_dispatches") or 0)
        a["named"] += int(r.get("conflict_lines") or 0)
        a["warn"] += int(r.get("warning_lines") or 0)
        if r["mode"] != "pmc_alone":
            a["ok_daemon"] &= t is not None and e is not None and abs(t - e) <= 0.01 * e
    return agg


def _pct(a: dict) -> float:
    return 100 * a["wrong"] / a["seen"] if a["seen"] else -1


def precondition(pl: dict) -> str:
    """'' when a near-zero plain total on RDNA is the documented performance-level precondition not met, else why
    it is not."""
    lvl, applies = pl.get("level", ""), pl.get("perf_level_needed", "")
    if applies == "1" and lvl and lvl not in ("unknown", "profile_standard"):
        return ""
    if applies == "1" and lvl == "profile_standard":
        return "device counting reads 0 at profile_standard"
    return f"device counting reads 0 (perf_level={lvl or 'unknown'}, perf_level_needed={applies or 'NA'})"


def exits(rows: list[dict]) -> tuple[list[Finding], int, Verdict | None]:
    """(exit-status findings, users of the pmc mode refused by rocprofv3, INFRA_ERROR verdict or None). The daemon is
    profiled in every mode (rocprof-sys): a failure is a finding; it must still run when the last user ends (else its
    hold was too short: INFRA_ERROR). Users under --pmc next to the daemon: a refusal (``refusal_outcome``) is loud and
    fine, any other non-zero exit is a finding. Users of the control modes (plain: unprofiled; pmc_alone: the control
    for the users' values) that fail mean the case cannot judge (INFRA_ERROR)."""
    runs, refused = [], 0
    for r in rows:
        mode, tag = r["mode"], f"{r['mode']}_r{r.get('run')}"
        if mode != "pmc_alone":
            runs.append(
                {"rc": r.get("daemon_rc"), "profiled": True, "where": f"{tag}_daemon", "text": r.get("daemon_tail", "")}
            )
        for u in r.get("users") or ():
            where = f"{tag}_user{u.get('gpu')}"
            if mode != "pmc":
                runs.append({"rc": u.get("rc"), "profiled": False, "where": where})
                continue
            rf = refusal_outcome(u.get("rc"), u.get("tail", ""), program_ran=bool(u.get("ran")))
            if rf.refused:
                refused += 1
                continue
            runs.append({"rc": u.get("rc"), "profiled": True, "where": where, "text": u.get("tail", "")})
    found, infra = run_exits(runs)
    if infra:
        return [], 0, infra
    if not found:
        early = [
            f"{r['mode']}_r{r.get('run')}"
            for r in rows
            if r.get("daemon_alive_at_end") is False and r["mode"] != "pmc_alone"
        ]
        if early:
            return [], 0, Verdict(INFRA_ERROR, reason=f"the daemon ended before the last user ({', '.join(early)})")
    return found, refused, None


def judge(res: dict, rdna: bool = False, pl: dict | None = None) -> Verdict:  # noqa: C901 - the checks in their order
    pl = pl or {}
    if res.get("idle_wait_left"):
        return Verdict(INFRA_ERROR, reason=f"other GPU processes running (pids {res['idle_wait_left']})")
    rows = res.get("rows", [])
    agg = aggregate(rows)
    if not all(m in agg for m in MODES):
        return Verdict(INFRA_ERROR, reason=f"missing rows ({len(rows)})")
    p, c, pln = agg["pmc"], agg["pmc_alone"], agg["plain"]
    xf, refused, infra = exits(rows)
    if infra:
        return infra
    if c["failed"] or not c["seen"]:
        return Verdict(
            INFRA_ERROR, reason=f"control users under --pmc without the daemon: {c['failed']} failed, {c['seen']} rows"
        )
    # loud: rocprofv3 refused a user with a message, or a line names the other session while every run exited 0
    loud = refused > 0 or (p["named"] > 0 and not xf)
    users_wrong = _pct(p) > _pct(c) + 0.1
    silent = (not loud) and (not p["ok_daemon"] or users_wrong)
    ev = {
        "plain_daemon_totals": pln["totals"],
        "pmc_daemon_totals": p["totals"],
        "expected_waves": rows[0].get("expected_waves"),
        "loud_failures": p["failed"],
        "refused_users": refused,
        "conflict_lines": p["named"],
        "daemon_hold_s": res.get("hold_s"),
        "other_warning_lines": p["warn"],
        "user_wrong_pct_with_daemon": round(_pct(p), 3),
        "user_wrong_pct_without_daemon": round(_pct(c), 3),
    }
    if rdna:
        ev.update(perf_level=pl.get("level"), kfd_profiler=pl.get("kfd_profiler"))
    if xf:
        return Verdict.from_findings(xf, evidence=ev)
    if not (pln["ok_daemon"] and pln["failed"] == 0):
        plain_zero = pln["zero"] and pln["failed"] == 0
        why = precondition(pl) if rdna and plain_zero else "control daemon or users wrong, not zero"
        if rdna and plain_zero and not why:
            warn = next((r["pl_warning"] for r in rows if r.get("pl_warning")), None)
            if not warn:
                return Verdict(
                    FAIL,
                    findings=[
                        Finding(
                            "plain",
                            "documented_perf_level_warning_missing",
                            f"plain daemon reads ~0 at level {pl.get('level')}, no console "
                            "carries the SDK's performance-level warning",
                        )
                    ],
                    evidence=ev,
                )
            return Verdict(
                UNSUPPORTED,
                reason=f"documented precondition not met: GPU performance level "
                f"{pl.get('level')}, not profile_standard (SDK warning {warn[0]}:{warn[1]}: {warn[3]})",
                evidence=ev,
            )
        return Verdict(
            INFRA_ERROR,
            reason=f"daemon wrong without a user profiler (control){': ' + why if rdna else ''}",
            evidence=ev,
        )
    if not silent:
        return Verdict(PASS, evidence=ev)
    f = []
    if p["low"]:
        f.append(
            Finding("pmc", "daemon_reads_too_little", f"daemon totals {p['totals']}", "concurrent_counter_sessions")
        )
    elif not p["ok_daemon"]:
        f.append(Finding("pmc", "daemon_total_not_the_waves_launched_and_not_low", f"daemon totals {p['totals']}"))
    if users_wrong:
        f.append(
            Finding(
                "pmc",
                "users_values_wrong",
                f"{_pct(p):.3f}% vs {_pct(c):.3f}% without the daemon",
                "concurrent_counter_sessions",
            )
        )
    return Verdict.from_findings(f, evidence=ev)


def run(ctx: CaseContext) -> Verdict:
    v = need_counters(ctx, "SQ_WAVES")
    if v:
        return v
    if not ctx.sh(f"test -x {join([ctx.node.rock_dir + '/bin/rocprof-sys-run'])}").ok:
        return Verdict(INFRA_ERROR, reason="rocprof-sys-run not found in --rock-dir")
    require_root_or_sudo(ctx.facts(), "the device-counter daemon runs as root")
    hw, g = ctx.hw(), gpus(ctx)
    rdna = hw.get("gfx", "").startswith("gfx1")
    pl = kv(ctx.tool("perf_level_info.py", "info", g[0])) if rdna else {}
    spec = {"bin": ctx.binaries["pmc_fixed"], "gpus": g, "waves": fixed_waves(hw), "tools": ctx.src, "runs": 2}
    res, tail = drive(ctx, "site_counter_daemon.py", spec, timeout=2400)
    if res is None:
        return no_result("site_counter_daemon.py", tail)
    return checked(judge(res, rdna, pl), "concurrent_counter_sessions")
