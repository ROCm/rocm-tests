# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A site counter daemon next to a user's counter job, on the whole node.

One root rocprof-sys device-counter session (ROCPROFSYS_GPU_PERF_COUNTERS=SQ_WAVES, the way a site counter daemon
samples devices) on every GPU, while a user process per GPU launches 4,000 kernels of a fixed wave count, plainly, under
rocprofv3 --pmc, and under --pmc with no daemon (the control for the users' values); 2 runs. Oracle: with the users'
--pmc both are right (the daemon's total within 1% of the waves launched; the users' share of wrong dispatches no higher
than in the control plus 0.1 point) or one of them fails loudly (non-zero exit, or a console line that names the counter
conflict); never wrong values with nothing said. Other warning lines are counted and reported. Device counting is
node-wide: every GPU must be idle. Needs root or passwordless sudo.

On RDNA GPUs without KFD profiler interface v2, device counting needs the GPU performance level profile_standard (the
rocprofv3 documentation's "Setting GPU performance level for PMC profiling"): at another level a plain daemon total of
about 0 is that documented precondition not met (not applicable, with the SDK's warning quoted); a missing warning is a
failure. The case never changes the performance level.
"""

from __future__ import annotations

from tests.common.profiler.command import join
from tests.common.profiler.priv import require_root_or_sudo
from tests.common.profiler.verdict import FAIL, INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler._counters import fixed_waves, need_counters
from tests.e2e.profiler.perturbation._util import checked, drive, gpus, kv, no_result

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


def judge(res: dict, rdna: bool = False, pl: dict | None = None) -> Verdict:
    pl = pl or {}
    if res.get("idle_wait_left"):
        return Verdict(INFRA_ERROR, reason=f"other GPU processes running (pids {res['idle_wait_left']})")
    rows = res.get("rows", [])
    agg = aggregate(rows)
    if not all(m in agg for m in MODES):
        return Verdict(INFRA_ERROR, reason=f"missing rows ({len(rows)})")
    p, c, pln = agg["pmc"], agg["pmc_alone"], agg["plain"]
    loud = p["failed"] > 0 or p["named"] > 0
    users_wrong = _pct(p) > _pct(c) + 0.1
    silent = (not loud) and (not p["ok_daemon"] or users_wrong)
    ev = {
        "plain_daemon_totals": pln["totals"],
        "pmc_daemon_totals": p["totals"],
        "expected_waves": rows[0].get("expected_waves"),
        "loud_failures": p["failed"],
        "conflict_lines": p["named"],
        "other_warning_lines": p["warn"],
        "user_wrong_pct_with_daemon": round(_pct(p), 3),
        "user_wrong_pct_without_daemon": round(_pct(c), 3),
    }
    if rdna:
        ev.update(perf_level=pl.get("level"), kfd_profiler=pl.get("kfd_profiler"))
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
