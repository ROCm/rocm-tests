# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Queue state restored after attach and detach; observer counters on the same GPU before and after.

An attach-ready target's MQDs (KFD debugfs mqds) before and after rocprofv3 attaches with --pmc, and a second target's
before and after a PC-sampling attach. Oracle: both attach sessions collect data, and each target's MQD lines after the
detach hold the same settings as before its attach: perf-count and pipeline-statistics enables, resource limits and CU
masks (gfx9 MQD layout); the queue count is unchanged. Impact check: an observer process runs 300 fixed-size dispatches
under --pmc SQ_WAVES on the same GPU before the first attach and after the --pmc detach; every dispatch must report the
fixed wave count both times. MQD fields that change between two reads 2 s apart before an attach (runtime state) are
left out and reported. Every attach session and observer run must exit 0, and each attach-ready target
(ROCP_TOOL_ATTACH=1) must stay alive: a target that dies is a finding, not "debugfs not readable". BLOCKED only when
mqds cannot be read or the target's queues are not listed there. CDNA (gfx9 MQD layout) only; needs root or
passwordless sudo (debugfs, attach).
"""

from __future__ import annotations

from tests.common.profiler.priv import require_root_or_sudo
from tests.common.profiler.verdict import BLOCKED, INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler._counters import fixed_waves, need_counters
from tests.e2e.profiler.perturbation._util import checked, drive, gpus, need_feature, no_result, run_exits


def _target_died(res: dict, sfx: str, where: str) -> Finding | None:
    rc, tail = res.get(f"target_rc{sfx}"), res.get(f"target_tail{sfx}", "")
    if rc is None:
        return None
    exits, _ = run_exits([{"rc": rc, "profiled": True, "where": where, "text": tail}])
    detail = exits[0].detail if exits else f"exit {rc}"
    return Finding(where, "attach_ready_target_died", f"the attach-ready target ended early ({detail})")


def _pre(res: dict, n_key: str, alive_key: str, sfx: str, where: str) -> Verdict | None:
    """Verdict when a target's queues could not be read before its attach."""
    if alive_key in res and not res[alive_key]:
        f = _target_died(res, sfx, where) or Finding(where, "attach_ready_target_died", "target ended before the read")
        return Verdict.from_findings([f])
    n0 = res.get(n_key)
    if n0 is None or n0 < 0:
        return Verdict(BLOCKED, reason="KFD debugfs mqds not readable")
    if n0 == 0:
        what = "the target's" if where == "pmc" else "second target's"
        return Verdict(BLOCKED, reason=f"{what} queues are not in KFD debugfs mqds (host pid namespace needed)")
    return None


def judge(res: dict) -> Verdict:  # noqa: C901 - the checks in their order
    v = _pre(res, "n0", "target_alive", "", "pmc")
    if v:
        return v
    if "n0p" in res or "target_alive_p" in res:
        v = _pre(res, "n0p", "target_alive_p", "_p", "pcs")
        if v:
            return v
    keys = ("n0", "n1", "n0p", "n2", "d1", "d2", "ob_w", "ob_n", "oa_w", "oa_n", "pmc_rows", "pcs_samples")
    ev = {k: res.get(k) for k in keys}
    ev.update({k: res[k] for k in ("self_changing_pmc", "self_changing_pcs") if k in res})
    reported = [
        f"{t} target: MQD fields that change without a profiler, left out: {res[k]}"
        for t, k in (("pmc", "self_changing_pmc"), ("pcs", "self_changing_pcs"))
        if res.get(k, "none") != "none"
    ]
    exits, _ = run_exits(
        [
            {"rc": res.get("ob_rc"), "profiled": True, "where": "observer_before"} if "ob_rc" in res else None,
            {"rc": res.get("oa_rc"), "profiled": True, "where": "observer_after_pmc"} if "oa_rc" in res else None,
            *[
                {"rc": res[k]["rc"], "profiled": True, "where": f"attach_{k[7:]}", "text": res[k].get("tail", "")}
                for k in ("attach_pmc", "attach_pcs")
                if isinstance(res.get(k), dict)
            ],
        ]
    )
    exits += [f for f in (_target_died(res, "", "pmc"), _target_died(res, "_p", "pcs")) if f]
    if not res.get("ob_n"):
        if exits:
            return Verdict.from_findings(exits, reported=reported, evidence=ev)
        return Verdict(INFRA_ERROR, reason="observer wrote no counter rows", evidence=ev)
    if res.get("ob_w") != 0:
        return Verdict(INFRA_ERROR, reason="observer counts wrong before any attach", evidence=ev)
    unreadable = [
        Finding(t, "attach_output_unreadable", f"{res[k]} files could not be read")
        for t, k in (("pmc", "pmc_unreadable"), ("pcs", "pcs_unreadable"))
        if res.get(k)
    ]
    if not ((res.get("pmc_rows") or 0) > 0 and (res.get("pcs_samples") or 0) > 0):
        return Verdict.from_findings(
            [
                *unreadable,
                Finding(
                    "attach",
                    "attach_session_collected_nothing",
                    f"pmc rows {res.get('pmc_rows')}, pc samples " f"{res.get('pcs_samples')}",
                ),
                *exits,
            ],
            reported=reported,
            evidence=ev,
        )
    d1, d2 = res.get("d1", "none"), res.get("d2", "none")
    if (
        (d1, d2) == ("none", "none")
        and res.get("n1") == res["n0"]
        and res.get("n2") == res["n0p"]
        and res.get("oa_w") == 0
        and (res.get("oa_n") or 0) > 0
        and not exits
        and not unreadable
    ):
        return Verdict(PASS, reported=reported, evidence=ev)
    perfcount = any(".compute_perfcount_enable:" in x for x in d1.split(";"))
    known = "pmc_detach_leaves_perfcount"
    f = [
        Finding("pmc", x.split(":")[0], x, known if ".compute_perfcount_enable:" in x else None)
        for x in d1.split(";")
        if x != "none"
    ]
    if d2 != "none":
        f.append(Finding("pcs", "mqd_changed", d2))
    if res.get("n1") != res["n0"]:
        f.append(Finding("pmc", "queue_count", f"{res.get('n1')} vs {res['n0']}"))
    if res.get("n2") != res["n0p"]:
        f.append(Finding("pcs", "queue_count", f"{res.get('n2')} vs {res['n0p']}"))
    if not (res.get("oa_n") or 0) > 0:
        f.append(Finding("observer", "no_rows_after_pmc_detach", "observer wrote no rows after the detach"))
    elif res.get("oa_w") != 0:
        f.append(
            Finding(
                "observer",
                "wrong_after_pmc_detach",
                f"{res.get('oa_w')}/{res.get('oa_n')} dispatches off " "the fixed wave count",
                known if perfcount else None,
            )
        )
    return Verdict.from_findings(f + unreadable + exits, reported=reported, evidence=ev)


def run(ctx: CaseContext) -> Verdict:
    v = need_counters(ctx, "SQ_WAVES")
    if v:
        return v
    hw = ctx.hw()
    if hw.get("family") != "cdna":
        return Verdict(UNSUPPORTED, reason=f"needs a CDNA GPU (gfx9 MQD dword layout), not {hw.get('gfx')}")
    v = need_feature(ctx, "pcs_host_trap")
    if v:
        return v
    require_root_or_sudo(ctx.facts(), "reads KFD debugfs mqds and attaches")
    spec = {
        "attach_target": ctx.binaries["attach_target"],
        "pmc_fixed": ctx.binaries["pmc_fixed"],
        "waves": fixed_waves(hw),
        "num_xcc": hw.get("num_xcc") or 1,
        "gpu": gpus(ctx)[0],
    }
    res, tail = drive(ctx, "mqd_restored.py", spec, timeout=900)
    if res is None:
        return no_result("mqd_restored.py", tail)
    return checked(judge(res), "pmc_detach_leaves_perfcount")
