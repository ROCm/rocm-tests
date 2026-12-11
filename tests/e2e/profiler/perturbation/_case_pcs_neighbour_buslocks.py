# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""PC sampling and the rest of the node: bus locks and neighbours.

A launch-heavy process under host-trap PC sampling (1 ms) on one GPU, then under stochastic PC sampling at the largest
interval rocprofv3-avail lists for that GPU (skipped when it offers no stochastic method); an unprofiled victim on
another GPU runs a launch loop and a CPU-only copy loop, alone and next to the sampled process in PAIRS (5) alternating
pairs per method. CPU bus locks are counted system-wide with perf (event r0125, needs root or passwordless sudo).
Oracle per method: the median slowdown over the pairs (with / alone - 1, launch and copy) within 5%; above 5% but within
the victim's own spread when alone (max - min over median, in percent) is INCONCLUSIVE. A slowdown beyond that is the
known bus-lock defect only with its signature, bus locks while sampling at least BUSLOCK_FACTOR (10) times the idle
count and at least BUSLOCK_MIN per 3 s; without it the slowdown is new. The sampled process must have started and still
run when the victim finished, else a new failure (no neighbour was there to judge). Pairs during which other GPU
processes ran on the node (the effect is node-wide) are left out; fewer than MIN_CLEAN (3) clean pairs is INCONCLUSIVE;
in a child pid namespace that count cannot be made and is reported.
"""

from __future__ import annotations

from tests.common.profiler.priv import require_root_or_sudo
from tests.common.profiler.verdict import BLOCKED, INCONCLUSIVE, INFRA_ERROR, PASS, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import drive, gpus, median, need_feature, no_result, opt_app_verdict

TAG = {"host_trap": "pc_sampling", "stochastic": "stochastic"}
KNOWN = "pcs_neighbour_bus_locks"
PAIRS = 5
LIMIT_PCT = 5.0
BUSLOCK_FACTOR = 10
BUSLOCK_MIN = 10000
MIN_CLEAN = 3


def pct(a: float, b: float) -> float:
    return round(100 * (a / b - 1), 1) if b else 0.0


def method(meth: str, r: dict, idle) -> tuple[list[Finding], list[str], dict, dict]:
    """(findings, inconclusive reasons, evidence, metrics) of one method's pairs."""
    t, ev, metrics = TAG[meth], {}, {}
    pairs = r.get("pairs") or []
    dead = [p for p in pairs if p.get("with") is None or not p.get("running_at_end")]
    if not pairs or dead:
        d = dead[0] if dead else {}
        why = f"sampled neighbour not running while the victim ran (exit status {d.get('agg_rc')}, {len(pairs)} pairs)"
        return [Finding(meth, "sampled_neighbour_ended_early", why)], [], ev, metrics
    other = [p.get("other_gpu_processes") for p in pairs]
    clean = [p for p in pairs if not p.get("other_gpu_processes")]
    ev[f"pairs_with_other_gpu_processes_{t}"] = len(pairs) - len(clean)
    if len(clean) < MIN_CLEAN:
        return (
            [],
            [f"{meth}: other GPU processes on the node in {len(pairs) - len(clean)} of {len(pairs)} pairs ({other})"],
            ev,
            metrics,
        )
    pairs = clean
    la = [p["alone"][0] for p in pairs]
    ma = [p["alone"][1] for p in pairs]
    sl = [pct(p["with"][0], p["alone"][0]) for p in pairs]
    sm = [pct(p["with"][1], p["alone"][1]) for p in pairs]
    noise = max(100 * (max(x) - min(x)) / float(median(x) or 1) for x in (la, ma))
    pl, pm = float(median(sl) or 0), float(median(sm) or 0)
    bl = [p.get("buslocks") for p in pairs if p.get("buslocks") is not None]
    blm = median(bl)
    ev.update(
        {
            f"victim_launch_slowdown_pct_{t}": sl,
            f"victim_memcpy_slowdown_pct_{t}": sm,
            f"victim_alone_spread_pct_{t}": round(noise, 1),
            f"buslocks_3s_with_{t}": bl,
            f"other_gpu_processes_{t}": other,
        }
    )
    metrics.update({f"victim_launch_slowdown_pct_{t}": pl, f"victim_memcpy_slowdown_pct_{t}": pm})
    worst = max(pl, pm)
    if worst <= LIMIT_PCT:
        return [], [], ev, metrics
    if worst <= LIMIT_PCT + noise:
        return [], [f"{meth}: median slowdown {worst}% within the victim's alone spread {noise:.1f}%"], ev, metrics
    sig = blm is not None and blm >= BUSLOCK_MIN and blm >= BUSLOCK_FACTOR * float(idle or 0)
    detail = f"victim launch +{pl}%, copy +{pm}% (median of {len(pairs)} pairs); bus locks per 3 s {blm} vs idle {idle}"
    return [Finding(meth, "neighbour_slowed", detail, KNOWN if sig else None)], [], ev, metrics


def judge(res: dict) -> Verdict:
    v = opt_app_verdict(res.get("opt_app"))
    if v:
        return v
    idle = res.get("buslocks_idle")
    ev: dict = {"buslocks_3s_idle": idle}
    if not res.get("stochastic_interval"):
        ev["stochastic"] = "not_offered"
    bad, band, metrics, rep = [], [], {}, []
    for meth, r in (res.get("methods") or {}).items():
        if r.get("hipfail"):
            return Verdict.from_findings(
                [Finding("victim", f"unprofiled_victim_hip_call_fails_next_to_pc_sampling_{meth}", r["hipfail"])]
            )
        v = opt_app_verdict([r.get("agg_check")])
        if v:
            return v
        f, b, e, m = method(meth, r, idle)
        bad += f
        band += b
        ev.update(e)
        metrics.update(m)
        if any(p.get("other_gpu_processes") is None for p in r.get("pairs") or ()):
            rep.append(f"{meth}: other GPU processes not counted (child pid namespace: KFD lists host pids)")
    if not res.get("methods"):
        return Verdict(INFRA_ERROR, reason="no PC-sampling method ran", evidence=ev)
    if bad:
        return Verdict.from_findings(bad, evidence=ev, metrics=metrics, reported=rep).mark_checked(KNOWN)
    if band:
        return Verdict(INCONCLUSIVE, reason="; ".join(band), evidence=ev, metrics=metrics, reported=rep)
    return Verdict(PASS, evidence=ev, metrics=metrics, reported=rep).mark_checked(KNOWN)


def run(ctx: CaseContext) -> Verdict:
    v = need_feature(ctx, "pcs_host_trap")
    if v:
        return v
    require_root_or_sudo(ctx.facts(), "perf counts CPU bus locks system-wide")
    if not ctx.sh("command -v perf").ok:
        return Verdict(BLOCKED, reason="perf (linux-tools) not found on the test node")
    spec = {
        "bin": ctx.binaries["opt_app"],
        "gpus": gpus(ctx),
        "stochastic": not need_feature(ctx, "pcs_stochastic"),
        "pairs": PAIRS,
    }
    res, tail = drive(ctx, "pcs_neighbour_buslocks.py", spec, timeout=3600)
    if res is None:
        return no_result("pcs_neighbour_buslocks.py", tail)
    return judge(res)
