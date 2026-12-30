# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""PC sampling and the rest of the node: bus locks and neighbours.

A launch-heavy process under host-trap PC sampling (1 ms) on one GPU, then under stochastic PC sampling at the largest
interval rocprofv3-avail lists for that GPU (skipped when it offers no stochastic method); an unprofiled victim on
another GPU runs a launch loop and a CPU-only copy loop, alone and next to the sampled process in PAIRS (5) pairs per
method (which run of a pair comes first alternates). CPU bus locks are counted system-wide with perf (event r0125, needs
root or passwordless sudo). Oracle per method: the median slowdown over the pairs (with / alone - 1, launch and copy)
within 5%; above 5% but within the victim's own spread when alone (max - min over median, in percent) is INCONCLUSIVE. A
slowdown beyond that is the known bus-lock defect only with its signature, bus locks while sampling at least
BUSLOCK_FACTOR (10) times the idle count and at least BUSLOCK_MIN per 3 s; without it the slowdown is new. The sampled
process must have started and still run when the victim finished, else a new failure (no neighbour was there to judge).
Pairs during which other GPU processes ran on the node (the effect is node-wide) are left out; fewer than MIN_CLEAN (3)
clean pairs is INCONCLUSIVE; in a child pid namespace that count cannot be made and is reported. The victim must exit 0
alone (else INFRA_ERROR; a copy loop at its 600 s limit too); failing next to the sampled process is a finding, and so
is a sampled process that exits other than 0 or 143 after its SIGTERM. The bus-lock key counts as checked only when a
slowdown was judged.
"""

from __future__ import annotations

from tests.common.profiler.priv import require_root_or_sudo
from tests.common.profiler.verdict import BLOCKED, INCONCLUSIVE, INFRA_ERROR, PASS, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import (
    drive,
    gpus,
    median,
    need_feature,
    no_result,
    opt_app_verdict,
    run_exits,
)

TAG = {"host_trap": "pc_sampling", "stochastic": "stochastic"}
KNOWN = "pcs_neighbour_bus_locks"
PAIRS = 5
LIMIT_PCT = 5.0
BUSLOCK_FACTOR = 10
BUSLOCK_MIN = 10000
MIN_CLEAN = 3


def pct(a: float, b: float) -> float:
    return round(100 * (a / b - 1), 1) if b else 0.0


def pair_exits(meth: str, pairs: list[dict]) -> tuple[list[Finding], Verdict | None]:
    """Exit-status findings of one method's pairs: the sampled process after its SIGTERM (0 or 143), the victim's launch
    loop next to it; an INFRA_ERROR verdict when the victim failed alone (launch loop or copy loop at its limit)."""
    runs: list[dict] = []
    for k, p in enumerate(pairs):
        vr, ct = p.get("victim_rc") or {}, p.get("copy_timed_out") or {}
        if ct.get("alone"):
            return [], Verdict(INFRA_ERROR, reason=f"{meth} pair {k}: the victim's copy loop hit its limit alone")
        runs.append({"rc": vr.get("alone", 0), "profiled": False, "where": f"{meth}_pair{k}_victim_alone"})
        if "agg_stop_rc" in p and p.get("running_at_end"):
            runs.append(
                {
                    "rc": p["agg_stop_rc"],
                    "profiled": True,
                    "where": f"{meth}_pair{k}_sampled",
                    "text": p.get("agg_tail", ""),
                    "expected": (0, 143),
                }
            )
    found, infra = run_exits(runs)
    if infra:
        return [], infra
    for k, p in enumerate(pairs):
        rc = (p.get("victim_rc") or {}).get("with")
        if rc not in (None, 0):
            found.append(
                Finding(meth, "unprofiled_victim_fails_next_to_pc_sampling", f"pair {k}: victim launch loop rc {rc}")
            )
    return found, None


def method(meth: str, r: dict, idle) -> tuple[list[Finding], list[str], dict, dict, bool]:
    """(findings, inconclusive reasons, evidence, metrics, whether the slowdown was judged) of one method's pairs."""
    t, ev, metrics = TAG[meth], {}, {}
    pairs = r.get("pairs") or []
    dead = [p for p in pairs if p.get("with") is None or not p.get("running_at_end")]
    if not pairs or dead:
        d = dead[0] if dead else {}
        why = f"sampled neighbour not running while the victim ran (exit status {d.get('agg_rc')}, {len(pairs)} pairs)"
        return [Finding(meth, "sampled_neighbour_ended_early", why)], [], ev, metrics, False
    other = [p.get("other_gpu_processes") for p in pairs]
    clean = [p for p in pairs if not p.get("other_gpu_processes")]
    ev[f"pairs_with_other_gpu_processes_{t}"] = len(pairs) - len(clean)
    if len(clean) < MIN_CLEAN:
        return (
            [],
            [f"{meth}: other GPU processes on the node in {len(pairs) - len(clean)} of {len(pairs)} pairs ({other})"],
            ev,
            metrics,
            False,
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
        return [], [], ev, metrics, True
    if worst <= LIMIT_PCT + noise:
        return (
            [],
            [f"{meth}: median slowdown {worst}% within the victim's alone spread {noise:.1f}%"],
            ev,
            metrics,
            True,
        )
    sig = blm is not None and blm >= BUSLOCK_MIN and blm >= BUSLOCK_FACTOR * float(idle or 0)
    detail = f"victim launch +{pl}%, copy +{pm}% (median of {len(pairs)} pairs); bus locks per 3 s {blm} vs idle {idle}"
    return [Finding(meth, "neighbour_slowed", detail, KNOWN if sig else None)], [], ev, metrics, True


def judge(res: dict) -> Verdict:
    v = opt_app_verdict(res.get("opt_app"))
    if v:
        return v
    idle = res.get("buslocks_idle")
    ev: dict = {"buslocks_3s_idle": idle}
    if not res.get("stochastic_interval"):
        ev["stochastic"] = "not_offered"
    bad, band, metrics, rep, judged = [], [], {}, [], False
    for meth, r in (res.get("methods") or {}).items():
        if r.get("hipfail"):
            return Verdict.from_findings(
                [Finding("victim", f"unprofiled_victim_hip_call_fails_next_to_pc_sampling_{meth}", r["hipfail"])]
            )
        v = opt_app_verdict([r.get("agg_check")])
        if v:
            return v
        xf, infra = pair_exits(meth, r.get("pairs") or [])
        if infra:
            return infra
        f, b, e, m, j = method(meth, r, idle)
        judged |= j
        bad += xf + f
        band += b
        ev.update(e)
        metrics.update(m)
        if any(p.get("other_gpu_processes") is None for p in r.get("pairs") or ()):
            rep.append(f"{meth}: other GPU processes not counted (child pid namespace: KFD lists host pids)")
    if not res.get("methods"):
        return Verdict(INFRA_ERROR, reason="no PC-sampling method ran", evidence=ev)
    if bad:
        v = Verdict.from_findings(bad, evidence=ev, metrics=metrics, reported=rep)
        return v.mark_checked(KNOWN) if judged else v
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
