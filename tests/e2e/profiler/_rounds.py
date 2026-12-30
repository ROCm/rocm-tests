# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Rounds of baseline and profiled jobs and the confidence-interval verdict every timing case of the area uses.

Method (the same in every case, so numbers from different cases compare):

- **Order.** One discarded warm-up job (unprofiled) first, then rounds; each round runs every mode once (the unprofiled
  baseline included) in a seeded random order (``order``). The seed is ``ROCM_TEST_PROFILER_SEED`` when set, else one
  value per test session, printed with the order so a run can be repeated.
- **Rounds.** At least MIN_ROUNDS (3) per mode. When a gated comparison's interval straddles its limit after a round,
  another round runs, up to max_rounds() (5, ``ROCM_TEST_PROFILER_MAX_ROUNDS``); still straddling then is INCONCLUSIVE.
- **Unit.** The process run (job) is the unit of replication. A job's value is the median of its timed steps (or the one
  value it prints); a mode's value is the median of its jobs (the mean of the two middle ones for an even count).
- **Interval.** Student-t interval on the paired per-round log ratios: per round the baseline and profiled values (the
  median of that round's jobs on each side), d_r = log(profiled_r / baseline_r) (time metric), log(baseline_r /
  profiled_r) (rate metric) or profiled_r - baseline_r (diff metric); interval mean(d) +- t * sd(d) / sqrt(n) with n - 1
  degrees of freedom, back-transformed to percent (100 * (exp(.) - 1)). The point estimate is the same mean (the
  geometric mean ratio), so it always lies inside the interval. Step-to-step noise is in each job's median and so in
  d_r; job-to-job noise is in sd(d). The confidence level is 95% for a comparison judged once (fixed rounds); a
  comparison judged after every round of ``run_rounds`` (K possible looks: rounds min..cap) uses 1 - 0.05 / K per look
  (Bonferroni), so over all looks of a session a wrong PASS (true overhead at the limit) or a wrong FAIL stays at most
  2.5% each. The offline calibration test simulates the round loop and checks both (``test_offline_rounds.py``).
- **Verdict** (``state``): ok (PASS) when the upper end is within the limit, over (FAIL) when the lower end is above it,
  band (INCONCLUSIVE, more rounds) when the interval straddles it; invalid when fewer than MIN_ROUNDS rounds have both
  values. Time metric: 100 * (profiled / baseline - 1); rate metric (throughput): 100 * (baseline / profiled - 1).

Windows (profiling for some steps of a job; torch.profiler, ROCTx ``--selected-regions``, attach):

- inside the window: the window steps against the same step numbers of the unprofiled jobs, limit TPROF_WINDOW_LIMIT
  (15%) for torch.profiler (CPU and GPU activity) and for a system-trace window, KERNEL_WINDOW_LIMIT (5%) for a kernel
  trace window (the scenarios' T2 tier);
- before the window and after recovery: OUTSIDE_LIMIT (1%), judged within each job so that job-to-job noise cancels:
  per job the after-window steps (from 3 steps after the window) relative to the same job's pre-window steps, and the
  steps just before the window (the second half of the pre-window steps) relative to the job's first pre-window steps;
  then the profiled jobs' ratios against the unprofiled jobs' (the paired Student-t interval above, on those ratios).
  A loaded but idle profiler that slows every step of a job by the same amount does not show in a within-job ratio:
  the plain cross-process comparison of the pre-window steps is reported with the before gate (``vs_unprofiled``),
  not judged (job-to-job noise of real workloads is larger than 1%);
- ``recovery``: the steps after the window until the rolling median of RECOVERY_WINDOW (5) steps is within 1% of the
  same steps of the unprofiled jobs (their per-step median); at most RECOVERY_STEPS (3). The rule is first applied to
  each unprofiled job against the others: when that already fails, the noise is too high to judge recovery
  (INCONCLUSIVE, whatever the profiled jobs show); fewer than RECOVERY_WINDOW steps after the window in every job is not
  judged (invalid);
- ``stall``: the step at window start or stop (the slower of the two, median over the profiled jobs) minus the
  unprofiled median step; at most one unprofiled median step.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import functools
import math
import os
import random
import statistics
import sys
import time

MIN_ROUNDS = 3
DEFAULT_MAX_ROUNDS = 5
ALPHA = 0.05

KERNEL_WINDOW_LIMIT = 5.0
TPROF_WINDOW_LIMIT = 15.0
OUTSIDE_LIMIT = 1.0
RECOVERY_TOL = 1.0
RECOVERY_WINDOW = 5
RECOVERY_STEPS = 3

_SESSION_SEED: list[int] = []


def seed() -> int:
    """ROCM_TEST_PROFILER_SEED when set (an integer), else one value per test session."""
    v = os.environ.get("ROCM_TEST_PROFILER_SEED", "").strip()
    if v:
        try:
            return int(v)
        except ValueError:
            print(f"ROCM_TEST_PROFILER_SEED={v!r} is not an integer: using the session seed", file=sys.stderr)
    if not _SESSION_SEED:
        _SESSION_SEED.append(time.time_ns() % 1_000_000)
    return _SESSION_SEED[0]


def max_rounds() -> int:
    v = os.environ.get("ROCM_TEST_PROFILER_MAX_ROUNDS", "").strip()
    return max(MIN_ROUNDS, int(v)) if v.isdigit() else DEFAULT_MAX_ROUNDS


def order(items: Sequence, tag: str) -> list:
    """*items* (the jobs of one round, unprofiled ones included) in a seeded random order that differs per *tag*."""
    rng = random.Random(f"{seed()}:{tag}")  # nosec B311 - a run order, not a secret
    out = list(items)
    rng.shuffle(out)
    return out


def _num(v) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x and x not in (float("inf"), float("-inf")) else None


def steps_of(text) -> list[float]:
    """Per-step values from a result field ('1.2,1.3,...'), [] when absent."""
    if isinstance(text, (list, tuple)):
        return [x for x in (_num(v) for v in text) if x is not None]
    return [x for x in (_num(v) for v in str(text or "").split(",")) if x is not None]


def _median(v: Sequence[float]) -> float:
    return statistics.median(v)


def _part(s: list[float], part) -> list[float]:
    """The steps a comparison uses: all, a slice, or a sequence of step indices."""
    if part is None:
        return s
    if isinstance(part, slice):
        return s[part]
    return [s[i] for i in part if 0 <= i < len(s)]


def job_value(job: Mapping, key: str, steps_key: str | None = None, part=None) -> float | None:
    """A job's value: the median of its per-step times (``steps_key``, sliced by *part*) when it has them, else the
    number in ``key``; None when neither is there."""
    if steps_key:
        s = _part(steps_of(job.get(steps_key)), part)
        if s:
            return _median(s)
    return _num(job.get(key)) if key else None


def _paired(
    jobs: Iterable[Mapping], base: str, mode: str, key: str, steps_key: str | None, part
) -> dict[int, tuple[list, list]]:
    """{round: (baseline samples, profiled samples)}; a sample is a list of steps or [value]; rounds with both only."""
    out: dict[int, tuple[list, list]] = {}
    for j in jobs:
        if j.get("rc", 0) != 0:
            continue
        m = j.get("mode")
        if m != mode and not (m == base or (isinstance(base, tuple) and m in base)):
            continue
        s = _part(steps_of(j.get(steps_key)), part) if steps_key else []
        if not s:
            v = _num(j.get(key)) if key else None
            if v is None:
                continue
            s = [v]
        b, p = out.setdefault(int(j.get("round", 0)), ([], []))
        (p if m == mode else b).append(s)
    return {r: bp for r, bp in out.items() if bp[0] and bp[1]}


def _t_two_sided(t: float, df: int) -> float:
    """P(|T| < t) for Student's t with an integer number of degrees of freedom (exact finite series)."""
    th = math.atan(t / math.sqrt(df))
    c2, sn = math.cos(th) ** 2, math.sin(th)
    if df % 2:
        term, acc = math.cos(th), 0.0
        for k in range(1, (df - 1) // 2 + 1):
            acc += term
            term *= c2 * (2 * k) / (2 * k + 1)
        return 2.0 / math.pi * (th + sn * acc) if df > 1 else 2.0 / math.pi * th
    term, acc = 1.0, 0.0
    for k in range(1, df // 2 + 1):
        acc += term
        term *= c2 * (2 * k - 1) / (2 * k)
    return sn * acc


@functools.cache
def t_quantile(p: float, df: int) -> float:
    """The *p* quantile (p > 0.5) of Student's t with *df* degrees of freedom."""
    lo, hi = 0.0, 1.0
    while _t_two_sided(hi, df) < 2 * p - 1:
        hi *= 2
    for _ in range(100):
        mid = (lo + hi) / 2
        if _t_two_sided(mid, df) < 2 * p - 1:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def confidence(looks: int = 1) -> float:
    """The per-look confidence level for a comparison judged *looks* times in one session (Bonferroni)."""
    return 1.0 - ALPHA / max(1, looks)


def _looks(jobs: Iterable[Mapping]) -> int:
    return max((int(j.get("_looks", 1) or 1) for j in jobs), default=1)


def _d(kind: str, b: float, p: float) -> float | None:
    if kind == "diff":
        return p - b
    if b <= 0 or p <= 0:
        return None
    return math.log(b / p) if kind == "rate" else math.log(p / b)


def _back(kind: str, x: float) -> float:
    return x if kind == "diff" else 100.0 * (math.exp(x) - 1.0)


def interval(
    jobs: Iterable[Mapping],
    base: str | tuple[str, ...],
    mode: str,
    key: str = "",
    *,
    kind: str = "time",
    steps_key: str | None = None,
    part=None,
    looks: int | None = None,
) -> dict:
    """{point, lo, hi, rounds, base, prof, level}: the overhead of *mode* against *base* (time %, rate % or diff in
    the unit of the values) with its Student-t interval on the paired per-round log ratios (differences for the diff
    metric). *looks*: how often the comparison is judged in its session (default: what ``run_rounds`` recorded in the
    jobs, else 1); the level is 1 - 0.05 / looks. point is None without a paired round, lo/hi with fewer than two."""
    jobs = list(jobs)
    k = looks or _looks(jobs)
    pr = _paired(jobs, base, mode, key, steps_key, part)
    res: dict = {"point": None, "lo": None, "hi": None, "rounds": 0, "base": None, "prof": None}
    res.update(kind=kind, level=round(100 * confidence(k), 2), looks=k)
    per = []
    for r in sorted(pr):
        b = _median([_median(x) for x in pr[r][0]])
        p = _median([_median(x) for x in pr[r][1]])
        d = _d(kind, b, p)
        if d is not None:
            per.append((b, p, d))
    res["rounds"] = len(per)
    if not per:
        return res
    ds = [x[2] for x in per]
    m = statistics.fmean(ds)
    res.update(
        base=round(_median([x[0] for x in per]), 6),
        prof=round(_median([x[1] for x in per]), 6),
        point=round(_back(kind, m), 3),
    )
    if len(ds) < 2:
        return res
    h = t_quantile(1 - (1 - confidence(k)) / 2, len(ds) - 1) * statistics.stdev(ds) / math.sqrt(len(ds))
    res.update(lo=round(_back(kind, m - h), 3), hi=round(_back(kind, m + h), 3))
    return res


def state(ci: Mapping, limit: float | None, min_rounds: int = MIN_ROUNDS) -> str:
    """ok / over / band / invalid / report (no limit) for an interval against its limit."""
    if ci.get("point") is None or ci.get("lo") is None:
        return "invalid"
    if limit is None:
        return "report"
    if ci.get("rounds", 0) < min_rounds:
        return "invalid"
    if ci["hi"] <= limit:
        return "ok"
    if ci["lo"] > limit:
        return "over"
    return "band"


def evaluate(
    jobs: Iterable[Mapping],
    base: str | tuple[str, ...],
    mode: str,
    key: str,
    limit: float | None,
    *,
    kind: str = "time",
    steps_key: str | None = None,
    part=None,
    min_rounds: int = MIN_ROUNDS,
) -> dict:
    """``interval`` plus {state, limit, text}: the verdict of one gated comparison."""
    ci = interval(list(jobs), base, mode, key, kind=kind, steps_key=steps_key, part=part)
    st = state(ci, limit, min_rounds)
    ci.update(state=st, limit=limit, text=describe(ci, limit))
    return ci


def _level(ci: Mapping) -> str:
    lv = ci.get("level", 95.0)
    return f"{lv:g}% CI"


def describe(ci: Mapping, limit: float | None) -> str:
    if ci.get("point") is None:
        return "no paired rounds"
    lim = "" if limit is None else f" (limit {limit}%)"
    return f"{ci['point']}% [{_level(ci)} {ci['lo']}..{ci['hi']}, {ci['rounds']} rounds]{lim}"


def evidence(name: str, ci: Mapping) -> dict:
    """Evidence fields of one comparison: <name>_pct, <name>_ci_lo, <name>_ci_hi, <name>_rounds."""
    pct = "" if ci.get("kind") == "diff" else "_pct"
    return {
        f"{name}{pct}": ci.get("point"),
        f"{name}_ci_lo": ci.get("lo"),
        f"{name}_ci_hi": ci.get("hi"),
        f"{name}_rounds": ci.get("rounds"),
    }


def added_cost(
    jobs: Iterable[Mapping],
    base: str,
    mode: str,
    key: str,
    allowed: float | None,
    *,
    steps_key: str | None = None,
    part=None,
) -> dict:
    """The added time per step (profiled - unprofiled, in the values' unit) with its interval against *allowed* (twice
    the measured per-event reference of the step, ``_reference_cost``): ok / over / band / invalid as ``state``."""
    ci = interval(list(jobs), base, mode, key, kind="diff", steps_key=steps_key, part=part)
    st = state(ci, allowed)
    ci.update(state=st, limit=allowed)
    ci["text"] = (
        "no paired rounds"
        if ci["point"] is None
        else f"added {ci['point']} [{_level(ci)} {ci['lo']}..{ci['hi']}, {ci['rounds']} rounds] per step against "
        f"{allowed} allowed (2x the measured reference)"
    )
    return ci


def recovery_steps(
    prof: Sequence[float], ref: Sequence[float], start: int, tol: float = RECOVERY_TOL, window: int = RECOVERY_WINDOW
) -> int | None:
    """Steps after the window (first step after it = *start*) until the rolling median of *window* steps is within
    *tol* percent of the same steps of *ref*; None when that never happens in the data."""
    for k in range(start, len(prof) - window + 1):
        if k + window > len(ref):
            break
        mp, mr = _median(prof[k : k + window]), _median(ref[k : k + window])
        if mr > 0 and mp <= mr * (1 + tol / 100.0):
            return k - start
    return None


def _per_step_median(runs: Sequence[Sequence[float]]) -> list[float]:
    n = min((len(r) for r in runs), default=0)
    return [_median([r[i] for r in runs]) for i in range(n)]


def recovery(
    prof_runs: Sequence[Sequence[float]],
    base_runs: Sequence[Sequence[float]],
    start: int,
    limit_steps: int = RECOVERY_STEPS,
) -> dict:
    """{steps (per profiled job), self_steps (each unprofiled job against the others), state, why}: band when the rule
    already fails on the unprofiled jobs against each other (noise too high to judge, whatever the profiled jobs show),
    else ok when the median profiled job recovers within *limit_steps* and over when it does not (or never); invalid
    without data or with fewer than RECOVERY_WINDOW steps after the window in every job."""
    base_runs = [list(r) for r in base_runs if r]
    prof_runs = [list(r) for r in prof_runs if r]
    if len(base_runs) < 2 or not prof_runs:
        return {"steps": [], "self_steps": [], "state": "invalid", "why": "no jobs with steps"}
    need = start + RECOVERY_WINDOW
    if all(len(r) < need for r in prof_runs) or sum(len(r) >= need for r in base_runs) < 2:
        return {
            "steps": [],
            "self_steps": [],
            "state": "invalid",
            "why": f"fewer than {RECOVERY_WINDOW} steps after the window (step {start} on)",
        }
    ref = _per_step_median(base_runs)
    selfs = []
    for i, r in enumerate(base_runs):
        others = _per_step_median(base_runs[:i] + base_runs[i + 1 :])
        selfs.append(recovery_steps(r, others, start))
    steps = [recovery_steps(p, ref, start) for p in prof_runs]
    big = 10**6
    med_steps = _median([big if s is None else s for s in steps])
    self_med = _median([big if s is None else s for s in selfs])
    if self_med > limit_steps:
        st = "band"
    elif med_steps <= limit_steps:
        st = "ok"
    else:
        st = "over"
    return {"steps": steps, "self_steps": selfs, "state": st, "why": ""}


def stall(prof_runs: Sequence[Sequence[float]], base_runs: Sequence[Sequence[float]], start: int, stop: int) -> dict:
    """{stall_ms, base_step_ms, state}: the slower of the steps at window start and stop (median over the profiled
    jobs) minus the unprofiled median step; over when that is more than one unprofiled median step."""
    allb = [x for r in base_runs for x in r]
    vals = [max(r[start], r[stop]) for r in prof_runs if len(r) > max(start, stop)]
    if not allb or not vals:
        return {"stall_ms": None, "base_step_ms": None, "state": "invalid"}
    bm = _median(allb)
    s = _median(vals) - bm
    return {"stall_ms": round(s, 3), "base_step_ms": round(bm, 3), "state": "ok" if s <= bm else "over"}


def _relative_jobs(jobs: Sequence[Mapping], steps_key: str, num, den) -> list[dict]:
    """One job per input job whose value ``rel`` is the median of its *num* steps over the median of its *den* steps
    (both slices of its own steps); jobs without both parts carry no value."""
    out = []
    for j in jobs:
        s = steps_of(j.get(steps_key))
        n, d = _part(s, num), _part(s, den)
        rel = _median(n) / _median(d) if n and d and _median(d) > 0 else None
        out.append(
            {"mode": j.get("mode"), "round": j.get("round", 0), "rc": j.get("rc", 0), "_looks": j.get("_looks", 1)}
            | ({"rel": rel} if rel is not None else {})
        )
    return out


def window_rules(
    jobs: Sequence[Mapping],
    mode: str,
    limit: float,
    win: tuple[int, int],
    *,
    base: str = "none",
    name: str | None = None,
    steps_key: str = "steps",
    stop: int | None = None,
) -> dict[str, dict]:
    """The window rules for one window mode whose window covers the timed-step indices win[0] .. win[1] - 1: {name:
    inside the window (*limit*), name_before (OUTSIDE_LIMIT), name_after (OUTSIDE_LIMIT, from 3 steps after the window),
    name_recovery, name_stall} as comparisons for ``conclude``. *stop*: the index of the step whose time holds the
    window's stop (default the window's last step; a driver that stops before the next step passes win[1]).

    name_before and name_after are judged within each job (see the module docstring): name_after compares each job's
    after-window steps with its own pre-window steps, name_before the second half of its pre-window steps with the
    first half, then profiled against unprofiled on those ratios. name_before also carries ``vs_unprofiled``: the
    cross-process comparison of the pre-window steps (reported in its text, not judged)."""
    nm = name or mode
    a, b = win
    h = a // 2
    after = evaluate(_relative_jobs(jobs, steps_key, slice(b + 3, None), slice(0, a)), base, mode, "rel", OUTSIDE_LIMIT)
    after["text"] = "after-window steps relative to each job's pre-window steps: " + after["text"]
    if h >= 1:
        before = evaluate(_relative_jobs(jobs, steps_key, slice(h, a), slice(0, h)), base, mode, "rel", OUTSIDE_LIMIT)
        before["text"] = "steps just before the window relative to each job's first steps: " + before["text"]
    else:
        before = {
            "state": "invalid",
            "text": f"fewer than 2 steps before the window (step {a})",
            "limit": OUTSIDE_LIMIT,
        }
    cross = evaluate(jobs, base, mode, "", None, steps_key=steps_key, part=slice(0, a))
    before["vs_unprofiled"] = {k: cross.get(k) for k in ("point", "lo", "hi", "rounds", "level")}
    before["text"] += f"; across processes (reported, not judged): {cross['text']}"
    out = {nm: evaluate(jobs, base, mode, "", limit, steps_key=steps_key, part=slice(a, b)), f"{nm}_before": before}
    out[f"{nm}_after"] = after
    ps = [steps_of(j.get(steps_key)) for j in jobs if j.get("mode") == mode and j.get("rc", 0) == 0]
    bs = [steps_of(j.get(steps_key)) for j in jobs if j.get("mode") == base and j.get("rc", 0) == 0]
    rec, st = recovery(ps, bs, b), stall(ps, bs, a, b - 1 if stop is None else stop)
    out[f"{nm}_recovery"] = {
        "state": rec["state"],
        "text": rec["why"]
        or (
            f"steps to recover {rec['steps']}, unprofiled against each other {rec['self_steps']} "
            f"(limit {RECOVERY_STEPS})"
        ),
        "steps": rec["steps"],
    }
    out[f"{nm}_stall"] = {
        "state": st["state"],
        "text": f"{st['stall_ms']} ms over the unprofiled median step {st['base_step_ms']} ms (limit one median step)",
        "stall_ms": st["stall_ms"],
    }
    return out


def run_rounds(
    log: Callable[[str], None],
    modes: Sequence,
    run_job: Callable[[object, int], Mapping | None],
    judge: Callable[[list], object],
    *,
    warmup: Sequence = (),
    tag: str = "",
    min_rounds: int = MIN_ROUNDS,
    rounds_cap: int | None = None,
) -> tuple[list, object]:
    """Run the warm-up jobs (round 0, discarded), then rounds of *modes* in a seeded random order, judging after every
    round from *min_rounds* on; another round runs while the verdict asks for one (``more_rounds``), up to the cap.
    ``run_job(mode, round)`` returns the job's dict (or None to skip it); each job dict gets ``_looks`` (the number of
    rounds the session may judge after), so ``interval`` uses the per-look level also when the case judges the jobs
    again after the loop. Returns (jobs, the last verdict)."""
    cap = max(min_rounds, rounds_cap or max_rounds())
    looks = cap - min_rounds + 1
    log(
        f"seed={seed()} (ROCM_TEST_PROFILER_SEED repeats this order); rounds {min_rounds}..{cap}, judged after each "
        f"({looks} looks: {100 * confidence(looks):g}% intervals)"
    )
    for w in warmup:
        log(f"warm-up job (discarded): {w}")
        run_job(w, 0)
    jobs: list = []
    verdict = None
    for r in range(1, cap + 1):
        plan = order(list(modes), f"{tag}:{r}")
        log(f"round {r} order: {plan}")
        for m in plan:
            j = run_job(m, r)
            if j is not None:
                if isinstance(j, dict):
                    j["_looks"] = looks
                jobs.append(j)
        if r < min_rounds:
            continue
        verdict = judge(jobs)
        if not more_rounds(verdict):
            break
        if r < cap:
            log(f"round {r}: an interval straddles its limit, one more round")
    return jobs, verdict


def conclude(
    findings: Sequence,
    comparisons: Mapping[str, Mapping],
    *,
    evidence_: Mapping | None = None,
    metrics: Mapping | None = None,
    reported: Sequence[str] = (),
    not_judged: Sequence[str] = (),
):
    """The case verdict from its failed checks (*findings*, ``Finding``) and gated comparisons ({name: evaluate()
    result, or any dict with state/text}): FAIL for a finding or a comparison over its limit; INCONCLUSIVE (with
    ``ci_straddles``, so ``run_rounds`` adds a round) when an interval straddles its limit; INCONCLUSIVE for
    comparisons without enough data or *not_judged* items; else PASS. A comparison dict with ``known`` tags its
    over-limit finding with that known-defect key. When every finding is a known defect, the
    comparisons that straddle or lack data are still listed in ``reported`` and a straddle still asks for more rounds.
    Every comparison's interval goes to the evidence and metrics."""
    from tests.common.profiler.verdict import FAIL, INCONCLUSIVE, PASS, Finding, Verdict

    ev = dict(evidence_ or {})
    mt = {k: float(v) for k, v in (metrics or {}).items() if isinstance(v, (int, float))}
    bad = list(findings)
    band: list[str] = []
    invalid = list(not_judged)
    for name, c in comparisons.items():
        if "point" in c:
            ev.update(evidence(name, c))
            if isinstance(c.get("point"), (int, float)):
                mt[f"{name}{'' if c.get('kind') == 'diff' else '_pct'}"] = float(c["point"])
        st = c.get("state")
        if st == "over":  # a comparison may name the known defect its excess is (``known``)
            bad.append(Finding(name, "over_limit", c.get("text", ""), c.get("known")))
        elif st == "band":
            band.append(f"{name} {c.get('text', '')}")
        elif st == "invalid":
            invalid.append(f"{name} ({c.get('text') or 'no value'})")
    if bad:
        rep = list(reported)
        if all(getattr(f, "known", None) for f in bad) and (band or invalid):
            # every failure is a known defect: the open comparisons still count (reported, and more rounds)
            rep += [f"not decided: {x}" for x in band + invalid]
            if band:
                ev["ci_straddles"] = True
        return Verdict(FAIL, findings=bad, evidence=ev, metrics=mt, reported=rep)
    if band:
        ev["ci_straddles"] = True
        return Verdict(
            INCONCLUSIVE,
            reason="interval straddles the limit: " + "; ".join(band),
            evidence=ev,
            metrics=mt,
            reported=list(reported),
        )
    if invalid:
        return Verdict(
            INCONCLUSIVE, reason="not judged: " + "; ".join(invalid), evidence=ev, metrics=mt, reported=list(reported)
        )
    return Verdict(PASS, evidence=ev, metrics=mt, reported=list(reported))


def more_rounds(verdict) -> bool:
    """True when the verdict's evidence says an interval straddles a limit (``ci_straddles``): an INCONCLUSIVE verdict,
    or a FAIL whose findings are all known defects (``conclude`` sets it only then)."""
    if verdict is None or not (getattr(verdict, "evidence", {}) or {}).get("ci_straddles"):
        return False
    st = getattr(verdict, "status", "")
    return st == "INCONCLUSIVE" or (
        st == "FAIL" and all(getattr(f, "known", None) for f in getattr(verdict, "findings", []) or [])
    )
