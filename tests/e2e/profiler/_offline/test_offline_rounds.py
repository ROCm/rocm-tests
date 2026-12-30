# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline tests of the area's rounds and confidence-interval verdict (``_rounds.py``). No GPU required."""

from __future__ import annotations

import math
import random
import statistics

import pytest

from tests.common.profiler.verdict import FAIL, INCONCLUSIVE, PASS, Finding, Verdict
from tests.e2e.profiler import _rounds as rd

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]


def _jobs(base: float, prof: float, rounds: int = 3, sd: float = 0.0, steps: int = 0, seed: int = 1) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for r in range(1, rounds + 1):
        for m, v in (("none", base), ("kernel", prof)):
            if steps:
                out.append({"mode": m, "round": r, "steps": ",".join(f"{rng.gauss(v, sd):.4f}" for _ in range(steps))})
            else:
                out.append({"mode": m, "round": r, "v": rng.gauss(v, sd) if sd else v})
    return out


def test_interval_verdicts_and_formulas():
    c = rd.evaluate(_jobs(10.0, 10.3, sd=0.01), "none", "kernel", "v", 5.0)
    assert c["state"] == "ok"
    assert c["point"] == pytest.approx(3.0, abs=0.3)
    assert c["lo"] <= c["point"] <= c["hi"]
    assert rd.evaluate(_jobs(10.0, 11.0, sd=0.01), "none", "kernel", "v", 5.0)["state"] == "over"
    assert rd.evaluate(_jobs(10.0, 10.5, sd=0.3), "none", "kernel", "v", 5.0)["state"] == "band"
    # rate metric: unprofiled / profiled - 1 (a 5% loss is a 5.26% cost)
    assert rd.evaluate(_jobs(100.0, 95.0), "none", "kernel", "v", 10.0, kind="rate")["point"] == pytest.approx(5.263)
    # fewer than 3 paired rounds cannot pass or fail; no limit is report-only
    assert rd.evaluate(_jobs(10.0, 10.1, rounds=2), "none", "kernel", "v", 5.0)["state"] == "invalid"
    assert rd.evaluate(_jobs(10.0, 10.1), "none", "kernel", "v", None)["state"] == "report"
    # a job that failed (rc != 0) or has no value drops out of its round; a round needs both sides
    jobs = _jobs(10.0, 10.1)
    jobs[1]["rc"] = 1
    assert rd.evaluate(jobs, "none", "kernel", "v", 5.0)["rounds"] == 2


def test_per_step_jobs_use_their_median_and_the_t_interval():
    """A job with per-step times counts with its median; the interval is Student-t on the per-round log ratios."""
    one = rd.evaluate(_jobs(10.0, 10.2, sd=0.0, steps=40), "none", "kernel", "", 5.0, steps_key="steps")
    two = rd.evaluate(_jobs(10.0, 10.2, sd=0.5, steps=40), "none", "kernel", "", 5.0, steps_key="steps")
    assert one["lo"] == one["hi"] == one["point"] == pytest.approx(2.0, abs=1e-3)
    assert (two["hi"] - two["lo"]) > (one["hi"] - one["lo"])
    assert rd.job_value({"steps": "1,2,3,100"}, "", "steps", slice(0, 3)) == 2.0
    jobs = [{"mode": "none", "round": r, "v": b} for r, b in ((1, 10.0), (2, 10.0), (3, 10.0))]
    jobs += [{"mode": "k", "round": r, "v": p} for r, p in ((1, 10.1), (2, 10.3), (3, 10.2))]
    c = rd.interval(jobs, "none", "k", "v")
    d = [math.log(x / 10.0) for x in (10.1, 10.3, 10.2)]
    h = 4.302653 * statistics.stdev(d) / math.sqrt(3)
    assert c["point"] == pytest.approx(100 * (math.exp(statistics.fmean(d)) - 1), abs=1e-3)
    assert c["lo"] == pytest.approx(100 * (math.exp(statistics.fmean(d) - h) - 1), abs=1e-3)
    assert c["hi"] == pytest.approx(100 * (math.exp(statistics.fmean(d) + h) - 1), abs=1e-3)
    assert c["level"] == 95.0
    # judged after each of three possible rounds (run_rounds' jobs carry _looks): Bonferroni level 1 - 0.05 / 3
    wide = rd.interval([dict(j, _looks=3) for j in jobs], "none", "k", "v")
    assert wide["level"] == pytest.approx(98.33, abs=0.01)
    assert wide["hi"] - wide["lo"] > c["hi"] - c["lo"]
    assert "98.33% CI" in rd.describe(wide, 5.0)
    assert rd.t_quantile(0.975, 2) == pytest.approx(4.302653, abs=1e-5)
    assert rd.t_quantile(0.975, 9) == pytest.approx(2.262157, abs=1e-5)
    # a single paired round has a point but no interval (not judged)
    assert rd.interval(jobs[:1] + jobs[3:4], "none", "k", "v")["lo"] is None


def test_added_cost_against_twice_the_reference():
    jobs = _jobs(10.0, 10.5)
    assert rd.added_cost(jobs, "none", "kernel", "v", 0.6)["state"] == "ok"
    assert rd.added_cost(jobs, "none", "kernel", "v", 0.4)["state"] == "over"
    assert rd.added_cost(jobs, "none", "kernel", "v", 0.4)["kind"] == "diff"


def test_recovery_and_stall_rules():
    ref = [10.0] * 30
    fast = [10.0] * 10 + [15.0] * 5 + [12.0, 10.05] + [10.0] * 13
    slow = [10.0] * 10 + [15.0] * 5 + [11.0] * 15
    assert rd.recovery_steps(fast, ref, 15) == 0
    assert rd.recovery_steps(slow, ref, 15) is None
    assert rd.recovery([fast, fast], [ref, ref, ref], 15)["state"] == "ok"
    assert rd.recovery([slow, slow], [ref, ref, ref], 15)["state"] == "over"
    noisy = [[10.0] * 15 + [10.5] * 15, [10.0] * 30]
    # the rule fails on the unprofiled runs against each other: the noise is too high to judge recovery, also when the
    # profiled jobs seem to recover
    assert rd.recovery([slow], noisy, 15)["state"] == "band"
    assert rd.recovery([fast], noisy, 15)["state"] == "band"
    # fewer than 5 steps after the window in every job: not judged (no extra rounds can change that)
    short = rd.recovery([fast[:18]] * 3, [ref[:18]] * 3, 15)
    assert short["state"] == "invalid"
    assert "fewer than 5 steps" in short["why"]
    assert rd.stall([fast], [ref, ref], 10, 14)["state"] == "ok"
    assert rd.stall([[10.0] * 10 + [25.0] + [10.0] * 19], [ref, ref], 10, 14)["state"] == "over"
    w = rd.window_rules(
        [{"mode": "none", "round": r, "steps": ",".join(map(str, ref))} for r in (1, 2, 3)]
        + [{"mode": "tprof", "round": r, "steps": ",".join(map(str, fast))} for r in (1, 2, 3)],
        "tprof",
        rd.TPROF_WINDOW_LIMIT,
        (10, 15),
    )
    assert set(w) == {"tprof", "tprof_before", "tprof_after", "tprof_recovery", "tprof_stall"}
    assert w["tprof"]["state"] == "over"  # +50% inside the window
    # a driver that stops the window at the start of the next step passes that step as the stop step
    late = [10.0] * 15 + [40.0] + [10.0] * 14
    jobs = [{"mode": "none", "round": r, "steps": ",".join(map(str, ref))} for r in (1, 2, 3)]
    jobs += [{"mode": "w", "round": r, "steps": ",".join(map(str, late))} for r in (1, 2, 3)]
    assert rd.window_rules(jobs, "w", 15.0, (10, 15))["w_stall"]["state"] == "ok"
    assert rd.window_rules(jobs, "w", 15.0, (10, 15), stop=15)["w_stall"]["state"] == "over"


def test_conclude_and_more_rounds():
    ok = {"state": "ok", "point": 1.0, "lo": 0.5, "hi": 1.5, "rounds": 3, "text": "t"}
    band = dict(ok, state="band")
    assert rd.conclude([], {"a": ok}).status == PASS
    v = rd.conclude([], {"a": ok, "b": band})
    assert v.status == INCONCLUSIVE
    assert rd.more_rounds(v)
    assert v.evidence["b_ci_lo"] == 0.5
    v = rd.conclude([], {"a": dict(ok, state="over")})
    assert v.status == FAIL
    assert v.findings[0].where == "a"
    assert not rd.more_rounds(rd.conclude([], {"a": dict(ok, state="invalid")}))
    # every finding known: the open comparison is still reported and still asks for more rounds
    known = Finding("x", "forkserver", "d", "forkserver_workers_crash")
    v = rd.conclude([known], {"a": band})
    assert v.status == FAIL
    assert rd.more_rounds(v)
    assert any(x.startswith("not decided: a") for x in v.reported)
    assert not rd.more_rounds(rd.conclude([Finding("x", "new", "d")], {"a": band}))


def test_run_rounds_warm_up_order_and_extra_rounds(monkeypatch):
    monkeypatch.setenv("ROCM_TEST_PROFILER_SEED", "7")
    monkeypatch.setenv("ROCM_TEST_PROFILER_MAX_ROUNDS", "5")
    calls, logs = [], []
    verdicts = iter(
        [
            Verdict(INCONCLUSIVE, evidence={"ci_straddles": True}),
            Verdict(INCONCLUSIVE, evidence={"ci_straddles": True}),
            Verdict(PASS),
        ]
    )

    def job(m, r):
        calls.append((m, r))
        return {"mode": m, "round": r}

    jobs, v = rd.run_rounds(logs.append, ("none", "kernel"), job, lambda js: next(verdicts), warmup=("none",), tag="x")
    assert calls[0] == ("none", 0)
    assert len(jobs) == 10  # 3 rounds, then 2 more while the interval straddled the limit
    assert v.status == PASS
    assert "seed=7" in logs[0]
    assert all(j["_looks"] == 3 for j in jobs)  # rounds 3..5: judged up to three times
    assert "3 looks" in logs[0]
    assert rd.order(["a", "b", "c", "d"], "x:1") == rd.order(["a", "b", "c", "d"], "x:1")
    assert rd.order(list(range(8)), "x:1") != rd.order(list(range(8)), "x:2")


def test_seed_that_is_not_an_integer_falls_back(monkeypatch, capsys):
    monkeypatch.setenv("ROCM_TEST_PROFILER_SEED", "abc")
    assert isinstance(rd.seed(), int)
    assert "not an integer" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------- calibration
def _session(rng: random.Random, true_pct: float, cv: float, limit: float, min_r: int, cap: int) -> tuple[str, list]:
    """One simulated session through run_rounds: job values lognormal with CV *cv*, the profiled mode *true_pct*
    slower."""

    def job(m, r):
        v = 100.0 * math.exp(rng.gauss(0.0, cv))
        return {"mode": m, "round": r, "t": v * (1 + true_pct / 100.0) if m == "k" else v}

    def judge(js):
        return rd.conclude([], {"k": rd.evaluate(js, "none", "k", "t", limit, min_rounds=min_r)})

    jobs, v = rd.run_rounds(lambda _m: None, ("none", "k"), job, judge, tag="cal", min_rounds=min_r, rounds_cap=cap)
    return v.status, jobs


def test_calibration_coverage_and_false_decisions(monkeypatch):
    """Seeded simulation of the round loop (job noise lognormal, paired rounds): the interval covers the true overhead
    about 95% of the time at a fixed 3, 4 and 5 rounds, and over the sequential loop (rounds 3..5, judged after each)
    a true overhead exactly at the limit gives a wrong PASS and a wrong FAIL at most 2.5% each (tolerance 0.5 point for
    the simulation's own noise); well under the limit hardly ever FAILs."""
    monkeypatch.setenv("ROCM_TEST_PROFILER_SEED", "11")
    rng = random.Random(20261212)
    n = 2000
    for rounds in (3, 4, 5):
        for cv in (0.01, 0.03):
            hit = 0
            for _ in range(n):
                _st, jobs = _session(rng, 2.0, cv, 5.0, rounds, rounds)  # fixed rounds: one look
                c = rd.interval(jobs, "none", "k", "t")
                assert c["level"] == 95.0
                hit += c["lo"] <= 2.0 <= c["hi"]
            assert 0.93 <= hit / n <= 0.97, (rounds, cv, hit / n)
    for cv in (0.01, 0.03):
        res = [_session(rng, 5.0, cv, 5.0, 3, 5)[0] for _ in range(n)]
        assert res.count(PASS) / n <= 0.03, (cv, res.count(PASS) / n)
        assert res.count(FAIL) / n <= 0.03, (cv, res.count(FAIL) / n)
        under = [_session(rng, 4.0, cv, 5.0, 3, 5)[0] for _ in range(n)]
        assert under.count(FAIL) / n <= 0.025, (cv, under.count(FAIL) / n)


def test_window_outside_gates_are_judged_within_each_job():
    """Job-to-job noise of several percent (each job's steps scaled by its own factor) cancels in the before/after
    gates: equal shapes pass at the 1% limit, a profiled job 3% slower after its window fails; the cross-process
    comparison of the pre-window steps is only reported."""
    factors = {("none", 1): 1.00, ("none", 2): 1.06, ("none", 3): 0.97, ("w", 1): 1.04, ("w", 2): 0.95, ("w", 3): 1.02}

    def jobs(after: float = 10.0):
        out = []
        for (mode, r), k in factors.items():
            s = [10.0] * 10 + [13.0] * 5 + ([after if mode == "w" else 10.0] * 15)
            out.append({"mode": mode, "round": r, "steps": ",".join(f"{x * k:.4f}" for x in s)})
        return out

    w = rd.window_rules(jobs(), "w", rd.TPROF_WINDOW_LIMIT, (10, 15))
    assert set(w) == {"w", "w_before", "w_after", "w_recovery", "w_stall"}
    assert w["w_before"]["state"] == "ok", w["w_before"]["text"]
    assert w["w_after"]["state"] == "ok", w["w_after"]["text"]
    assert "across processes (reported, not judged)" in w["w_before"]["text"]
    assert w["w_before"]["vs_unprofiled"]["rounds"] == 3
    # the old cross-process comparison straddles 1% at this noise
    cross = rd.evaluate(jobs(), "none", "w", "", rd.OUTSIDE_LIMIT, steps_key="steps", part=slice(0, 10))
    assert cross["state"] != "ok"
    slow = rd.window_rules(jobs(after=10.3), "w", rd.TPROF_WINDOW_LIMIT, (10, 15))
    assert slow["w_after"]["state"] == "over", slow["w_after"]["text"]
    # one step before the window: the before gate cannot split the pre-window steps
    short = rd.window_rules(jobs(), "w", rd.TPROF_WINDOW_LIMIT, (1, 15))
    assert short["w_before"]["state"] == "invalid"
