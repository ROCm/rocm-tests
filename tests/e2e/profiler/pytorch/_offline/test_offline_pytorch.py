# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the PyTorch profiler sub-area: case table, known-defect keys, lab oracles and verdict mapping.

No GPU, no node: the oracles are pure functions of a driver's output, fed with output in the drivers' formats.
"""

from __future__ import annotations

import inspect
import json
import os
import pathlib
import re
import sys

import pytest

from tests.common.profiler.verdict import FAIL, INFRA_ERROR, PASS, UNSUPPORTED
from tests.e2e.profiler._constants import KNOWN_DEFECTS as AREA_KNOWN
from tests.e2e.profiler._runner import expected_known, known_key_problems
from tests.e2e.profiler._subarea import SubArea, case_module, shared_programs
from tests.e2e.profiler.pytorch import _driver, _lab, _lab_oracles as o
from tests.e2e.profiler.pytorch._cases import CASES, CONDITIONAL_KNOWN, KNOWN_DEFECTS, LAB, LAB_KNOWN

ALL_KNOWN = {**AREA_KNOWN, **KNOWN_DEFECTS}
pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

SUB = pathlib.Path(__file__).resolve().parents[1]


def _summary(rows: dict, failed: str = "", spread: float = 0.5) -> str:
    """A tprof summary in the driver's format; rows: {(config, workload): (median_ms, pct, events)}; every row gets
    the run-to-run spread *spread*."""
    out = []
    for wl in ("train", "tiny"):
        out.append(f"== workload {wl}: baseline (plain PyTorch) median 1.650 ms; no-SDK baseline 1.64")
        for (cfg, w), (ms, pct, ev) in rows.items():
            if w == wl:
                out.append(
                    f"{cfg:12s} runs=3 median_ms={ms:.3f} vs_plain={pct:+.2f}% gpu_events={ev} spread_pct={spread:.2f}"
                )
    return "\n".join(out) + ("\n" + failed if failed else "") + "\n"


BASE = {("none", "train"): (1.65, 0.0, []), ("none", "tiny"): (1.9, 0.0, [])}


def test_case_ids_unique_public_and_programs_exist() -> None:
    ids = [c.id for c in CASES]
    assert len(ids) == len(set(ids))
    for c in CASES:
        assert re.fullmatch(r"rpo_\d{3}_[a-z0-9_]+", c.id), c.id
        assert not re.search(r"[A-Z]{2,}-[0-9]+", c.id + c.description), c.id
        assert set(c.binaries) | set(c.optional) <= shared_programs(), c.id
        if c.module == LAB:
            assert c.oracle in o.ORACLES, c.id
            assert c.lab, c.id
            assert c.lab[0] in ("tprof", "pt", "batch", "c1b", "vllm", "vllm_compiler_trace", "feat"), c.id


def test_known_keys_do_not_clash_with_the_area() -> None:
    for k, v in KNOWN_DEFECTS.items():
        assert k not in AREA_KNOWN or AREA_KNOWN[k] == v, k
        assert not re.search(r"[A-Z]{2,}-[0-9]+|\bF\d{1,3}\b", v), k


def test_expected_known_keys_of_the_cases() -> None:
    sub = SubArea.here(
        str(SUB / "conftest.py"), known_defects=KNOWN_DEFECTS, conditional_known=CONDITIONAL_KNOWN, stage=("drivers",)
    )

    def module_of(c):
        return case_module(c, sub)

    table, cond = sub.known(), sub.conditional()
    assert known_key_problems(CASES, module_of, table, cond) == []
    lab = {c.scenario: c for c in CASES if c.module == LAB}
    assert set(LAB_KNOWN) <= set(lab)
    for sid, rule in _lab.UNTAGGED.items():  # each untagged-FAIL rule's key is its case's
        named = {s for s in re.findall(r'"([a-z0-9_]+)"', inspect.getsource(rule)) if s in table}
        assert named <= set(lab[sid].known or ()), sid
    for c in CASES:
        if c.driver:  # a driver case declares exactly the keys its driver names
            src = (SUB / "drivers" / c.driver).read_text()
            named = {k for k in table if re.search(rf"[\"']{k}[\"']", src)} - cond
            assert set(expected_known(c, module_of(c), table, cond)) == named, c.id
    assert set(KNOWN_DEFECTS) - set(CONDITIONAL_KNOWN) <= set().union(
        *(expected_known(c, module_of(c), table, cond) for c in CASES)
    )


def test_oracle_tags_are_defined() -> None:
    tags = {"tprof_graph_last_replay_lost", "pytorch_no_attach_thread", "fork_child_buffer", "kineto_clock_gap"}
    for rule in _lab.UNTAGGED.values():
        for ev in (
            {"limit_pct": 5.0},
            {"active_step_worst_pct": 20.0},
            {"lost_in": "sys-trace"},
            {"over_5pct": "sys"},
            {"hung_or_failed": "kt_cp"},
        ):
            k = rule(ev)
            if k:
                tags.add(k)
    assert tags <= set(ALL_KNOWN)


def _runs(cfgs: dict, rounds: int = 5, noise: float = 0.0) -> str:
    """tprof_run lines of workload train; cfgs: {config: per-step times (a list) or a per-step time}; every round's
    steps move by +-noise (relative) for the unprofiled runs and the other way for the profiled ones."""
    out = []
    for r in range(1, rounds + 1):
        for cfg, st in cfgs.items():
            steps = list(st) if isinstance(st, (list, tuple)) else [st] * 40
            f = 1 + noise * (r % 3 - 1) * (1 if cfg == "none" else -1)
            vals = [round(v * f, 4) for v in steps]
            med = sorted(vals)[len(vals) // 2]
            out.append(f"tprof_run round={r} name={cfg} wl=train median_ms={med} steps_ms={','.join(map(str, vals))}")
    return "\n".join(out) + "\n"


def test_tprof_gate_and_mapping() -> None:
    """t02: torch.profiler (CPU and GPU activity) over every step is judged against the whole-run limit (5%; it is not a
    window), on the Student-t interval of the paired per-round ratios."""
    rows = {**BASE, ("cuda", "train"): (1.95, 18.2, [2840])}
    text = _summary(rows) + _runs({"none": 1.65, "cuda": 1.95})
    v, ev = o.ORACLES["t02"](text)
    assert v == "FAIL"
    assert ev["limit_pct"] == 5.0 == o.WHOLE_RUN_LIMIT
    assert ev["pct"] == pytest.approx(18.18, abs=0.01)
    assert ev["rounds"] == 5
    verdict = _lab.to_verdict(next(c for c in CASES if c.scenario == "t02"), v, ev)
    assert verdict.status == FAIL
    # no filed issue covers the cost: a cost over the limit is a new failure
    assert verdict.findings[0].known is None
    assert "step_cost_18.18pct_over_the_5.0pct_limit" in verdict.findings[0].detail
    # +12.45% (the 2026-12-12 run) is over the whole-run limit, no longer under the 15% window limit
    assert o.ORACLES["t02"](_summary(rows) + _runs({"none": 1.65, "cuda": 1.855}))[0] == "FAIL"
    # an interval that straddles the limit: INCONCLUSIVE, not PASS or FAIL
    rows[("cuda", "train")] = (1.72, 4.2, [2840])
    assert o.ORACLES["t02"](_summary(rows) + _runs({"none": 1.65, "cuda": 1.72}, noise=0.03))[0] == "INCONCLUSIVE"
    rows[("cuda", "train")] = (1.68, 1.8, [2840])
    assert o.ORACLES["t02"](_summary(rows) + _runs({"none": 1.65, "cuda": 1.68}))[0] == "PASS"
    # failed torch.profiler rounds are a FAIL that is not the known cost
    failed = "tprof_failed name=cuda workload=train failed=1 of=3"
    v, ev = o.ORACLES["t02"](_summary(rows, failed))
    verdict = _lab.to_verdict(next(c for c in CASES if c.scenario == "t02"), v, ev)
    assert verdict.status == FAIL
    assert verdict.findings[0].known is None
    # the baseline's failure is the test's own problem
    assert o.ORACLES["t02"](_summary(rows, "tprof_failed name=none workload=train failed=1 of=3"))[0] == INFRA_ERROR


def test_t17_control() -> None:
    rows = {**BASE, ("cuda_noreg", "train"): (1.66, 0.5, [0])}
    assert o.ORACLES["t17"](_summary(rows))[0] == "PASS"
    rows[("cuda_noreg", "train")] = (1.66, 0.5, [2840])
    v, ev = o.ORACLES["t17"](_summary(rows))
    assert v == "FAIL"
    assert "did_not_disable" in ev["reason"]


def _sched(active: float, wait: float = 1.65, after_first: float | None = None) -> list[float]:
    """40 steps of the schedule config (wait 5, warm-up 2, active 5, repeat 3): active steps take *active*, the first
    wait steps after the first window *after_first* (default *wait*)."""
    out = []
    for i in range(40):
        if i < 36 and i % 12 >= 7:
            out.append(active)
        elif after_first is not None and 12 <= i < 17:
            out.append(after_first)
        else:
            out.append(wait)
    return out


def test_t04_active_steps() -> None:
    """t04: the area's window rules on the schedule window against the same steps of the unprofiled runs."""
    text = _summary(dict(BASE)) + _runs({"none": 1.65, "schedule": _sched(2.01)})
    v, ev = o.ORACLES["t04"](text)
    assert v == "FAIL"
    assert ev["active_steps_pct"] == pytest.approx(21.82, abs=0.01)
    assert "schedule_window_active_steps" in ev["new"]
    case = next(c for c in CASES if c.scenario == "t04")
    assert _lab.to_verdict(case, v, ev).findings[0].known is None  # no filed issue: new
    # within 15%, recovered, no stall: PASS
    assert o.ORACLES["t04"](_summary(dict(BASE)) + _runs({"none": 1.65, "schedule": _sched(1.80)}))[0] == "PASS"
    # the wait steps after the first window stay 5% slower: no recovery
    v, ev = o.ORACLES["t04"](_summary(dict(BASE)) + _runs({"none": 1.65, "schedule": _sched(1.80, after_first=1.74)}))
    assert v == "FAIL"
    assert "recovery" in ev["new"]
    # a straddling interval of the active steps is INCONCLUSIVE
    text = _summary(dict(BASE)) + _runs({"none": 1.65, "schedule": _sched(1.90)}, noise=0.03)
    assert o.ORACLES["t04"](text)[0] == "INCONCLUSIVE"


def test_single_configs() -> None:
    text = (
        'single TPROF {"config": "attrib", "kernels": 680, "kernels_linked_to_op": 680, "annotation_ranges": 20}\n'
        'single TPROF {"config": "memcpy", "copies_expected": 400, "copies_recorded": 400, "bytes": [4194304]}\n'
        'single TPROF {"config": "toggle", "gpu_events": 1420, "note": "off for 10"}\n'
    )
    for name in ("t08", "t09", "t19"):
        assert o.ORACLES[name](text)[0] == "PASS", name
    assert o.ORACLES["t09"](text.replace('"copies_recorded": 400', '"copies_recorded": 399'))[0] == "FAIL"
    assert o.ORACLES["t08"]("")[0] == INFRA_ERROR


def test_t10_kineto_under_rocprofv3() -> None:
    text = (
        'kineto alone: "kineto_gpu_events": 10000 | client\n'
        'kineto under rocprofv3 --kernel-trace: "kineto_gpu_events": 0 rocprofv3_kernel_rows=10502 | \n'
        'kineto under rocprofv3 --sys-trace: "kineto_gpu_events": 0 rocprofv3_kernel_rows=10502 | \n'
    )
    v, ev = o.ORACLES["t10"](text)
    assert v == "FAIL"
    case = next(c for c in CASES if c.scenario == "t10")
    assert _lab.to_verdict(case, v, ev).findings[0].known == "kineto_under_rocprofv3"
    assert o.ORACLES["t10"](text.replace("10000", "0"))[0] == INFRA_ERROR


CHILDREN = (
    "child-tprof method=spawn parent_init=0: TORCH_CHILD pid=1 method=spawn ok=True kineto_gpu_events=100 "
    "TORCH_CHILD pid=2 method=spawn ok=True kineto_gpu_events=100\n"
    "child-tprof method=spawn parent_init=1: TORCH_CHILD pid=3 method=spawn ok=True kineto_gpu_events=0 "
    "TORCH_CHILD pid=4 method=spawn ok=True kineto_gpu_events=0\n"
    "child-plain method=forkserver rc=0 exitcodes=0,0 errors=0\n"
    "child-rocprofv3 method=forkserver rc=0 TORCH_PARENT child pid=5 exitcode=1 TORCH_PARENT child pid=6 exitcode=1  "
    "errors=2 signal_typeerror=2\n"
)


def test_children_oracles() -> None:
    assert o.ORACLES["mp07"](CHILDREN)[0] == "FAIL"
    v, ev = o.ORACLES["mp05"](CHILDREN)
    assert v == "FAIL"
    assert ev["child_exitcodes"] == "1,1"
    assert ev["known"] == "forkserver_workers_crash"
    case = next(c for c in CASES if c.scenario == "mp05")
    assert _lab.to_verdict(case, v, ev).findings[0].known == "forkserver_workers_crash"
    ok = CHILDREN.replace(
        "exitcode=1 TORCH_PARENT child pid=6 exitcode=1  errors=2 signal_typeerror=2",
        "exitcode=0 " "TORCH_PARENT child pid=6 exitcode=0  errors=0 signal_typeerror=0",
    )
    assert o.ORACLES["mp05"](ok)[0] == "PASS"


def test_forkserver_known_only_with_control_and_signature() -> None:
    """191: a forkserver failure without rocprofv3 is the environment's (INFRA_ERROR); a profiled failure is the known
    crash only with the TypeError from signal.signal in every failed child and the parent's exit 0, else new."""
    case = next(c for c in CASES if c.scenario == "mp05")
    ctl_fails = CHILDREN.replace(
        "child-plain method=forkserver rc=0 exitcodes=0,0", "child-plain method=forkserver " "rc=0 exitcodes=1,1"
    )
    assert o.ORACLES["mp05"](ctl_fails)[0] == INFRA_ERROR
    no_ctl = "\n".join(ln for ln in CHILDREN.splitlines() if not ln.startswith("child-plain"))
    assert o.ORACLES["mp05"](no_ctl)[0] == INFRA_ERROR
    for other in (
        CHILDREN.replace("signal_typeerror=2", "signal_typeerror=0"),  # another crash (OOM, abort)
        CHILDREN.replace("signal_typeerror=2", "signal_typeerror=1"),  # one child without the signature
        CHILDREN.replace("pid=6 exitcode=1", "pid=6 exitcode=-11"),  # a child killed by SIGSEGV
        CHILDREN.replace("method=forkserver rc=0 TORCH", "method=forkserver rc=134 TORCH"),  # the parent aborted
    ):
        v, ev = o.ORACLES["mp05"](other)
        assert v == "FAIL"
        assert "known" not in ev
        assert ev["new"].startswith("forkserver_run_failed_without_the_known_signature")
        assert _lab.to_verdict(case, v, ev).findings[0].known is None
    assert "mp05" not in _lab.UNTAGGED  # the oracle tags it, never the position


def test_g02_race_known_other_loss_new() -> None:
    race = "TORCH_GRAPH mode=graph nodes=256 replays=8 expected=2048 got=1792 delay_ms=0\n"
    v, ev = o.g02(race)
    assert v == "FAIL"
    assert ev["known"] == "tprof_graph_last_replay_lost"
    assert "new" not in ev
    delayed = "TORCH_GRAPH mode=graph nodes=256 replays=8 expected=2048 got=1792 delay_ms=20\n"
    v, ev = o.g02(delayed)
    assert v == "FAIL"
    assert "new" in ev
    assert "known" not in ev
    assert o.g02("TORCH_GRAPH mode=eager nodes=4 replays=8 expected=32 got=32 delay_ms=0\n")[0] == "PASS"


def test_s04_and_mp09() -> None:
    s = "\n".join(f"faults {t} SUMMARY: faults=0 runs={n}" for t, n in (("sys", 8), ("kernel", 3), ("none", 2)))
    assert o.s04(s)[0] == "PASS"
    assert o.s04(s.replace("faults sys SUMMARY: faults=0", "faults sys SUMMARY: faults=1"))[0] == "FAIL"
    assert o.s04(s.replace("faults none SUMMARY: faults=0", "faults none SUMMARY: faults=1"))[0] == INFRA_ERROR
    ddp = (
        "ddp baseline rc=0 elapsed=20s rank0 step 0 loss 1.2345;rank1 step 0 loss 1.2345;\n"
        "ddp rank0_3groups rc=137 elapsed=200s \n"
        "ddp all_1group rc=0 elapsed=30s rank0 step 0 loss 1.2345;rank1 step 0 loss 1.2345;\n"
    )
    v, ev = o.mp09(ddp)
    assert v == "PASS"
    assert ev["documented_limitation"] == "rank0_3groups=killed_at_time_limit"
    v, ev = o.mp09(
        ddp.replace(
            "all_1group rc=0 elapsed=30s rank0 step 0 loss 1.2345", "all_1group rc=0 elapsed=30s rank0 step 0 loss 1.3"
        )
    )
    assert v == "FAIL"
    assert ev["all_1group"] == "wrong_loss"


def test_p12_and_at06() -> None:
    lines = "".join(
        f"carveout mode={m} | CARVE ratio matmul={r} linear=1.10 (1.00 = carve-out had no effect)\n"
        for m, r in (
            ("none", "1.13"),
            ("--kernel-trace", "1.13"),
            ("--sys-trace", "1.01"),
            ("--hip-runtime-trace", "1.14"),
        )
    )
    v, ev = o.p12(lines)
    assert v == "FAIL"
    assert ev["lost_in"] == "sys-trace"
    case = next(c for c in CASES if c.scenario == "p12")
    assert _lab.to_verdict(case, v, ev).findings[0].known == "carveout_lost_queue_replacement"
    v, ev = o.p12(
        lines.replace("mode=--kernel-trace | CARVE ratio matmul=1.13", "mode=--kernel-trace | CARVE ratio matmul=1.00")
    )
    assert _lab.to_verdict(case, v, ev).findings[0].known is None
    both = lines.replace(
        "mode=--hip-runtime-trace | CARVE ratio matmul=1.14", "mode=--hip-runtime-trace | CARVE ratio matmul=1.02"
    )
    v, ev = o.p12(both)
    assert ev["lost_in"] == "sys-trace,hip-runtime-trace"
    assert _lab.to_verdict(case, v, ev).findings[0].known == "carveout_lost_queue_replacement"
    assert o.p12(lines.replace("mode=none | CARVE ratio matmul=1.13", "mode=none | CARVE ratio matmul=1.01"))[0] == (
        "SKIP_UNSUPPORTED"
    )
    at = "at06 attach_thread=0\nat06 attach rc=1 kernels=0 marker_records=0\nat06 noattach target_rc=0 steps=40\n"
    assert o.at06(at)[1]["known"] == "pytorch_no_attach_thread"
    assert "new" in o.at06(at.replace("attach_thread=0", "attach_thread=1"))[1]


def _c1b(modes, spread=0.0, rows=5, rounds=5):
    """c1b lines: a warm-up run of the first mode, then *rounds* rounds; the unprofiled runs move by +-spread/2 percent
    from round to round (the profiled ones the other way), so the intervals have a width."""
    out = f"c1b mode={modes[0][0]} run0 rc=0 elapsed=30s sizes=4 kernel_trace_files=0 trace_rows=0 131072:1\n"
    for r in range(1, rounds + 1):
        for m, b in modes:
            d = (spread / 200) * (r % 3 - 1) * (1 if m == "none" else -1)
            x = b * (1 + d)
            out += (
                f"c1b mode={m} run{r} rc=0 elapsed=30s sizes=4 kernel_trace_files=0 trace_rows={rows} "
                f"131072:{x} 524288:{x} 2097152:{x} 8388608:{x}\n"
            )
    return out


def test_c1b_and_s06b() -> None:
    lines = _c1b((("none", 100.0), ("kernel", 99.0), ("sys", 45.0)))
    v, ev = o.ORACLES["com01b"](lines)
    assert v == "FAIL"
    assert ev["over_5pct"] == "sys"
    case = next(c for c in CASES if c.scenario == "com01b")
    assert _lab.to_verdict(case, v, ev).findings[0].known is None  # no filed issue covers the cost: new
    assert o.ORACLES["com01b"](_c1b((("none", 100.0), ("kernel", 99.0))))[0] == "PASS"
    # an interval that straddles the 5% limit (rate metric: unprofiled / profiled - 1) is INCONCLUSIVE
    assert o.ORACLES["com01b"](_c1b((("none", 100.0), ("kernel", 95.2)), spread=8.0))[0] == "INCONCLUSIVE"
    v, ev = o.ORACLES["com01b"](_c1b((("none", 100.0), ("kernel", 95.0))))
    assert v == "FAIL"  # a 5.0% loss is a 5.26% rate cost
    assert ev["kernel_worst_rate_overhead_large_pct"] == pytest.approx(5.26, abs=0.01)
    assert ev["rounds"] == 5
    # a profiled run that exited 0 without trace rows fails, whatever its bandwidth
    v, ev = o.ORACLES["com01b"](_c1b((("none", 100.0), ("kernel", 99.0)), rows=0))
    assert v == "FAIL"
    assert ev["new"] == "no_trace_rows_under:kernel"
    # a profiled mode whose runs crash before printing any size (rc 139): run_failed, not a mode that disappears
    good = _c1b((("none", 100.0), ("kernel", 99.0)))
    crashed = good + "".join(
        f"c1b mode=sys run{r} rc=139 elapsed=3s sizes=0 kernel_trace_files=0 trace_rows=0\n" for r in (1, 2, 3, 4, 5)
    )
    v, ev = o.ORACLES["com01b"](crashed)
    assert v == "FAIL"
    assert "run_failed:sys_run1(rc=139)" in ev["new"]
    assert "too_few_rounds_with_values:sys(0)" in ev["new"]
    # a run that printed every size and then crashed at exit is a failure and not a sample
    late = good.replace("c1b mode=kernel run2 rc=0", "c1b mode=kernel run2 rc=134")
    v, ev = o.ORACLES["com01b"](late)
    assert v == "FAIL"
    assert ev["new"].startswith("run_failed:kernel_run2(rc=134)")
    # an unprofiled run that fails: INFRA_ERROR
    v, ev = o.ORACLES["com01b"](good.replace("c1b mode=none run3 rc=0", "c1b mode=none run3 rc=1"))
    assert v == "INFRA_ERROR"
    assert "unprofiled_runs_failed:run3(rc=1)" in ev["reason"]
    hung = "c1b mode=kt_cp run1 rc=137 elapsed=300s sizes=2\nc1b mode=none run1 rc=0 elapsed=30s sizes=4\n"
    v, ev = o.ORACLES["s06b"](hung)
    s06b = next(c for c in CASES if c.scenario == "s06b")
    assert v == "FAIL"
    assert _lab.to_verdict(s06b, v, ev).findings[0].known == "collection_period_hang"
    v, ev = o.ORACLES["s06b"](hung.replace("mode=none run1 rc=0", "mode=none run1 rc=137"))
    assert _lab.to_verdict(s06b, v, ev).findings[0].known is None


def test_vllm_oracles() -> None:
    base = "vllm plain rc=0 elapsed=60s VLLM_READY VLLM_GEN n=4\n"
    s09 = base + "vllm cycles20 rc=0 elapsed=94s VLLM_DONE mode=cycles\n"
    assert o.ORACLES["s09"](s09)[0] == "PASS"
    mp11 = (
        base + "vllm tprof rc=0 elapsed=70s VLLM_GEN\nVLLM_TRACE file=a.json gpu_kernels=20296\n"
        "vllm rpv3_kernel_tprof rc=0 elapsed=80s VLLM_GEN\nVLLM_TRACE file=b.json gpu_kernels=0\n"
    )
    v, ev = o.ORACLES["mp11"](mp11)
    case = next(c for c in CASES if c.scenario == "mp11")
    assert v == "FAIL"
    assert _lab.to_verdict(case, v, ev).findings[0].known == "kineto_under_rocprofv3"
    s10 = (
        "S10 run=csv rc=134 generated=4 mmap_error=1\nS10 run=rocpd rc=134 generated=4 mmap_error=1\n"
        "S10 run=spawn rc=0 generated=4 mmap_error=0\n"
    )
    assert o.s10(s10)[1]["known"] == "fork_child_buffer"
    assert "new" in o.s10(s10.replace("run=spawn rc=0", "run=spawn rc=1"))[1]


def test_judge_rules_and_clock_gap() -> None:
    case = next(c for c in CASES if c.scenario == "t09")
    assert _lab.judge(case, "LAB_INFRA_ERROR x", 0)[0] == INFRA_ERROR
    text = 'single TPROF {"config": "memcpy", "copies_expected": 400, "copies_recorded": 0, "bytes": []}\n'
    assert _lab.judge(case, text, 1)[0] == INFRA_ERROR
    v, ev = _lab.judge(case, text, 0)
    ev = _lab.apply_clock_gap(case, v, ev, 30.0)
    assert _lab.to_verdict(case, v, ev).findings[0].known == "kineto_clock_gap"
    t17 = next(c for c in CASES if c.scenario == "t17")
    assert "known" not in _lab.apply_clock_gap(t17, "FAIL", {"gpu_events": 0}, 30.0)
    assert _lab.to_verdict(case, "SKIP_UNSUPPORTED", {"reason": "x"}).status == UNSUPPORTED
    assert _lab.to_verdict(case, "PASS", {"copies_recorded": 400}).status == PASS


# ----------------------------------------------------------------------------- driver cases
DRIVERS = pathlib.Path(__file__).resolve().parents[1] / "drivers"
DRIVER_TAGS = {
    "interaction_driver.py": {
        "cu_mask_dropped_queue_replacement",
        "blocking_sync_waits_spin",
        "stream_create_pending_callback_hang",
        "signal_pool_crash_pmc",
        "fork_handler_deadlock",
        "module_unload_waits",
        "signal_handlers_replaced",
        "attach_signal_handlers",
        "attach_new_queue",
    },
    "torch_features_driver.py": {
        "kineto_under_rocprofv3",
        "tprof_kernel_name_kd_suffix",
        "tprof_device_index",
        "proton_late_no_data",
        "proton_late_rocprofv3",
        "kineto_buffer_full_silent",
        "proton_late_exit_abort",
        "inductor_kernel_file_missing",
    },
    "torch_interaction_driver.py": {
        "code_object_load_waits",
        "signal_handlers_replaced",
        "tprof_fault_stop_raises",
        "fault_exit_hang",
        "pytorch_no_attach_thread",
        "shared_output_database",
    },
    "torch_moments_driver.py": {"pytorch_no_attach_thread", "profiler_start_stop_other_thread"},
    "attach_interaction_driver.py": {
        "attach_rss_growth",
        "attach_signal_handlers",
        "reattach_missing_state_abort",
        "attacher_killed_kills_target",
        "attach_children_profiled",
        "attach_stopped_or_traced_target",
        "attach_pmc_long_kernel_abort",
        "attach_getenv_crash",
    },
    "_driver_common.py": {"kineto_clock_gap"},
}


@pytest.mark.parametrize("name", sorted(DRIVER_TAGS))
def test_driver_tags_are_known_and_public(name: str) -> None:
    src = (DRIVERS / name).read_text()
    for tag in DRIVER_TAGS[name]:
        assert f'"{tag}"' in src, (name, tag)
        assert tag in ALL_KNOWN, (name, tag)
    assert not re.search(r"\bF\d{1,3}\b(?!\d)|[A-Z]{2,}-\d+", src.replace("# noqa: F401", "")), name


def test_every_driver_case_has_its_driver() -> None:
    for c in CASES:
        if c.module != LAB:
            assert (DRIVERS / c.driver).is_file(), c.id
            assert not c.gpu2 or c.gpus == 2, c.id


def test_driver_verdict_parse() -> None:
    known = set(ALL_KNOWN)
    line = {
        "status": "FAIL",
        "evidence": {"modes": 9},
        "new": ["kernel:threads:crash"],
        "known": ["sys:cumask:cu_mask_dropped(cu_mask_dropped_queue_replacement)", "x/tprof:hang(not_a_key)"],
        "reported": ["pmc:xstream_spin:serialized(counter collection serializes dispatches)"],
    }
    v = _driver.parse("noise\nPROFILER_CASE_VERDICT " + json.dumps(line) + "\n", known)
    assert v.status == FAIL
    by_label = {f.detail: f for f in v.findings}
    assert by_label["kernel:threads:crash"].known is None
    assert by_label["kernel:threads:crash"].check == "crash"
    assert by_label["sys:cumask:cu_mask_dropped(cu_mask_dropped_queue_replacement)"].known == (
        "cu_mask_dropped_queue_replacement"
    )
    assert by_label["x/tprof:hang(not_a_key)"].known is None  # an unknown tag fails the test as new
    ok = dict(line, status="PASS", new=[], known=[])
    assert _driver.parse("PROFILER_CASE_VERDICT " + json.dumps(ok), known).status == PASS
    skip = {"status": "SKIP_UNSUPPORTED", "evidence": {"reason": "x"}}
    assert _driver.parse("PROFILER_CASE_VERDICT " + json.dumps(skip), known).status == UNSUPPORTED
    assert _driver.parse("Traceback ...\n", known).status == INFRA_ERROR


def test_cb09_and_spm_leftover() -> None:
    kt = "feat kt rc=0 wall_s=3.1 files[kernel_trace.csv:2160] kernels[k_compute=1100 k_graph=800] errors=0 done=True"
    text = kt + "\nfeat spm_ok rc=0 wall_s=9 files[] kernels[] errors=0 done=True summary_bytes=-\n"
    v, ev = o.ORACLES["cb09"](text)
    assert v == "PASS"
    assert ev["exit_0_and_done"] == 2
    assert o.ORACLES["cb09"](text.replace("k_compute=1100", "k_compute=11000"))[0] == "FAIL"
    case = next(c for c in CASES if c.scenario == "cb09")
    v, ev = _lab.judge(case, text + "spm_leftover pids=[123:D] (stuck)\n", 0)
    verdict = _lab.to_verdict(case, v, ev)
    assert verdict.status == FAIL
    assert [f.known for f in verdict.findings] == ["spm_stuck_session"]


def test_sub_area_files_are_public() -> None:
    """No tracker keys, finding numbers, home paths, image names of internal repositories or the old env prefix, nor
    any site-specific term listed (comma-separated) in ROCM_TEST_PROFILER_BLOCKED_TERMS (set where the tests run, never
    committed)."""
    terms = [t.strip() for t in os.environ.get("ROCM_TEST_PROFILER_BLOCKED_TERMS", "").split(",") if t.strip()]
    root = DRIVERS.parent
    for f in sorted(root.rglob("*.py")):
        if f.resolve() == pathlib.Path(__file__).resolve():
            continue  # this file spells the patterns it looks for
        src = f.read_text().replace("# noqa: F401", "")
        assert not re.search(r"[A-Z]{2,}-\d+|\bF\d{1,3}(?:_|\b)", src), f.name
        assert not re.search(r"-internal\b|/home/|\bRPO_", src), f.name
        assert not [t for t in terms if t in src], f.name


def _lab_torch(monkeypatch):
    import importlib.util

    helper = pathlib.Path(__file__).resolve().parents[4] / "common" / "profiler" / "node_helper"
    monkeypatch.syspath_prepend(str(helper))
    monkeypatch.syspath_prepend(str(DRIVERS))
    spec = importlib.util.spec_from_file_location("lab_torch", DRIVERS / "lab_torch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_lab_driver_reports_shell_exit_status(monkeypatch) -> None:
    mod = _lab_torch(monkeypatch)
    rc, _ = mod.run(["sh", "-c", "kill -ABRT $$"], timeout=30)
    assert rc == 134  # the oracles parse rc=<digits>, as the shell scripts printed
    rc, _ = mod.run(["sleep", "30"], timeout=0.5)
    assert rc == 124
    rc, txt = mod.run(["sh", "-c", "echo hello"], timeout=30)
    assert (rc, txt) == (0, "hello\n")  # no header line in the output the oracles parse


def test_lab_driver_kills_only_its_own_processes(monkeypatch, tmp_path) -> None:
    """A run's leftovers (a worker that outlives its launcher) are killed when the run ends; a process outside the run
    whose command line looks the same is not (the old pattern kill reached other sessions' jobs)."""
    import subprocess
    import time

    mod = _lab_torch(monkeypatch)
    src = (DRIVERS / "lab_torch.py").read_text()
    assert "kill_matching" not in src
    assert "pkill" not in src
    marker = tmp_path / "c1b_allreduce_like.sh"
    marker.write_text("sleep 60\n")
    outsider = subprocess.Popen(["sh", str(marker)], start_new_session=True)
    try:
        left = tmp_path / "left.pid"
        rc, _ = mod.run(["sh", "-c", f"setsid sh {marker} & echo $! > {left}; sleep 1.5"], timeout=30)
        assert rc == 0
        pid = int(left.read_text())
        time.sleep(0.3)
        assert not mod.procs.alive(pid)  # the run's own leftover is gone
        assert outsider.poll() is None  # the look-alike outside the run is untouched
    finally:
        outsider.kill()
        outsider.wait()


def test_lab_driver_root_commands_use_the_node_helper(monkeypatch) -> None:
    mod = _lab_torch(monkeypatch)
    src = (DRIVERS / "lab_torch.py").read_text()
    assert '"sudo"' not in src  # root commands go through privileged.as_root / run_as_root
    monkeypatch.setattr(mod.privileged, "root_access", lambda: "root")
    cmd, env = mod.as_root(["python3", "x.py"], {"ROCP_TOOL_ATTACH": "1"})
    assert cmd[0] == "env"
    assert "ROCP_TOOL_ATTACH=1" in cmd
    assert cmd[-2:] == ["python3", "x.py"]
    assert env == {}


def test_lab_driver_seeded_order(monkeypatch) -> None:
    monkeypatch.setenv("ROCM_TEST_PROFILER_SEED", "7")
    a = _lab_torch(monkeypatch)
    order_a = list(range(10))
    a.RNG.shuffle(order_a)
    b = _lab_torch(monkeypatch)
    order_b = list(range(10))
    b.RNG.shuffle(order_b)
    assert order_a == order_b
    assert a.SEED == 7


def test_gpu_fault_case_runs_weekly_only() -> None:
    """rpo_361 makes a real GPU memory fault (and a GPU trap) in its own process; a fault can disturb another
    process's job on the same GPU, so the case stays out of the nightly set (not marked state-mutating: it changes no
    persistent GPU or host state)."""
    case = next(c for c in CASES if c.id == "rpo_361_pytorch_interaction")
    assert case.ci == "weekly"
    assert not case.risky


def test_step_time_gates_run_weekly_only() -> None:
    """t02 (whole-run 5%) and t04 (window rules: 15% inside, 1% outside) judge step times: other jobs' CPU load on a
    shared node can flip them, so they run weekly on a reserved node like the gated overhead cases."""
    by = {c.id: c for c in CASES}
    assert by["rpo_180_t02_tprof_gpu_activity_cost"].ci == "weekly"
    assert by["rpo_185_t04_tprof_schedule_window"].ci == "weekly"
    assert by["rpo_179_t01_tprof_cpu_activity"].ci == "nightly"


def test_attach_cases_and_modes_follow_the_ptrace_probe():
    assert {c.id for c in CASES if c.attach} == {"rpo_198_at06_attach_pytorch"}
    # drivers that run live attach sessions as some of their modes drop those modes (logged) where ptrace is refused
    for name in ("interaction_driver.py", "torch_interaction_driver.py", "torch_moments_driver.py"):
        assert "attach_session.ptrace_denied()" in (DRIVERS / name).read_text(), name


def test_attach_interaction_keeps_its_start_up_cases_without_ptrace(monkeypatch, tmp_path) -> None:
    """362 runs its attach-ready start-up cases (nobody attaches) where ptrace is refused and skips only the cases
    that attach, listing them (MI355 CI 2026-12-08: a start-up case hit a GPU fault the whole-case skip would hide)."""
    import importlib.util

    helper = pathlib.Path(__file__).resolve().parents[4] / "common" / "profiler" / "node_helper"
    monkeypatch.syspath_prepend(str(helper))
    monkeypatch.syspath_prepend(str(DRIVERS))
    monkeypatch.setattr(sys, "argv", ["attach_interaction_driver.py", str(tmp_path / "out")])
    spec = importlib.util.spec_from_file_location("attach_interaction_driver", DRIVERS / "attach_interaction_driver.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert [n for n, _ in mod.CASES[:3]] == list(mod.START_UP)
    ran = []
    monkeypatch.setattr(mod, "ptrace_denied", lambda: "rocprofv3 --attach cannot ptrace a running process here: x")
    monkeypatch.setattr(mod, "CASES", [(n, lambda d, n=n: (ran.append(n), ([], {}))[1]) for n, _ in mod.CASES])
    monkeypatch.setattr(mod, "BIN", tmp_path)
    (tmp_path / "attach_probe").write_text("")
    monkeypatch.setattr(mod, "AS_ROOT", False)
    monkeypatch.setattr(mod.privileged, "root_access", lambda: "root")
    monkeypatch.setattr(mod, "build_file", lambda name: str(tmp_path / name))

    class Ref:
        pid = 1
        logs: list = []

        def __init__(self, ready=False):
            pass

        def finish(self):
            return "", 0

        def kill(self):
            pass

    monkeypatch.setattr(mod, "Target", Ref)
    monkeypatch.setattr(mod, "run_steps", lambda t, steps, bad: (True,))
    got = {}
    monkeypatch.setattr(
        mod, "verdict", lambda v, ev, **kw: got.update(v=v, ev=ev, kw=kw) or (_ for _ in ()).throw(SystemExit)
    )
    with pytest.raises(SystemExit):
        mod.main()
    assert ran == list(mod.START_UP)
    assert got["v"] == "PASS"
    assert "before_gpu_init:no_ptrace" in got["ev"]["skipped"]
    assert got["ev"]["attach_cases_not_run"].startswith("rocprofv3 --attach cannot ptrace")
    assert got["kw"]["checked"] == []  # only start-up cases ran: no attach defect was checked


def test_attach_interaction_driver_runs_commands_directly_as_root(monkeypatch) -> None:
    import importlib.util

    helper = pathlib.Path(__file__).resolve().parents[4] / "common" / "profiler" / "node_helper"
    monkeypatch.syspath_prepend(str(helper))
    monkeypatch.syspath_prepend(str(DRIVERS))
    spec = importlib.util.spec_from_file_location("attach_interaction_driver", DRIVERS / "attach_interaction_driver.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    src = (DRIVERS / "attach_interaction_driver.py").read_text()
    assert '"sudo", "-n"' not in src  # every root command goes through the node helper's privileged module
    monkeypatch.setattr(mod.privileged, "root_access", lambda: "root")
    assert mod.env_prefix({"A": "1"})[0] == "env"
    assert mod.sudo(["true"]).returncode == 0
    assert mod.sudo(["rocm-test-no-such-command"]).returncode == 127
    monkeypatch.setattr(mod.privileged, "root_access", lambda: "sudo")
    monkeypatch.setattr(mod.privileged, "sudo_path", lambda: "/usr/bin/sudo")
    assert mod.env_prefix()[:3] == ["/usr/bin/sudo", "-n", "env"]


def test_attach_interaction_without_root_is_blocked(monkeypatch, tmp_path) -> None:
    """A missing privilege is BLOCKED (SKIP_NO_TOOL), as the sub-area's verdict table says, not a TEST PLATFORM skip."""
    import importlib.util

    helper = pathlib.Path(__file__).resolve().parents[4] / "common" / "profiler" / "node_helper"
    monkeypatch.syspath_prepend(str(helper))
    monkeypatch.syspath_prepend(str(DRIVERS))
    monkeypatch.setattr(sys, "argv", ["attach_interaction_driver.py", str(tmp_path / "out")])
    spec = importlib.util.spec_from_file_location("attach_interaction_driver", DRIVERS / "attach_interaction_driver.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "BIN", tmp_path)
    (tmp_path / "attach_probe").write_text("")
    monkeypatch.setattr(mod.privileged, "root_access", lambda: "")
    got = {}
    monkeypatch.setattr(mod, "verdict", lambda v, ev, **kw: got.update(v=v, ev=ev) or (_ for _ in ()).throw(SystemExit))
    with pytest.raises(SystemExit):
        mod.main()
    assert got["v"] == "SKIP_NO_TOOL"
    assert _driver.STATUS[got["v"]] == "BLOCKED"


def test_attach_case_keys_cover_every_known_check(monkeypatch, tmp_path) -> None:
    """Every key of the 362 driver's KNOWN table is listed for the cases whose checks make it (CASE_KEYS), so the
    'checked' list it prints names only defects whose cases ran."""
    d = _driver_module(monkeypatch, tmp_path, "attach_interaction_driver.py")
    assert set(d.KNOWN.values()) <= {k for keys in d.CASE_KEYS.values() for k in keys}
    assert set(d.CASE_KEYS) <= {n for n, _ in d.CASES}


def _driver_module(monkeypatch, tmp_path, name):
    import importlib.util
    import sys

    helper = pathlib.Path(__file__).resolve().parents[4] / "common" / "profiler" / "node_helper"
    monkeypatch.syspath_prepend(str(helper))
    monkeypatch.syspath_prepend(str(DRIVERS))
    monkeypatch.setattr(sys, "argv", [name, str(tmp_path)])
    spec = importlib.util.spec_from_file_location(name[:-3], DRIVERS / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _st(pid, fork_handler=False, note="", child=True):
    return {
        "pid": pid,
        "child": child,
        "fork_handler": fork_handler,
        "note": note,
        "file": f"/o/x.child{pid}.stack.txt",
    }


def test_350_fork_child_hangs_are_known_only_with_the_fork_handler_stack(monkeypatch, tmp_path) -> None:
    d = _driver_module(monkeypatch, tmp_path, "interaction_driver.py")

    def cls(case, check, mode, recs):
        return d.classify(case, mode, check, "detail", {mode: {case: {"stacks": recs}}})

    for case, check in sorted(d.FORK_CHILD_CHECKS):
        for mode in ("kernel", "kernel_copy", "kernel_nosig", "attach_ready", "sys", "pmc"):
            tag, regression, detail = cls(case, check, mode, [_st(9, fork_handler=True)])
            assert (tag, regression) == ("fork_handler_deadlock", ""), (case, check, mode)
            assert "child 9 is in rocprofiler-sdk's fork handler" in detail
    # no stack (no gdb, ptrace refused, nothing alive long enough) or another stack: new, with the reason
    tag, _, detail = cls("fork_exit", "hang", "kernel_copy", [_st(9, note="gdb not installed")])
    assert tag == ""
    assert detail == "detail (stack not captured: gdb not installed)"
    tag, _, detail = cls("signals", "hang", "kernel", [])
    assert tag == ""
    assert "stack not captured: no fork child of the program was alive long enough" in detail
    tag, _, detail = cls("fork_many", "fork_child_stuck", "kernel", [_st(9)])
    assert tag == ""
    assert "child stack not in rocprofiler-sdk's fork handler" in detail
    # the --pmc exit hang fixed in older builds stays a regression unless the stack is the fork-handler deadlock
    assert cls("fork_exit", "hang", "pmc", [_st(9)])[1].startswith("pmc_fork_child_exit_hang")
    assert cls("fork_exit", "hang", "pmc", [_st(9, fork_handler=True)])[:2] == ("fork_handler_deadlock", "")
    # other checks keep their tables, with no stack text
    assert cls("module_unload", "unload_waits_for_other_kernels", "kernel", [])[0] == "module_unload_waits"
    assert cls("module_unload", "unload_waits_for_other_kernels", "kernel", [])[2] == "detail"
    assert d.KNOWN.get(("signals", "hang")) is None


def test_350_recorded_stacks_classify(monkeypatch, tmp_path) -> None:
    """A stack recorded for a fork_exit hang (the child waits in the SDK fork handler) classifies as that defect."""
    from tests.common.profiler.node_helper import stacks

    child = (
        'Thread 1 (process 816143 "interaction_pro"):\n'
        "#1  0x0000740d25e6f714 in pthread_mutex_lock () from libc.so.6\n"
        "#2  0x0000740d2788f9d0 in PTL::ThreadPool::get_thread_id(std::thread::id) () from librocprofiler-sdk.so\n"
        "#5  0x0000740d26e9e5e2 in rocprofiler::internal_threading::(anonymous namespace)::"
        "create_forked_callback_threads() () from librocprofiler-sdk.so\n"
        "#7  0x0000740d25ec5cb8 in fork () from libc.so.6\n"
    )
    assert stacks.in_fork_handler(child)
    monkeypatch.setattr(stacks, "capture", lambda pid, timeout=40.0: (child, ""))
    rec = stacks.record(4242, tmp_path / "fork_exit")
    d = _driver_module(monkeypatch, tmp_path, "interaction_driver.py")
    assert d.classify("fork_exit", "kernel_copy", "hang", "x", {"kernel_copy": {"fork_exit": {"stacks": [rec]}}})[
        0
    ] == ("fork_handler_deadlock")


def test_361_hangs_are_the_fork_handler_deadlock_only_with_that_stack(monkeypatch, tmp_path) -> None:
    t = _driver_module(monkeypatch, tmp_path, "torch_interaction_driver.py")
    hit = [_st(9, fork_handler=True)]
    assert t.known_tag("loader_worker_death", "hang", "kernel", {}, hit) == "fork_handler_deadlock"
    assert t.known_tag("loader_worker_death", "child_left_running", "sys", {}, hit) == "fork_handler_deadlock"
    assert t.known_tag("loader_worker_death", "hang", "kernel", {}, [_st(9)]) == ""
    assert t.known_tag("loader_worker_death", "hang", "kernel", {}, []) == ""
    assert t.known_tag("device_fault", "hang", "kernel", {}, []) == "fault_exit_hang"  # unchanged


def test_350_left_running_counts_live_processes_only(monkeypatch, tmp_path) -> None:
    """A child that outlives the probe briefly is not left running; nor is a zombie (an init that does not reap)."""
    import subprocess
    import time

    d = _driver_module(monkeypatch, tmp_path, "interaction_driver.py")
    p = subprocess.Popen(["sh", "-c", "sleep 0.5 & exit 0"], start_new_session=True)
    p.wait()
    t0 = time.time()
    assert d._left(p.pid, grace=10) == []
    assert time.time() - t0 < 5
    p = subprocess.Popen(["sh", "-c", "sleep 30 & exit 0"], start_new_session=True)
    p.wait()
    try:
        (pid,) = d._left(p.pid, grace=1)
        monkeypatch.setattr(d.stacks, "live", lambda x: x != pid)  # the same process as a zombie
        assert d._left(p.pid, grace=1) == []
    finally:
        os.killpg(p.pid, 9)


def test_torch_precondition_rules() -> None:
    """One rule for the PyTorch and overhead sub-areas: missing module or a non-ROCm torch is TEST PLATFORM; an import
    that raises, a probe that crashes or a ROCm torch without a GPU is INFRA_ERROR; the HIP versions are compared in
    every component both print (build id too); an unreadable side is TEST PLATFORM with the reason, never a match."""
    from tests.e2e.profiler.pytorch._torch_check import classify, compare_versions

    rock = "/opt/sdk"
    ok = "TORCH_HIP 7.18.26473 TORCH 2.15.0\nTORCH_GPU yes\nTORCH_LIB /opt/sdk/lib/libamdhip64.so.7\n"
    r = classify(0, ok, "7.18.26473-0000000\n", rock, "py")
    assert r.status == ""
    assert r.stack.startswith("match(torch HIP 7.18.26473, --rock-dir hipconfig 7.18.26473")
    assert r.verdict() is None
    assert classify(3, "PROBE_MISSING vllm vllm\n", "", rock, "py").status == UNSUPPORTED
    assert classify(4, "PROBE_IMPORT_ERROR torch OSError: libamdhip64.so: cannot open\n", "", rock, "py").status == (
        INFRA_ERROR
    )
    assert classify(139, "Segmentation fault\n", "", rock, "py").status == INFRA_ERROR
    assert classify(0, "TORCH_HIP None TORCH 2.15.0+cpu\n", "", rock, "py").status == UNSUPPORTED
    assert classify(0, "TORCH_HIP 7.18.26473 TORCH 2.15.0\nTORCH_GPU no\n", "", rock, "py").status == INFRA_ERROR
    other = classify(0, ok.replace("7.18.26473", "7.16.26332"), "7.18.26473-0000000\n", rock, "py")
    assert other.status == UNSUPPORTED
    assert "7.16.26332" in other.reason
    assert other.stack == "mismatch"
    # same minor, another build of it: not a match
    assert classify(0, ok.replace("26473", "26475"), "7.18.26473\n", rock, "py").status == UNSUPPORTED
    assert compare_versions("7.18.26473-abc1234", "7.18.26473-def5678").startswith("PyTorch runs HIP build")
    assert compare_versions("7.18.26473", "7.18.26473-def5678") == ""
    # hipconfig not readable: the mapped runtime under --rock-dir proves it, anything else is unverified
    assert classify(0, ok, "", rock, "py").stack.startswith("match(hipconfig not readable")
    un = classify(0, ok.replace("/opt/sdk/", "/usr/lib/"), "", rock, "py")
    assert un.status == UNSUPPORTED
    assert un.reason.startswith("stack check unverified")
    assert un.stack == "unverified"
    assert un.verdict().evidence["stack_check"] == "unverified"


def test_overhead_and_pytorch_share_the_torch_rule() -> None:
    """This sub-area's rule is the area's one PyTorch rule (_torch_env); the overhead sub-area uses it too."""
    from tests.e2e.profiler import _torch_env
    from tests.e2e.profiler.pytorch import _torch_check

    assert _torch_check.classify is _torch_env.classify
    assert _torch_check.torch_precondition is _torch_env.torch_precondition
    over = SUB.parent / "overhead" / "_util.py"
    if over.exists():
        assert "from tests.e2e.profiler._torch_env import torch_precondition" in over.read_text()


def test_driver_checked_keys_are_marked() -> None:
    line = 'PROFILER_CASE_VERDICT {"status": "PASS", "evidence": {}, "new": [], "known": [], "reported": [], '
    v = _driver.parse(line + '"checked": ["attach_rss_growth", "not_a_key"]}\n', set(ALL_KNOWN))
    assert v.checked == {"attach_rss_growth"}
    v = _driver.parse(line[:-2] + "}\n", set(ALL_KNOWN))
    assert v.checked is None  # a driver that does not say marks nothing


def test_checked_keys_and_driver_rules(monkeypatch, tmp_path) -> None:
    d = _driver_module(monkeypatch, tmp_path, "interaction_driver.py")
    ran = {("cumask", "sys"), ("threads", "kernel")}
    chk = d.checked_keys(ran, d.KNOWN_RULES)
    assert "cu_mask_dropped_queue_replacement" in chk
    assert "signal_pool_crash_pmc" not in chk  # pmc did not run
    assert "blocking_sync_waits_spin" not in chk  # blocking_sync did not run
    # every key the 350 driver can tag has a rule
    keys = {k for _ms, k in d.KNOWN.values()} | {"fork_handler_deadlock", "signal_pool_crash_pmc", "attach_new_queue"}
    keys |= set(d.ATTACH_KNOWN.values())
    assert keys <= {k for _c, _ms, k in d.KNOWN_RULES}


def test_lab_case_marks_its_keys_when_the_oracle_judged(monkeypatch) -> None:
    from tests.e2e.profiler.pytorch import _case_lab

    case = next(c for c in CASES if c.scenario == "mp05")

    class Ctx:
        def __init__(self):
            self.case = case

        def facts(self):
            return {"rocr_visible_devices": "0", "clock_gap_s": 0}

        def log(self, msg):
            pass

    monkeypatch.setattr(_case_lab, "torch_precondition", lambda ctx, mods: None)
    monkeypatch.setattr(_case_lab, "stack_note", lambda ctx, mods: "match(test)")
    ok = CHILDREN.replace(
        "exitcode=1 TORCH_PARENT child pid=6 exitcode=1  errors=2 signal_typeerror=2",
        "exitcode=0 TORCH_PARENT child pid=6 exitcode=0  errors=0 signal_typeerror=0",
    )
    monkeypatch.setattr(_case_lab, "lab_output", lambda ctx, c: (0, ok, False))
    v = _case_lab.run(Ctx())
    assert v.status == PASS
    assert v.checked == {"forkserver_workers_crash"}
    assert v.evidence["stack_check"] == "match(test)"
    monkeypatch.setattr(_case_lab, "lab_output", lambda ctx, c: (0, "LAB_INFRA_ERROR x\n", False))
    assert _case_lab.run(Ctx()).checked is None
