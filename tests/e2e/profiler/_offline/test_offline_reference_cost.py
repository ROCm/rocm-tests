# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline tests of the area's measured per-event reference cost (``_reference_cost.py``). No GPU required."""

from __future__ import annotations

import pytest

from tests.e2e.profiler import _reference_cost as rc

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]


def _loop(kind: str, ns: float, iters: int = 101000) -> str:
    return f"noise\nREFLOOP kind={kind} iters={iters} ns_per_iter={ns}\n"


def test_reference_splits_dispatch_and_call_costs():
    runs = {
        # dispatch loop: 4,000 ns per launch unprofiled, 10,000 under system trace with 2 API records per launch
        "dispatch": {
            "none": _loop("dispatch", 4000),
            "prof": _loop("dispatch", 10000),
            "records": {"kernel": 101000, "api": 202000},
        },
        # call loop: 300 ns per hipStreamQuery unprofiled, 1,300 ns traced with 1 API record each
        "call": {"none": _loop("call", 300), "prof": _loop("call", 1300), "records": {"kernel": 0, "api": 101000}},
    }
    ref = rc.compute(runs)
    assert ref.known
    assert ref.call_us == 1.0
    assert ref.dispatch_us == 4.0
    assert ref.cost_us(100, 300) == 700.0  # 100 dispatches x 4 us + 300 API records x 1 us
    # kernel trace only: no API records, all the added time is the dispatch's
    kt = rc.compute(
        {
            "dispatch": {
                "none": _loop("dispatch", 4000),
                "prof": _loop("dispatch", 7000),
                "records": {"kernel": 101000},
            },
            "call": {"none": _loop("call", 300), "prof": _loop("call", 310), "records": {"kernel": 0, "api": 0}},
        }
    )
    assert kt.call_us == 0.0
    assert kt.dispatch_us == 3.0
    assert kt.cost_us(10, 500) == 30.0


def test_reference_unknown_or_failed_loops():
    ok = {"none": _loop("call", 1), "prof": _loop("call", 2), "records": {"api": 101000}}
    r = rc.compute({"dispatch": {"none": "", "none_rc": 1, "prof": "", "records": None}, "call": ok})
    assert not r.known
    assert not r.profiled_failed
    assert "without a profiler" in r.problem
    r = rc.compute(
        {"dispatch": {"none": _loop("dispatch", 1), "prof": "Segmentation fault", "prof_rc": 139}, "call": ok}
    )
    assert not r.known
    assert r.profiled_failed
    assert "under the profiler" in r.problem
    r = rc.compute(
        {"dispatch": {"none": _loop("dispatch", 1), "prof": _loop("dispatch", 9), "records": None}, "call": ok}
    )
    assert r.profiled_failed
    assert "no readable trace" in r.problem
    # kernel trace only: the call loop launches nothing and writes no trace; that is no API cost, not a failure
    no_api = {"none": _loop("call", 300), "prof": _loop("call", 305), "records": None}
    kt = {"none": _loop("dispatch", 4000), "prof": _loop("dispatch", 7000), "records": {"kernel": 101000}}
    r = rc.compute({"dispatch": kt, "call": no_api})
    assert r.known
    assert r.call_us == 0.0
    assert r.dispatch_us == 3.0
    r = rc.compute(
        {"dispatch": {"none": _loop("dispatch", 1), "prof": _loop("dispatch", 9), "records": {"kernel": 3}}, "call": ok}
    )
    assert r.profiled_failed
    assert "kernels per launch" in r.problem
    assert r.cost_us(10) is None


def test_bench_output_and_trace_counts():
    assert rc.parse_loop("BENCH op=launch threads=1 count=20000 ns_per_op=4321.5\n") == (4321.5, 102001)
    assert rc.parse_loop("nothing") is None
    assert rc.trace_counts({"csv": {"kernel": 5}, "rocpd": {"kernel": 7, "api": 2, "unreadable": 0}}) == {
        "kernel": 7,
        "api": 2,
    }
    assert rc.trace_counts({"rocpd": {"kernel": 7, "unreadable": 1}, "csv": {"kernel": 5}}) == {"kernel": 5, "api": 0}
    assert rc.trace_counts({}) is None
    assert rc.loop_argv("call", bench="/b/api_overhead_bench", n=10) == ["/b/api_overhead_bench", "streamquery", "10"]
    assert rc.loop_argv("dispatch", python="py")[:2] == ["py", "-c"]
    with pytest.raises(ValueError, match="needs python"):
        rc.loop_argv("dispatch")


def test_judge_needs_twice_the_reference_plus_noise():
    assert rc.judge(150.0, 100.0, noise_us=20.0) == {"state": "ok", "allowed_us": 200.0}
    assert rc.judge(210.0, 100.0, noise_us=20.0)["state"] == "band"
    assert rc.judge(230.0, 100.0, noise_us=20.0)["state"] == "over"
    assert rc.judge(None, 100.0)["state"] == "unknown"
    assert rc.judge(5.0, None)["state"] == "unknown"


def test_reference_without_measurable_cost_is_not_a_zero_allowance():
    call = {"none": _loop("call", 300), "prof": _loop("call", 305), "records": {"kernel": 0, "api": 0}}
    r = rc.compute(
        {
            "dispatch": {
                "none": _loop("dispatch", 4000),
                "prof": _loop("dispatch", 3990),
                "records": {"kernel": 101000},
            },
            "call": call,
        }
    )
    assert not r.known
    assert r.unmeasurable
    assert not r.profiled_failed
    assert r.cost_us(100) is None
    assert "no measurable time per launch" in r.problem


def test_graph_replay_reference_per_kernel_node():
    call = {"none": _loop("call", 300), "prof": _loop("call", 305), "records": {"kernel": 0, "api": 0}}
    disp = {"none": _loop("dispatch", 4000), "prof": _loop("dispatch", 7000), "records": {"kernel": 101000}}
    # 64-node graph: 1,000 ns per node unprofiled, 1,800 traced; one kernel record per node
    graph = {
        "none": _loop("graph", 1000, 64 * 3140),
        "prof": _loop("graph", 1800, 64 * 3140),
        "records": {"kernel": 64 * 3140},
    }
    r = rc.compute({"dispatch": disp, "call": call, "graph": graph})
    assert r.known
    assert r.dispatch_us == 3.0
    assert r.graph_us == 0.8
    assert "0.8 us per graph kernel node" in r.text()
    lost = dict(graph, records={"kernel": 10})
    r = rc.compute({"dispatch": disp, "call": call, "graph": lost})
    assert r.profiled_failed
    assert r.graph_us is None
    flat = dict(graph, prof=_loop("graph", 1005, 64 * 3140))
    r = rc.compute({"dispatch": disp, "call": call, "graph": flat})
    assert r.unmeasurable
    assert r.graph_us is None
    assert rc.loop_argv("graph", python="py")[-3:] == ["graph", str(rc.TORCH_ITERS), str(rc.GRAPH_NODES)]
    with pytest.raises(ValueError, match="needs PyTorch"):
        rc.loop_argv("graph", bench="/b/api_overhead_bench")


def test_call_loop_below_the_noise_floor_gives_no_reference():
    """A traced call loop whose added time is within 1% of its unprofiled time would allow ~0 us per API record:
    unmeasurable, not a cost of 0."""
    kt = {"none": _loop("dispatch", 5000), "prof": _loop("dispatch", 10000), "records": {"kernel": 101000}}
    call = {"none": _loop("call", 1000), "prof": _loop("call", 1001), "records": {"kernel": 0, "api": 101000}}
    r = rc.compute({"dispatch": kt, "call": call})
    assert not r.known
    assert r.unmeasurable
    assert not r.profiled_failed
    assert "call reference loop" in r.problem
    assert r.cost_us(1, 1000) is None
    # the same added time with no API traced is no API cost (call_us 0), not unmeasurable
    r = rc.compute({"dispatch": kt, "call": dict(call, records={"kernel": 0, "api": 0})})
    assert r.known
    assert r.call_us == 0.0
