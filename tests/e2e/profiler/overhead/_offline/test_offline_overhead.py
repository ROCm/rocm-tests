# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the overhead sub-area (tests/e2e/profiler/overhead): case table, statistics, oracles of the case
modules and the node-side drivers (run on synthetic data as local subprocesses). No GPU required."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import pathlib
import re
import sqlite3
import subprocess
import sys

import pytest

from tests.common.profiler.verdict import FAIL, INCONCLUSIVE, INFRA_ERROR, PASS
from tests.e2e.profiler._constants import KNOWN_DEFECTS as AREA_KNOWN
from tests.e2e.profiler._runner import expected_known, known_key_problems
from tests.e2e.profiler._subarea import SubArea, case_module, shared_programs
from tests.e2e.profiler.overhead import _case_overhead as ovh, _util as u
from tests.e2e.profiler.overhead._cases import CASES, KNOWN_DEFECTS

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

SUB = pathlib.Path(__file__).resolve().parents[1]
DRIVERS = SUB / "drivers"


# ---------------------------------------------------------------- case table


def test_case_ids_unique_and_named():
    ids = [c.id for c in CASES]
    assert len(ids) == len(set(ids))
    for c in CASES:
        assert c.id.startswith("rpo_"), c.id
        assert c.id.split("_")[1].isdigit(), c.id
        assert c.description
        assert c.stall > 0


def test_case_modules_exist():
    sub = SubArea.here(str(SUB / "conftest.py"), known_defects=KNOWN_DEFECTS, stage=("drivers",))
    for c in CASES:
        mod = case_module(c, sub)
        assert callable(getattr(mod, "run", None)), c.module


def test_programs_exist_in_shared_build():
    have = shared_programs()
    for c in CASES:
        for p in (*c.binaries, *c.optional):
            assert p in have, f"{c.id}: {p} not in src/CMakeLists.txt"


def test_known_keys_do_not_clash():
    for k, v in KNOWN_DEFECTS.items():
        assert k not in AREA_KNOWN or AREA_KNOWN[k] == v


def test_known_keys_used_by_modules_are_defined():
    known = {**AREA_KNOWN, **KNOWN_DEFECTS}
    for c in CASES:
        for key in getattr(importlib.import_module(f"tests.e2e.profiler.overhead.{c.module}"), "KNOWN_KEYS", ()):
            assert key in known, f"{c.module}: {key}"


def test_expected_known_keys_come_from_each_case_module():
    sub = SubArea.here(str(SUB / "conftest.py"), known_defects=KNOWN_DEFECTS, stage=("drivers",))

    def module_of(c):
        return case_module(c, sub)

    assert known_key_problems(CASES, module_of, sub.known(), sub.conditional()) == []
    exp = {c.id: expected_known(c, module_of(c), sub.known(), sub.conditional()) for c in CASES}
    # the torch.profiler cases tag only the clock-gap defect, which needs a host suspended since boot
    assert {k: v for k, v in exp.items() if v} == {"rpo_76_resnet_ddp_loaders": ("forkserver_workers_crash",)}


# ---------------------------------------------------------------- statistics


def test_med_takes_lower_middle_of_even_counts():
    assert u.med([3, 1, 2]) == 2
    assert u.med([4, 1, 3, 2]) == 2
    assert u.med([5.0, 7.0]) == 5.0
    assert u.med([]) is None
    assert u.med(["", "x", "2.5"]) == 2.5


def test_spread_and_percentages():
    assert u.spread_pct([100, 110, 105]) == 10.0
    assert u.spread_pct([]) == 0.0
    assert u.pct_slower(10.0, 10.5) == 5.0
    assert u.pct_fewer(100.0, 95.0) == 5.26
    assert u.pct_slower(None, 1.0) is None
    assert u.pct_fewer(1.0, 0) is None
    assert u.round2(5.004, 1) == 5.0


def test_field_parsing():
    line = "HPC app=stencil step_ms=0.71 check=abc step_ms=0.72"
    assert u.field(line, "step_ms") == "0.72"
    assert u.field(line, "app") == "stencil"
    assert u.field("xstep_ms=1", "step_ms") == ""
    assert u.field(None, "k") == ""
    assert u.first_line("a\nHPC x=1\nHPC x=2", "HPC") == "HPC x=1"


# ---------------------------------------------------------------- 01-09, 30: run_overhead.py summary


def test_split_args():
    wl, modes, extra = ovh.split_args(("launch_bound", "--modes", "baseline", "kernel", "--env", "A=1"))
    assert (wl, modes, extra) == ("launch_bound", ["baseline", "kernel"], ["--env", "A=1"])
    wl, modes, extra = ovh.split_args(("gemm",))
    assert modes == list(ovh.DEFAULT_MODES)
    assert extra == []


def test_unsupported_modes():
    prof = {"counters": ["SQ_WAVES"], "pcs_methods": []}
    assert ovh.unsupported_modes(["baseline", "pmc", "pc_sampling"], prof) == ["pmc", "pc_sampling"]
    assert ovh.unsupported_modes(["baseline", "pmc"], {"counters": []}) == []  # unknown list: run all
    prof = {"counters": ["SQ_WAVES", "GRBM_COUNT"], "pcs_methods": ["host_trap"]}
    assert ovh.unsupported_modes(["pmc", "pc_sampling"], prof) == []


def _summary(**modes):
    return {
        "meta": {"rocprofv3_version": "rocprofv3 version: 1.4.2 | x"},
        "workloads": [
            {
                "workload": "w",
                "baseline": {"host_median_s": 0.01},
                "modes": {
                    m: {"verdict": v, "iteration_time": {"overhead_pct": p, "ci_pct": [p - 1, p + 1]}, "problems": pr}
                    for m, (v, p, pr) in modes.items()
                },
            }
        ],
    }


def test_judge_summary_outcomes():
    v = ovh.judge(_summary(sdk_idle=("PASS", 0.1, []), kernel=("REPORT_ONLY", 60.0, [])), ["baseline"], [])
    assert v.status == PASS
    assert any("kernel" in r for r in v.reported)
    assert v.metrics["kernel_overhead_pct"] == 60.0
    assert v.metrics["kernel_ci_high_pct"] == 61.0
    v = ovh.judge(_summary(sdk_idle=("INCONCLUSIVE", 1.9, [])), ["baseline", "sdk_idle"], [])
    assert v.status == INCONCLUSIVE
    v = ovh.judge(
        _summary(
            sdk_idle=("INCONCLUSIVE", 1.9, []), kernel=("FAIL", 2.0, ["kernel tracing enabled but no kernel records"])
        ),
        ["baseline"],
        [],
    )
    assert v.status == FAIL
    assert v.findings[0].where == "kernel"
    assert not v.findings[0].known
    assert "no_kernel" in v.findings[0].detail.replace("kernel_tracing_enabled_but_no_kernel", "no_kernel")
    v = ovh.judge({"workloads": [{"error": "only 1 usable baseline runs"}]}, ["baseline"], [])
    assert v.status == INFRA_ERROR
    v = ovh.judge({"workloads": [{"modes": {}}]}, ["baseline", "kernel"], [])
    assert v.status == INFRA_ERROR
    v = ovh.judge(_summary(kernel=("WEIRD", 1.0, [])), ["baseline", "kernel"], [])
    assert v.status == INFRA_ERROR
    v = ovh.judge(_summary(), ["baseline"], ["pmc"])
    assert v.status == PASS
    assert "pmc" in v.reported[-1]


def _run_record(mode, rnd, host, problems=(), kernels=None, cpu=1.0):
    rec = {
        "workload": "gemm",
        "mode": mode,
        "round": rnd,
        "exit_code": 0,
        "timed_out": False,
        "wall_s": 10.0,
        "peak_rss_kb": 1000,
        "user_s": cpu,
        "sys_s": 0.1,
        "cmd": [],
        "problems": list(problems),
        "result": {
            "host_median_s": host,
            "gpu_median_s": host,
            "units_per_iter": 1,
            "unit": "gemm",
            "setup_s": 1.0,
            "warmup_s": 0.1,
            "measure_s": 0.5,
            "correct": True,
            "correctness_error": None,
            "extra": {},
            "env": {},
        },
    }
    if kernels is not None:
        rec["trace"] = {"kernels_total": kernels + 10, "marker_window_found": True, "kernels_in_window": kernels}
    return rec


def test_run_overhead_from_runs(tmp_path):
    """The measurement driver's statistics on synthetic runs: kernel +0.2% PASS at 5%, sys +30% FAIL at 15%, a mode
    with a problem in every run FAIL, sdk_idle 1% gate."""
    runs = []
    for r in range(5):
        runs.append(_run_record("baseline", r, 0.0100 + r * 1e-6))
        runs.append(_run_record("kernel", r, 0.01002 + r * 1e-6))
        runs.append(_run_record("sys", r, 0.0130 + r * 1e-6))
        runs.append(_run_record("sdk_idle", r, 0.0100 + r * 1e-6, ["kernel tracing enabled but no kernel records"]))
    f = tmp_path / "runs.jsonl"
    f.write_text("".join(json.dumps(x) + "\n" for x in runs))
    r = subprocess.run(
        [sys.executable, str(DRIVERS / "run_overhead.py"), "--from-runs", str(f)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 1, r.stderr
    data = json.loads((tmp_path / "summary.json").read_text())
    modes = data["workloads"][0]["modes"]
    assert modes["kernel"]["verdict"] == "PASS"
    assert modes["sys"]["verdict"] == "FAIL"
    assert round(modes["sys"]["iteration_time"]["overhead_pct"]) == 30
    assert modes["sdk_idle"]["verdict"] == "FAIL"
    v = ovh.judge(data, ["baseline", "kernel", "sys", "sdk_idle"], [])
    assert v.status == FAIL
    assert {x.where for x in v.findings} == {"sys", "sdk_idle"}
    # findings say what failed: the time (sys) or the records (sdk_idle's problem)
    assert {x.where: x.check for x in v.findings} == {"sys": "overhead", "sdk_idle": "trace_incomplete"}


def test_run_overhead_kernel_loss_for_every_workload_and_cpu_time(tmp_path):
    """gemm (unit TFLOP, not kernels): a kernel-tracing mode with fewer kernels per measured iteration than the mode
    with the most lost records and FAILs; CPU seconds are aggregated per mode."""
    runs = []
    for r in range(5):
        runs.append(_run_record("baseline", r, 0.0100 + r * 1e-6, cpu=1.0))
        runs.append(_run_record("kernel", r, 0.01002 + r * 1e-6, kernels=500, cpu=2.0))
        runs.append(_run_record("sys_inline", r, 0.01003 + r * 1e-6, kernels=450, cpu=3.0))
    f = tmp_path / "runs.jsonl"
    f.write_text("".join(json.dumps(x) + "\n" for x in runs))
    r = subprocess.run(
        [sys.executable, str(DRIVERS / "run_overhead.py"), "--from-runs", str(f)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    data = json.loads((tmp_path / "summary.json").read_text())
    wl = data["workloads"][0]
    assert wl["modes"]["kernel"]["verdict"] == "PASS"
    assert wl["modes"]["sys_inline"]["verdict"] == "FAIL", r.stdout
    assert wl["modes"]["sys_inline"]["problems"][0].startswith("kernel records lost: 9.0 per iteration")
    assert wl["baseline"]["cpu_s"] == 1.1
    assert round(wl["modes"]["kernel"]["cpu_overhead_pct"]) == 91
    v = ovh.judge(data, ["baseline", "kernel", "sys_inline"], [])
    assert v.findings[0].check == "trace_incomplete"
    assert round(v.metrics["kernel_cpu_overhead_pct"]) == 91
    assert "CPU overhead" in (tmp_path / "summary.md").read_text()


def test_overhead_queue_path_and_repeats():
    """A mode measured on another queue path than it names is a reported line; the mode cases run at least 3 runs."""
    d = _summary(kernel=("PASS", 1.0, []))
    d["workloads"][0]["modes"]["kernel"].update(
        queue_path_as_expected=False, queue_path_expected="inline", queue_path_observed=["legacy"]
    )
    v = ovh.judge(d, ["baseline", "kernel"], [])
    assert v.status == PASS
    assert v.reported == [
        "kernel: ran on the legacy queue path, the mode's default is inline (an --env setting of the case or the "
        "environment can change it)"
    ]
    assert ovh.MIN_REPEATS == 3
    assert "max(MIN_REPEATS, repeats(5))" in inspect.getsource(ovh.run)
    assert ovh.finding("x", ["exit code 134"], "e").check == "run_failed"


def test_run_overhead_lists_modes():
    r = subprocess.run(
        [sys.executable, str(DRIVERS / "run_overhead.py"), "--list"], capture_output=True, text=True, timeout=120
    )
    assert r.returncode == 0
    assert "sdk_idle" in r.stdout
    assert "launch_bound" in r.stdout


# ---------------------------------------------------------------- records.py


def _records(*args) -> dict:
    r = subprocess.run(
        [sys.executable, str(DRIVERS / "records.py"), *args], capture_output=True, text=True, timeout=120
    )
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_records_csv_rocpd_and_ranks(tmp_path):
    for pid, n in (("101", 3), ("102", 0)):
        d = tmp_path / "t" / pid
        d.mkdir(parents=True)
        rows = "".join(f"{pid},k_{i},{100 + i},{200 + 2 * i}\n" for i in range(n))
        (d / "run_kernel_trace.csv").write_text("Process_Id,Kernel_Name,Start_Timestamp,End_Timestamp\n" + rows)
    db = sqlite3.connect(tmp_path / "t" / "x_results.db")
    db.execute("create table kernels (name text)")
    db.executemany("insert into kernels values (?)", [("a",), ("b",)])
    db.commit()
    db.close()
    c = _records("counts", str(tmp_path / "t"))
    assert c["csv"]["kernel"] == 3
    assert c["rocpd"]["kernel"] == 2
    assert _records("trace_kernels", str(tmp_path / "t"))["kernels"] == 5
    rk = _records("ranks_with_kernels", str(tmp_path / "t"))
    assert rk["ranks"] == 1
    assert rk["per_pid"] == {"101": 3}
    dur = _records("durations", str(tmp_path / "t" / "101"), "k_")
    assert dur["n"] == 3
    assert dur["median_ms"] == pytest.approx(101e-6)


def test_records_torch_traces_and_counters(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps({"traceEvents": [{"cat": "kernel"}, {"cat": "cpu_op"}]}))
    (tmp_path / "b.json").write_text(json.dumps({"traceEvents": []}))
    (tmp_path / "c.json").write_text("{trunc")
    t = _records("torch_traces", str(tmp_path))
    assert t == {"files": 3, "files_with_kernels": 1, "kernels": 1, "bytes": t["bytes"], "unreadable": 1}
    (tmp_path / "run_counter_collection.csv").write_text("h\n1\n2\n")
    assert _records("counter_rows", str(tmp_path))["rows"] == 2


# ---------------------------------------------------------------- 31, 32, 66, 67, 68 oracles


def test_31_tprof_vs_rocprofv3():
    from tests.e2e.profiler.overhead import _case_tprof_vs_rocprofv3 as m

    assert m.tprof('x\nTPROF {"median_ms": 5.0, "gpu_events": 0}') == (5.0, 0)
    assert m.tprof('TPROF {"median_ms": 5.0}') == (5.0, "-")
    assert m.tprof("nothing") == (None, None)
    assert m.judge(None, 1, 1, 1, 1, 0.0).status == INFRA_ERROR
    assert m.judge(5.0, 5.5, 0, 5.2, 100, 0.0).status == PASS  # no clock gap: measurement only
    v = m.judge(5.0, 5.5, 0, 5.2, 100, 30.0)
    assert v.status == FAIL
    assert v.findings[0].known == "kineto_clock_gap"
    assert m.judge(5.0, 5.5, "-", 5.2, 100, 30.0).status == PASS
    assert m.judge(5.0, None, None, 5.2, 100, 30.0).status == FAIL


def _refs(kernel: float = 3.0, sys_: float = 12.0, call: float = 0.0) -> dict:
    """Measured references (the area's _reference_cost) of the kernel- and system-trace modes, in us."""
    from tests.e2e.profiler._reference_cost import Reference

    return {"kernel": Reference(dispatch_us=kernel, call_us=0.0), "sys": Reference(dispatch_us=sys_, call_us=call)}


# ---------------------------------------------------------------- 47, 48, 53, 54, 76, 77, 83 oracles


def _tprof_jobs(none_post="10", tprof=None, rc=0) -> list[dict]:
    def line(pre, win, post, events):
        return (
            f"DDP world=8 step_median_ms_max_rank={post} loss=1.5 tprof_gpu_events_min={events} pre_ms_max_rank={pre} "
            f"win_ms_max_rank={win} post_ms_max_rank={post}"
        )

    t = tprof or ("10", "13", "10", "500")
    return [
        {"mode": "none", "round": 1, "rc": 0, "line": line("10", "10", none_post, "-1")},
        {"mode": "none", "round": 2, "rc": 0, "line": line("10", "10", "10", "-1")},
        {"mode": "tprof", "round": 1, "rc": rc, "line": line(*t) if rc == 0 else ""},
        {"mode": "tprof", "round": 2, "rc": 0, "line": line(*t)},
    ]


def test_queue_path_rule_items():
    from tests.e2e.profiler.overhead import _util as u

    for x in (
        "kernel_inline",
        "graphs_kernel_inline",
        "kernel_inline_server_did_not_start",
        "kernel_inline_B64_itl_9pct",
        "kernel_inline_errors=3",
        "kernel_inline: no records",
    ):
        assert u.qi_inline_item(x), x
    for x in ("kernel", "kernel_errors=3", "inlined_kernel", "torch_traces_with_kernels_7_of_8", "kernel_itl_8.0pct"):
        assert not u.qi_inline_item(x), x
    items = ["kernel_itl_7.35pct", "kernel_inline_server_did_not_start"]
    assert u.qi_reported(items, "unset") == (items, [])
    assert u.qi_reported(items, "1") == (items, [])
    judged, rep = u.qi_reported(items, "0")
    assert judged == ["kernel_itl_7.35pct"]
    assert rep[0].startswith("kernel_inline_server_did_not_start: inline path")


def test_trace_and_order_helpers():
    from tests.e2e.profiler.overhead import _util as uu

    assert uu.kernel_loss({"a": 100, "b": 99, "c": 0}) == ["c_no_kernel_records"]
    assert uu.kernel_loss({"a": 100, "b": 97}) == ["b_kernel_records_lost_97_of_100"]
    assert uu.kernel_loss({"a": None}) == ["a_no_kernel_records"]
    # ranks of one job: one rank launching a few kernels more (2,524 vs 2,460) is no loss, a rank short of the median is
    ranks = {"r0": 2524, **{f"r{i}": 2460 for i in range(1, 8)}}
    assert uu.kernel_loss(ranks) == []
    assert uu.kernel_loss({**ranks, "r5": 2000}) == ["r5_kernel_records_lost_2000_of_2460"]
    assert uu.rank_counts({"10": 5, "11": 0, "12": 7}, 2) == {"12": 7, "10": 5}
    assert uu.rank_counts({"10": 5}, 3) == {"10": 5, "missing_rank_1": 0, "missing_rank_2": 0}
    a = uu.job_order(("none", "kernel", "sys", "none2"), "1")
    assert sorted(a) == sorted(("none", "kernel", "sys", "none2"))
    assert a == uu.job_order(("none", "kernel", "sys", "none2"), "1")  # seeded
    orders = {tuple(uu.job_order(("none", "kernel", "sys", "none2"), str(r))) for r in range(8)}
    assert len(orders) > 1
    assert any(o[0] != "none" for o in orders)
    assert uu.span_of("x measure_boot_ns=100:250 y") == (100, 250)
    assert uu.span_of("x measure_boot_ns=0:0") is None
    assert uu.phases("startup_s=4.5 run_s=60.0", 65.0) == {"startup_s": 4.5, "finalize_s": 5.0}
    assert uu.phases("", 65.0) == {"startup_s": None, "finalize_s": None}
    ev, lines = uu.phase_report(
        [
            {"mode": "none", "startup_s": 4.0, "finalize_s": 1.0},
            {"mode": "kernel", "startup_s": 5.0, "finalize_s": 3.0},
        ],
        ("none", "kernel"),
    )
    assert ev["kernel_finalize_s"] == 3.0
    assert lines[0].startswith("kernel: start-up 5.0 s (+1.0 s), finalization 3.0 s (+2.0 s)")


def test_records_rank_window(tmp_path):
    """records.py rank_window: kernel and API records inside the driver's timed span, per rank directory."""
    d = tmp_path / "0"
    d.mkdir()
    (d / "run_kernel_trace.csv").write_text("Kernel_Name,Start_Timestamp\nk,50\nk,150\nk,200\nk,400\n")
    (d / "run_hip_api_trace.csv").write_text("Function,Start_Timestamp\nf,120\nf,500\n")
    r = subprocess.run(
        [sys.executable, str(DRIVERS / "records.py"), "rank_window", str(tmp_path), "100", "300"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert json.loads(r.stdout)["per_dir"]["0"] == {"kernel": 2, "api": 1, "kernel_all": 4}


def test_stepclock_fields():
    sys.path.insert(0, str(DRIVERS))
    try:
        import stepclock
    finally:
        sys.path.remove(str(DRIVERS))
    sp = stepclock.Span()
    sp.begin()
    sp.end()
    f = stepclock.fields(sp, [1.0, 2.5])
    assert re.match(r"measure_boot_ns=\d+:\d+ startup_s=[0-9.]+ run_s=[0-9.]+ steps_ms=1.000,2.500$", f)


def test_records_rank_kernels(tmp_path):
    for rank, n in (("0", 3), ("1", 2)):
        d = tmp_path / rank
        d.mkdir()
        (d / "run_kernel_trace.csv").write_text("Kernel_Name\n" + "k\n" * n)
    db = tmp_path / "2" / "run_results.db"
    db.parent.mkdir()
    c = sqlite3.connect(db)
    c.execute("create table kernels (id int)")
    c.executemany("insert into kernels values (?)", [(i,) for i in range(4)])
    c.commit()
    c.close()
    out = subprocess.run(
        [sys.executable, str(DRIVERS / "records.py"), "rank_kernels", str(tmp_path)], capture_output=True, text=True
    )
    assert json.loads(out.stdout) == {"per_dir": {"0": 3, "1": 2, "2": 4}, "unreadable": 0}


# ---------------------------------------------------------------- 69, 74, 87, 88, 90, 91, 92: MPI helpers and oracles


def test_74_ensemble_parsers():
    from tests.e2e.profiler.overhead import _case_ensemble_output_locations as m

    logs = [
        "W simple_timer.hpp:1] [rocprofv3] tool initialization ::     0.25 sec\n"
        "W simple_timer.hpp:1] [rocprofv3] output generation ::     1.5 sec",
        "W simple_timer.hpp:1] [rocprofv3] tool initialization ::     0.75 sec",
    ]
    t = m.max_timers(logs)
    assert t["tool initialization"] == 0.75
    assert t["output generation"] == 1.5
    assert t["tool finalization"] is None
    table = (
        "% time     seconds  usecs/call     calls    errors syscall\n"
        " 90.0  0.1  10  292  0 fsync\n100.0 0.2 1 37000 50 total"
    )
    assert m.strace_counts(table) == ("37000", "292")
    assert m.hipfail("x\nHIPFAIL step=launch error=hipErrorX\n") == "HIPFAIL_step=launch_error=hipErrorX"


def test_inputs_are_generated():
    from tests.e2e.profiler.overhead import _inputs

    deck = _inputs.lammps_lj()
    assert "pair_style   lj/cut 2.5" in deck
    assert "run          ${steps}" in deck
    assert "amr.n_cell = 256 256 512" in _inputs.warpx_plasma()


def test_rank_exec_and_ensemble(tmp_path):
    env = {"PATH": "/usr/bin:/bin", "OMPI_COMM_WORLD_LOCAL_RANK": "1", "OMPI_COMM_WORLD_RANK": "0"}
    r = subprocess.run(
        [sys.executable, str(DRIVERS / "rank_exec.py"), "--gpus", "4,5", "--rank0", '["env", "RANK0=1"]', "--", "env"],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )
    assert "ROCR_VISIBLE_DEVICES=5" in r.stdout
    assert "RANK0=1" in r.stdout
    r = subprocess.run(
        [
            sys.executable,
            str(DRIVERS / "ensemble.py"),
            str(tmp_path / "e"),
            "0,1",
            "60",
            "--",
            "sh",
            "-c",
            "echo {job} $ROCR_VISIBLE_DEVICES",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    res = json.loads(r.stdout.strip().splitlines()[-1])
    assert set(res["rc"].values()) == {0}
    assert (tmp_path / "e_1.log").read_text().strip() == "job1 1"


def test_hpl_patch(tmp_path):
    src = tmp_path / "run_rochpl"
    src.write_text("rochpl_bin=/x\n${rochpl_bin} --version\n${numa_bind} ${rochpl_bin} ${rochpl_args}\n")
    dst = tmp_path / "copy"
    r = subprocess.run(
        [sys.executable, str(DRIVERS / "hpl_tools.py"), "patch", str(src), str(dst)], capture_output=True, text=True
    )
    assert json.loads(r.stdout)["patched"]
    assert "${numa_bind} ${PROFILER_TEST_PROF_PREFIX:-} ${rochpl_bin} ${rochpl_args}" in dst.read_text()
    assert "${rochpl_bin} --version" in dst.read_text()


# ---------------------------------------------------------------- 75, 79: serving session driver and oracles


def test_vllm_session_driver(tmp_path):
    """Servers start in their own sessions, steps run after /health answers, SIGINT then SIGKILL stops them."""
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    (tmp_path / "health").write_text("ok")
    spec = {
        "servers": [
            {
                "argv": [sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1", "-d", str(tmp_path)],
                "env": {},
                "unset": [],
                "log": str(tmp_path / "srv.log"),
                "port": port,
            }
        ],
        "start_timeout": 60,
        "steps": [
            {"tag": "load", "run": ["sh", "-c", "echo x; echo LOAD requests=3 errors=0"], "timeout": 30},
            {"tag": "post", "post": f"http://127.0.0.1:{port}/start_profile"},
        ],
        "stop_timeout": 5,
    }
    r = subprocess.run(
        [sys.executable, str(DRIVERS / "vllm_session.py"), "--spec", json.dumps(spec)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    res = json.loads(r.stdout.strip().splitlines()[-1])
    assert res["started"]
    assert res["steps"]["load"]["load"] == "LOAD requests=3 errors=0"
    assert res["steps"]["post"]["http"] == 501
    assert res["left"] == []


def test_vllm_session_stops_workers_that_left_the_session(tmp_path):
    """A worker that starts its own session (as vLLM's engine processes can) is still the server's: the driver follows
    the process tree and stops it, instead of leaving it to hold the next session's GPUs."""
    import socket
    import time

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    (tmp_path / "health").write_text("ok")
    pidf = tmp_path / "worker.pid"
    srv = (
        f"setsid sleep 300 & echo $! > {pidf}; "
        f"exec {sys.executable} -m http.server {port} --bind 127.0.0.1 -d {tmp_path}"
    )
    spec = {
        "servers": [{"argv": ["sh", "-c", srv], "env": {}, "unset": [], "log": str(tmp_path / "s.log"), "port": port}],
        "start_timeout": 60,
        "steps": [],
        "stop_timeout": 3,
    }
    r = subprocess.run(
        [sys.executable, str(DRIVERS / "vllm_session.py"), "--spec", json.dumps(spec)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    res = json.loads(r.stdout.strip().splitlines()[-1])
    assert res["started"], r.stdout
    assert res["left"] == []
    time.sleep(0.5)
    pid = int(pidf.read_text())
    assert not pathlib.Path(f"/proc/{pid}").exists() or "Z" in pathlib.Path(f"/proc/{pid}/stat").read_text().split()[2]


# ---------------------------------------------------------------- 96: Caliper report reader and oracle


def test_app_library_path_keeps_the_node_path_behind_rock_lib():
    from types import SimpleNamespace

    from framework.common.helpers import ExecutionResult

    class Exec:
        def run(self, cmd, timeout=60):
            return ExecutionResult(exit_code=0, stdout="/img/lib:/r/lib:/img/sysdeps\n", stderr="")

    node = SimpleNamespace(
        executor=Exec(), rock_dir="/r", base_env={"LD_LIBRARY_PATH": "/r/lib:/r/lib/llvm/lib:/img/lib"}
    )
    assert u.app_library_path(SimpleNamespace(node=node)) == "/r/lib:/img/lib:/img/sysdeps"
    assert node.base_env["LD_LIBRARY_PATH"] == "/r/lib:/img/lib:/img/sysdeps"


def _driver(name: str):
    spec = importlib.util.spec_from_file_location(f"overhead_{name}", DRIVERS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_topology_readers_skip_gpu_nodes_the_container_cannot_read(monkeypatch, tmp_path, capsys):
    for n, simd in ((0, 0), (1, 1216), (2, 1216)):
        (tmp_path / str(n) / "mem_banks" / "0").mkdir(parents=True)
        (tmp_path / str(n) / "properties").write_text(f"simd_count {simd}\nlocation_id {n * 8}\ndomain 0\n")
        (tmp_path / str(n) / "gpu_id").write_text(f"{100 + n}\n")
    real = pathlib.Path.read_text

    def read_text(self, *a, **kw):
        if tmp_path / "1" in self.parents:
            raise PermissionError(1, "Operation not permitted", str(self))
        return real(self, *a, **kw)

    monkeypatch.setattr(pathlib.Path, "read_text", read_text)
    busy = _driver("gpu_busy")
    monkeypatch.setattr(busy, "TOPO", tmp_path)
    assert busy.gpu_ids() == [102]  # ROCr GPU 0 of this container is KFD node 2
    topo = _driver("node_topo")
    monkeypatch.setattr(topo, "TOPO", tmp_path)
    topo.main()
    gpus = json.loads(capsys.readouterr().out)["gpus"]
    assert [(g["index"], g["gpu_id"]) for g in gpus] == [(0, "102")]


def test_67_trace_loss_and_order():
    from tests.e2e.profiler.overhead import _case_hpc_solvers as m

    sj = []
    for app, b, k, sy, n in (("cg", 100.0, 99.0, 80.0, 1407), ("streams", 3.0, 2.9, 2.0, 36)):
        for j in _rj({"none": b, "kernel": k, "sys": sy}, rounds=5, key="value", noise=0.001):
            sj.append(dict(j, app=app, check="ok", kernels=None if j["mode"] == "none" else n))
    assert m.judge(sj).status == PASS
    lost = [dict(j, kernels=900) if (j["app"], j["mode"], j["round"]) == ("cg", "sys", 1) else j for j in sj]
    assert m.judge(lost).findings[0].detail == "sys_run1_kernel_records_lost_900_of_1407"
    none = [dict(j, kernels=0) if (j["app"], j["mode"], j["round"]) == ("streams", "kernel", 1) else j for j in sj]
    assert m.judge(none).status == FAIL
    src = inspect.getsource(m.run)
    assert "run_rounds(" in src
    assert 'warmup=("none",)' in src


def test_application_cases_read_their_traces_and_interleave():
    """47, 68, 76, 32 read the trace inside the timed steps before they remove it; 79 fails a session with leftovers
    and checks idle GPUs before each one; 54 records exit codes."""
    from tests.e2e.profiler.overhead import (
        _case_ddp_overhead,
        _case_hf_models,
        _case_resnet_ddp_loaders,
        _case_torch_compile_training,
        _case_vllm_serving,
        _case_vllm_tp8_serving,
    )

    for mod in (_case_ddp_overhead, _case_hf_models, _case_resnet_ddp_loaders, _case_torch_compile_training):
        src = inspect.getsource(mod.run)
        assert "window_records(ctx" in src, mod.__name__
        assert src.index("window_records(ctx") < src.rindex("ctx.rm("), mod.__name__
        assert "kernel_loss(" in inspect.getsource(mod.judge), mod.__name__
    src = inspect.getsource(_case_vllm_tp8_serving)
    assert 'res.get("left")' in src
    assert "busy_pids(ctx, 60)" in src
    jobs = []
    for g in _case_vllm_serving.GRAPHS:
        for j in _rj({"none": 100.0, "kernel": 99.0}, key="tps", noise=0.001):
            jobs.append(dict(j, graphs=g, kernels=None if j["mode"] == "none" else 5))
    jobs.append({"graphs": "graphs", "mode": "kernel", "round": 4, "rc": 134, "tps": "", "kernels": 5})
    v = _case_vllm_serving.judge(jobs, {}, "unset")
    assert v.status == FAIL
    assert v.findings[0].check == "run_failed"


def test_84_rank_asymmetry_is_no_loss():
    """84's ranks launch different kernel counts (a fixed step per rank, the last of eight 4.6% below the median,
    measured): 10% of the median."""
    from tests.e2e.profiler.overhead import _case_long_context_cp as m, _util as uu

    assert m.CP_LOSS_TOL == 0.10
    assert 'kernel_loss(rank_counts(x["per_rank"], n), CP_LOSS_TOL)' in inspect.getsource(m.judge)
    measured = {f"r{i}": n for i, n in enumerate((26594, 26162, 25954, 25634, 25282, 24978, 24642, 24322))}
    assert uu.kernel_loss(measured, m.CP_LOSS_TOL) == []
    assert uu.kernel_loss({**measured, "r3": 20000}, m.CP_LOSS_TOL) == ["r3_kernel_records_lost_20000_of_25130"]


def test_torch_check_uses_the_area_rule(monkeypatch):
    """torch_check is the area's one PyTorch rule (_torch_env.torch_precondition) with the case's extra import."""
    seen = []
    monkeypatch.setattr(u, "app_library_path", lambda ctx: "")
    monkeypatch.setattr(u, "torch_precondition", lambda ctx, mods, extra, what: seen.append((mods, extra, what)))
    assert u.torch_check(object(), "import transformers", "transformers") is None
    assert seen == [(("torch",), "import transformers", "transformers")]
    assert "from tests.e2e.profiler._torch_env import torch_precondition" in inspect.getsource(u)


# ---------------------------------------------------------------- the area's rounds (_rounds) in the overhead cases


def _rj(values: dict, rounds: int = 3, key: str = "v", noise: float = 0.0, **extra) -> list[dict]:
    """Jobs {"mode", "round", "rc": 0, key: value} from {mode: value or [value per round]}; with *noise* the unprofiled
    jobs move by +-noise (relative) per round and the profiled ones the other way (the intervals get a width)."""
    out = []
    for r in range(1, rounds + 1):
        for m, v in values.items():
            x = v[r - 1] if isinstance(v, (list, tuple)) else v
            if isinstance(x, (int, float)):
                x = round(x * (1 + noise * (r % 3 - 1) * (1 if m.startswith("none") else -1)), 6)
            out.append({"mode": m, "round": r, "rc": 0, key: x, **extra})
    return out


def test_rounds_in_the_application_cases():
    """Every converted case runs at least 3 rounds through _rounds.run_rounds (warm-up, seeded order, extra rounds)."""
    from tests.e2e.profiler.overhead import (
        _case_ddp_overhead,
        _case_hf_models,
        _case_hpc_fft_mpi,
        _case_hpc_miniapps,
        _case_hpc_solvers,
        _case_laghos_caliper,
        _case_llm_fsdp,
        _case_long_context_cp,
        _case_moe_expert_parallel,
        _case_resnet_ddp_loaders,
        _case_torch_compile_training,
        _case_tprof_every_rank,
        _case_vllm_prefill,
        _case_vllm_replicas,
        _case_vllm_serving,
        _case_vllm_tp8_serving,
        _mpi,
    )

    for mod in (
        _case_ddp_overhead,
        _case_hf_models,
        _case_hpc_fft_mpi,
        _case_hpc_miniapps,
        _case_hpc_solvers,
        _case_laghos_caliper,
        _case_llm_fsdp,
        _case_long_context_cp,
        _case_moe_expert_parallel,
        _case_resnet_ddp_loaders,
        _case_torch_compile_training,
        _case_tprof_every_rank,
        _case_vllm_prefill,
        _case_vllm_replicas,
        _case_vllm_serving,
        _case_vllm_tp8_serving,
        _mpi,
    ):
        src = inspect.getsource(mod)
        assert "run_rounds(" in src, mod.__name__
        for old in ("band_eval", "win_eval", "two_base"):
            assert old not in src, (mod.__name__, old)
    for name in ("_case_hpcg_ranks", "_case_hpl_node", "_case_lammps_kokkos", "_case_warpx_ranks"):
        src = inspect.getsource(importlib.import_module(f"tests.e2e.profiler.overhead.{name}"))
        assert "hpc_rounds(" in src, name
        assert "fom_judge(" in src, name
    assert "hpc_rounds(" in inspect.getsource(
        importlib.import_module("tests.e2e.profiler.overhead._case_openmp_offload_tools")
    )


def test_32_torch_compile_training():
    """Launch-bound step: FAIL when the added step time's interval lies above twice the reference measured in the same
    session; the 5%/15% tier limits are reported; records counted in the timed steps."""
    from tests.e2e.profiler._reference_cost import Reference
    from tests.e2e.profiler.overhead import _case_torch_compile_training as m

    def jobs(kern="10.4", sys_="11.1", none=(10.0, 10.05, 9.95), krec=4000, arec=0):
        out = []
        for r in range(1, 4):
            for mode, t in (("none", none[r - 1]), ("kernel", kern), ("sys", sys_)):
                out.append(
                    {
                        "mode": mode,
                        "round": r,
                        "rc": 0,
                        "step": str(t),
                        "steps": "",
                        "kernels": None if mode == "none" else krec,
                        "api": None if mode == "none" else arec,
                    }
                )
        return out

    refs = _refs()  # 100 kernels per timed step (4,000 over 40)
    assert m.judge(jobs(), refs).status == PASS
    v = m.judge(jobs(kern="10.55", none=(10.0, 10.0, 10.0)), refs)  # +5.5%: 5.5 us per dispatch, within 2x 3 us
    assert v.status == PASS
    assert any(x.startswith("kernel: 5.5% ") for x in v.reported)
    v = m.judge(jobs(kern="11"), refs)  # 10 us per dispatch: lower end above 2x 3 us
    assert v.status == FAIL
    assert v.findings[0].where == "kernel_dispatch_cost"
    wide = jobs(kern="10.6", none=(9.0, 11.0, 10.0))
    assert m.judge(wide, refs).status == INCONCLUSIVE
    assert m.judge(wide, refs).evidence["ci_straddles"]
    # API records: system trace 2 us per dispatch + 400 API records per step x 1 us = 600 us, allowed 1.2 ms
    assert m.judge(jobs(sys_="11.0", arec=16000), _refs(sys_=2.0, call=1.0)).status == PASS
    assert m.judge(jobs(sys_="11.5", arec=16000), _refs(sys_=2.0, call=1.0)).status == FAIL
    assert m.judge(jobs(), {**refs, "sys": Reference(problem="failed without a profiler")}).status == INFRA_ERROR
    v = m.judge(jobs(), {**refs, "sys": Reference(problem="crashed", profiled_failed=True)})
    assert v.findings[0].check == "reference_loop_failed_under_the_profiler"
    assert m.judge([j for j in jobs() if j["mode"] != "none" or j["round"] == 1], refs).status == INFRA_ERROR
    lost = jobs()
    lost[4]["kernels"] = 3000
    assert m.judge(lost, refs).findings[0].check == "kernel_records_lost"


def test_47_ddp_overhead():
    from tests.e2e.profiler.overhead import _case_ddp_overhead as m

    per = {str(r): 8000 for r in range(8)}  # 200 kernels per timed step over 40 steps

    def jobs(kern="20.5", sys_="21.0", per_rank=None, loss=None, none=(20.0, 20.1, 19.9)):
        return [
            {
                "mode": mode,
                "round": r,
                "rc": 0,
                "step": str(t),
                "steps": "",
                "loss": (loss or {}).get((mode, r), "1.5"),
                "per_rank": {} if mode == "none" else dict(per_rank or per),
                "api_rank": {},
            }
            for r in range(1, 4)
            for mode, t in (("none", none[r - 1]), ("kernel", kern), ("sys", sys_))
        ]

    refs = _refs(kernel=3.0, sys_=12.0)
    v = m.judge(8, jobs(), refs)
    assert v.status == PASS
    assert v.evidence["kernel_kernels_per_step"] == 200.0
    assert m.judge(8, jobs(kern="22"), refs).status == FAIL  # 10 us per dispatch vs 2x 3 us
    assert m.judge(8, jobs(loss={("sys", 2): "1.6"}), refs).findings[0].check == "loss_changed"
    lossy = {**per, "7": 7000}
    assert m.judge(8, jobs(per_rank=lossy), refs).findings[0].check == "kernel_records_lost"
    assert m.judge(8, jobs()[:3], refs).status == INFRA_ERROR


def test_48_tprof_every_rank():
    from tests.e2e.profiler.overhead import _case_tprof_every_rank as m

    def steps(win=21.0, after=20.0, start=None, stop=None):
        s = [20.0] * 10 + [win] * 5 + [after] * 25
        if start:
            s[10] = start
        if stop:
            s[14] = stop
        return ",".join(map(str, s))

    def jobs(**kw):
        return [
            {
                "mode": mode,
                "round": r,
                "rc": 0,
                "steps": steps() if mode == "none" else steps(**kw),
                "line": "DDP step_median_ms_max_rank=20 tprof_gpu_events_min=" + ("0" if mode == "none" else "500"),
            }
            for r in range(1, 4)
            for mode in ("none", "tprof")
        ]

    nones = [{"mode": "none", "round": r, "rc": 0, "steps": steps(20.0), "line": ""} for r in range(1, 4)]
    for j in nones:  # unprofiled runs: steps 0.1% apart, so the rules can be applied to them against each other
        j["steps"] = ",".join(f"{float(x) * (1 + 0.0005 * j['round']):.4f}" for x in j["steps"].split(","))
    base = [dict(j) for j in nones]

    def with_base(prof):
        return base + [j for j in prof if j["mode"] == "tprof"]

    v = m.judge(8, with_base(jobs()), 0.0)
    assert v.status == PASS, v.reason or v.findings
    assert v.evidence["window_pct"] == pytest.approx(5.0, abs=0.2)
    assert v.evidence["window_added_us_per_gpu_event"] == pytest.approx(10.0, abs=0.5)
    v = m.judge(8, with_base(jobs(win=24.0)), 0.0)  # +20% inside the window: over the 15% torch.profiler limit
    assert v.status == FAIL
    assert v.findings[0].where == "window"
    v = m.judge(8, with_base(jobs(after=20.6)), 0.0)  # 3% slower after the window: no recovery, after over 1%
    assert {"window_recovery", "window_after"} <= {f.where for f in v.findings}
    v = m.judge(8, with_base(jobs(stop=45.0)), 0.0)  # the stop step 2.25 median steps
    assert "window_stall" in {f.where for f in v.findings}
    nogpu = [dict(j, line="DDP tprof_gpu_events_min=0") if j["mode"] == "tprof" else j for j in with_base(jobs())]
    assert m.judge(8, nogpu, 0.0).findings[0].check == "rank_without_gpu_events"
    assert m.judge(8, nogpu, 30.0).findings[0].known == "kineto_clock_gap"
    assert m.judge(8, base[:2], 0.0).status == INFRA_ERROR


def test_53_vllm_prefill():
    from tests.e2e.profiler.overhead import _case_vllm_prefill as m

    jobs = _rj({"none": 2.0, "kernel": 2.04}, key="seconds", noise=0.002, kernels=5)
    for j in jobs:
        j["kernels"] = None if j["mode"] == "none" else 5
    v = m.judge(jobs, {})
    assert v.status == PASS
    assert v.evidence["kernel_pct"] == 2.0
    slow = [dict(j, seconds=2.2) if j["mode"] == "kernel" else j for j in jobs]
    assert m.judge(slow, {}).findings[0].where == "kernel"
    untraced = [dict(j, kernels=0) if j["mode"] == "kernel" else j for j in jobs]
    assert m.judge(untraced, {}).findings[0].check == "no_kernel_records_under_kernel_trace"
    crashed = [dict(j, rc=134, seconds="") if (j["mode"], j["round"]) == ("kernel", 2) else j for j in jobs]
    assert m.judge(crashed, {}).findings[0].check == "run_failed"
    # the extra inline run of an environment that turns the inline path off is reported, not judged
    inl = jobs + [dict(j, mode="kernel_inline", seconds=3.0) for j in jobs if j["mode"] == "kernel"]
    v = m.judge(inl, {}, "0")
    assert v.status == PASS
    assert any(x.startswith("kernel_inline:") for x in v.reported)
    assert m.judge(inl, {}, "unset").status == FAIL
    assert m.judge(jobs[:2], {}).status == INFRA_ERROR


def test_54_vllm_serving():
    from tests.e2e.profiler.overhead import _case_vllm_serving as m

    jobs = []
    for g in m.GRAPHS:
        for j in _rj({"none": 1000.0, "kernel": 980.0}, key="tps", noise=0.002):
            jobs.append(dict(j, graphs=g, kernels=None if j["mode"] == "none" else 7))
    v = m.judge(jobs, {})
    assert v.status == PASS
    assert v.evidence["graphs_kernel_pct"] == pytest.approx(2.04, abs=0.01)
    eager_slow = [dict(j, tps=800.0) if (j["graphs"], j["mode"]) == ("eager", "kernel") else j for j in jobs]
    v = m.judge(eager_slow, {})
    assert v.status == FAIL
    assert v.findings[0].where == "eager_kernel"
    crashed = [
        dict(j, rc=134, tps="") if (j["graphs"], j["mode"], j["round"]) == ("graphs", "kernel", 2) else j for j in jobs
    ]
    assert m.judge(crashed, {}).findings[0].check == "run_failed"
    inl = jobs + [dict(j, mode="kernel_inline", tps=500.0) for j in jobs if j["mode"] == "kernel"]
    v = m.judge(inl, {}, "0")
    assert v.status == PASS
    assert any("inline path" in x for x in v.reported)


def test_76_resnet_ddp_loaders():
    from tests.e2e.profiler.overhead import _case_resnet_ddp_loaders as m

    per = {str(r): 1000 for r in range(8)}

    def jobs(kips=990.0, tips=999.0, fail=None):
        out = []
        for j in _rj(
            {
                "none_fork": 1000.0,
                "none_forkserver": 1000.0,
                "kernel_fork": kips,
                "kernel_forkserver": 990.0,
                "tprof_fork": tips,
            },
            key="ips",
            noise=0.001,
        ):
            j["line"] = "RESNET finite=True loader_wait_ms=1.0 cpu_s=10 python=3.12"
            j["per_rank"] = dict(per) if j["mode"].startswith("kernel_") else {}
            if fail and (j["mode"], j["round"]) == fail:
                j.update(rc=1, line="")
            out.append(j)
        return out

    assert m.judge(8, jobs()).status == PASS
    v = m.judge(8, jobs(kips=900.0))
    assert v.status == FAIL
    assert v.findings[0].where == "kernel_overhead"
    v = m.judge(8, jobs(tips=980.0))  # torch.profiler window 2% over the run: over the 1% limit
    assert v.status == FAIL
    assert v.findings[0].where == "tprof_window_over_the_run"
    v = m.judge(8, jobs(fail=("kernel_forkserver", 1)), {"kernel_forkserver_run1": True})
    assert v.findings[0].known == "forkserver_workers_crash"
    v = m.judge(8, jobs(fail=("kernel_forkserver", 1)), {"kernel_forkserver_run1": False})
    assert v.findings[0].known is None


def test_77_83_84_windows():
    """The area's window rules in the FSDP, MoE and long-context cases (torch.profiler 15%, ROCTx kernel trace 5%)."""
    from tests.e2e.profiler.overhead import _case_llm_fsdp as fsdp, _case_moe_expert_parallel as moe

    def st(n, win, w=(2, 7), val=100.0, inside=None):
        s = [val] * n
        for i in range(*w):
            s[i] = inside if inside is not None else val
        return ",".join(f"{x:.4f}" for x in s)

    jobs = []
    for r in range(1, 4):
        f = 1 + 0.0005 * r
        for mode, inside in (("none", 100.0), ("kernel", 102.0), ("tprof", 110.0), ("roctx", 103.0)):
            steps = [100.0 * f] * 30
            for i in range(2, 7):
                steps[i] = inside * f if mode in ("tprof", "roctx") else 100.0 * f
            if mode == "kernel":
                steps = [102.0 * f] * 30
            jobs.append(
                {
                    "setting": "c0",
                    "mode": mode,
                    "round": r,
                    "rc": 0,
                    "line": "LLM finite=True",
                    "steps": ",".join(f"{x:.4f}" for x in steps),
                    "per_rank": {} if mode in ("none", "tprof") else {str(k): 900 for k in range(8)},
                }
            )
    v = fsdp.judge(8, jobs)
    assert v.status == PASS, v.reason or v.findings
    assert v.evidence["c0_tprof_pct"] == pytest.approx(10.0, abs=0.01)
    hot = [dict(j, steps=",".join(["120.0"] * 30)) if j["mode"] == "kernel" else j for j in jobs]
    assert fsdp.judge(8, hot).findings[0].where == "c0_kernel"
    slow_roctx = []
    for j in jobs:
        if j["mode"] == "roctx":
            s = [float(x) for x in j["steps"].split(",")]
            s[2:7] = [110.0] * 5
            j = dict(j, steps=",".join(map(str, s)))
        slow_roctx.append(j)
    assert fsdp.judge(8, slow_roctx).findings[0].where == "c0_roctx"
    assert moe.WIN == (15, 20)
    assert moe.LIMITS["tprof"] == 15.0
    assert fsdp.LIMITS["tprof"] == 15.0


def test_mpi_helpers():
    from tests.e2e.profiler.overhead import _mpi as m

    assert m.bind_blocks([0, 0, 0, 0, 1, 1, 1, 1]) == ["--map-by", "ppr:4:numa", "--bind-to", "numa"]
    assert m.bind_blocks([0, 1, 0, 1]) == ["--bind-to", "none"]
    assert m.bind_blocks([-1, -1]) == ["--bind-to", "none"]
    assert m.bind_ppr(8, 2) == ["--map-by", "ppr:4:numa", "--bind-to", "numa"]
    assert m.bind_ppr(8, 3) == ["--bind-to", "none"]
    cmd = m.mpirun_cmd("mpirun", 4, ["--bind-to", "none"], ("ROCM_PATH",))
    assert cmd[:5] == ["mpirun", "-np", "4", "--bind-to", "none"]
    assert cmd[-2:] == ["-x", "ROCM_PATH"]
    jobs = _rj({"none": 100.0, "kernel": 98.0, "counters": 50.0}, rounds=5, key="fom", noise=0.001)
    jobs = [dict(j, problems=[]) for j in jobs if j["mode"] != "counters" or j["round"] == 1]
    v = m.fom_judge(jobs, {"kernel": 5.0}, reported_modes=("counters",))
    assert v.status == PASS
    assert v.evidence["kernel_overhead_pct"] == pytest.approx(2.08, abs=0.01)  # geometric mean of the round ratios
    assert any(x.startswith("counters:") for x in v.reported)
    v = m.fom_judge([dict(j, fom=90.0) if j["mode"] == "kernel" else j for j in jobs], {"kernel": 5.0})
    assert v.status == FAIL
    assert v.findings[0].where == "kernel_overhead"
    v = m.fom_judge(
        [dict(j, problems=["rc=1"]) if (j["mode"], j["round"]) == ("kernel", 3) else j for j in jobs], {"kernel": 5.0}
    )
    assert v.findings[0].where == "kernel_3"


def test_66_67_69_hpc_miniapps_solvers_fft():
    from tests.e2e.profiler.overhead import (
        _case_hpc_fft_mpi as fft,
        _case_hpc_miniapps as mini,
        _case_hpc_solvers as sol,
    )

    assert mini.duration_ok(0.70, 0.71)
    assert not mini.duration_ok(0.70, 0.75)
    assert mini.duration_ok(20.3, 20.0)  # within 2%
    jobs = []
    for j in _rj({"none": 1.0, "kernel": 1.01}, rounds=5, key="step_ms", noise=0.001):
        jobs.append(dict(j, app="stencil", check="c", kernels_ok=True, duration="ok"))
    assert mini.judge(jobs).status == PASS
    assert mini.judge([dict(j, step_ms=1.05) if j["mode"] == "kernel" else j for j in jobs]).status == FAIL
    assert (
        mini.judge([dict(j, check="d") if j["round"] == 2 else j for j in jobs]).findings[0].check == "results_differ"
    )
    assert mini.judge(jobs[:4]).status == INFRA_ERROR
    # a profiled run that printed its result and then crashed at exit (rc 139) fails as run_failed; an unprofiled one
    # that exits non-zero is INFRA_ERROR
    crash = [dict(j, rc=139) if (j["mode"], j["round"]) == ("kernel", 2) else j for j in jobs]
    v = mini.judge(crash)
    assert v.status == FAIL
    assert [(f.where, f.check) for f in v.findings] == [("stencil_kernel_2", "run_failed")]
    assert mini.judge([dict(j, rc=1) if (j["mode"], j["round"]) == ("none", 3) else j for j in jobs]).status == (
        INFRA_ERROR
    )
    sj = []
    for app, b, k, s in (("cg", 100.0, 99.0, 80.0), ("streams", 3.0, 2.9, 2.0)):
        for j in _rj({"none": b, "kernel": k, "sys": s}, rounds=5, key="value", noise=0.001):
            sj.append(dict(j, app=app, check="ok", kernels=None if j["mode"] == "none" else 100))
    assert sol.judge(sj).status == PASS
    v = sol.judge([dict(j, value=2.5) if (j["app"], j["mode"]) == ("streams", "kernel") else j for j in sj])
    assert v.status == FAIL
    assert v.findings[0].where == "streams_overlap_lost_under_kernel_trace"
    v = sol.judge([dict(j, rc=134) if (j["app"], j["mode"], j["round"]) == ("cg", "sys", 4) else j for j in sj])
    assert v.status == FAIL
    assert [(f.where, f.check) for f in v.findings] == [("cg_sys_4", "run_failed")]
    v = sol.judge([dict(j, rc=1) if (j["app"], j["mode"], j["round"]) == ("cg", "none", 1) else j for j in sj])
    assert v.status == INFRA_ERROR
    fj = [
        dict(
            j,
            line=f"FFT check=ok ms_per_transform={j['v']} skew_pct=1",
            wall_s=60.0,
            per_dir={str(r): 400 for r in range(8)} if j["mode"] == "kernel" else {},
        )
        for j in _rj({"none": 10.0, "kernel": 10.1}, rounds=5, noise=0.001)
    ]
    assert fft.judge(8, fj, {}).status == PASS
    bad = [dict(j, per_dir={"0": 400}) if j["mode"] == "kernel" else j for j in fj]
    assert fft.judge(8, bad, {}).findings[0].check == "trace"


def test_87_88_90_91_92_judges():
    from tests.e2e.profiler.overhead import (
        _case_hpcg_ranks as hpcg,
        _case_hpl_node as hpl,
        _case_lammps_kokkos as lmp,
        _case_openmp_offload_tools as omp,
        _case_warpx_ranks as wx,
    )

    ok = {"rc": 0, "invalid": 0, "disk_full": False}
    hj = [
        dict(j, **ok, total_gflops=str(j["v"]), ranks_with_kernels=8 if j["mode"] == "kernel" else None)
        for j in _rj({"none": 1000.0, "kernel": 990.0}, rounds=5, noise=0.001)
    ]
    hj.append({"mode": "counters", "round": 1, **ok, "total_gflops": "500", "counter_rows": 10})
    assert hpcg.judge(8, hj, {}).status == PASS
    assert hpcg.judge(8, [*hj[:-1], dict(hj[-1], counter_rows=0)], {}).status == FAIL
    full = dict(hj[-1], rc=1, disk_full=True)
    assert hpcg.judge(8, [*hj[:-1], full], {}).status == INFRA_ERROR
    assert hpcg.judge(8, hj[:-1], {}).status == PASS
    # 91 is BLOCKED without room for its traces (a full disk cuts the run's output and its result line)
    from types import SimpleNamespace

    from tests.common.profiler.verdict import BLOCKED

    sh = SimpleNamespace(ok=True, stdout="/dev/x 900000000 880000000 20971520 98% /\n")
    ctx = SimpleNamespace(sh=lambda _c: sh, work="/w")
    monkey_paths = {"ROCM_TEST_PROFILER_WARPX": "/opt/warpx"}
    import tests.e2e.profiler.overhead._case_warpx_ranks as wxm

    orig = (wxm.app_path, wxm.which, wxm.ranks)
    try:
        wxm.app_path, wxm.which, wxm.ranks = (lambda c, k: monkey_paths[k]), (lambda c, n: "/bin/mpirun"), (lambda c: 8)
        v = wxm.run(ctx)
    finally:
        wxm.app_path, wxm.which, wxm.ranks = orig
    assert v.status == BLOCKED
    assert "20 GB free" in v.reason
    assert hpcg.figures("Total = 123.4 GFlop/s\nINVALID RUN")["invalid"] == 1
    assert hpl.n_for(0.65, 8, 256 << 30) % hpl.NB == 0
    r = hpl.result("Residual Check: PASSED\nFinal Score:    1.2e+05 GFLOPS", 0)
    assert r["gflops"] == "1.2e+05"
    assert r["passed"] == 1
    lj = [
        dict(j, passed=1, failed=0, gflops=str(j["v"]), hpl_error="", ranks_with_kernels=8)
        for j in _rj({"none": 1000.0, "kernel": 990.0, "telemetry": 999.9}, rounds=5, noise=0.0002)
    ]
    assert hpl.judge(8, lj, {}).status == PASS
    v = hpl.judge(8, [dict(j, gflops="990") if j["mode"] == "telemetry" else j for j in lj], {})
    assert v.status == FAIL
    assert v.findings[0].where == "telemetry_overhead"
    assert hpl.judge(8, [*lj, dict(lj[0], hpl_error="HPL_ERROR_x")], {}).status == INFRA_ERROR
    log = (
        "Created 2048000 atoms\nLoop time of 600.5 on 8 procs\n"
        "Performance: 10.0 tau/day, 9.5 timesteps/s\nComm    | 1 | 2 | 3"
    )
    p = lmp.parse_log(log)
    assert p["timesteps_per_s"] == "9.5"
    assert p["atoms"] == "2048000"
    assert p["loop_s"] == "600.5"
    mj = [
        dict(j, timesteps_per_s=str(j["v"]), ranks_with_kernels=8)
        for j in _rj({"none": 10.0, "kernel": 9.9, "period": 9.995}, rounds=3, noise=0.0002)
    ]
    assert lmp.judge(8, mj, {}).status == PASS
    # a run that ends before the first collection window ends (90 s delay + 30 s): the periodic jobs record nothing,
    # which is not a product failure; that mode is not judged (INCONCLUSIVE), the kernel-trace mode still is
    short = [
        dict(j, loop_s="75.0", ranks_with_kernels=0 if j["mode"] == "period" else j["ranks_with_kernels"]) for j in mj
    ]
    v = lmp.judge(8, short, {})
    assert v.status == INCONCLUSIVE
    assert "ends before the first collection window" in v.reason
    long_ = [dict(j, loop_s="600.0", ranks_with_kernels=0 if j["mode"] == "period" else 8) for j in mj]
    assert lmp.judge(8, long_, {}).status == FAIL  # a long run whose periodic jobs record nothing fails
    text = "\n".join(f"STEP {i} ends. This step = {0.1 + i / 1000} s" for i in range(25))
    assert wx.step_s(text) == "0.122"
    assert wx.step_s("nothing") == ""
    assert len(wx.step_times(text)) == 5
    per = {str(r): 200000 for r in range(8)}  # 10 kernels per step over 20,000 steps
    oj = [
        dict(j, line=f"OMPW offloaded=1 step_ms_median={j['v']} energy=1.5", per_rank=per)
        for j in _rj({"none": 0.4, "kernel": 0.44}, rounds=3, noise=0.001)
    ]
    oref = _refs()["kernel"]  # measured with api_overhead_bench under --kernel-trace
    v = omp.judge(8, oj, [], 20000, oref)  # +10% = 4 us per dispatch, under 2x the measured 3 us
    assert v.status == PASS
    assert any(x.startswith("kernel: 10.0") for x in v.reported)
    from tests.e2e.profiler._reference_cost import Reference

    assert omp.judge(8, oj, [], 20000, Reference(problem="no BENCH line")).status == INFRA_ERROR
    hot = [dict(j, line="OMPW offloaded=1 step_ms_median=0.5 energy=1.5") if j["mode"] == "kernel" else j for j in oj]
    assert omp.judge(8, hot, [], 20000, oref).findings[0].where == "kernel_dispatch_cost"  # 10 us per dispatch
    # a report-only tool that crashes is a reported line
    v = omp.judge(
        8,
        [*oj, {"mode": "ompt", "round": 1, "rc": 134, "line": "", "error_line": "Assertion `x' failed"}],
        [],
        20000,
        oref,
    )
    assert v.status == PASS
    assert "ompt (report-only) failed: exit 134, no step time; Assertion `x' failed" in v.reported
    out = (
        "Primary job  terminated normally, but 1 process returned\na non-zero exit code. Per user-direction, the job "
        "has been aborted.\npython: x.cpp:1: Assertion `x' failed.\nW1211 00:17:43.687519 2474078 tool.cpp:4960] "
        "finalizing after signal 6...\nF1211 00:17:43.687431 2473821 correlation_id.cpp:196] pop_latest_correlation_id "
        "is happening out of order for 32. top of stack is 35\n"
    )
    assert omp.first_error(out).startswith("F1211 00:17:43.687431 2473821 correlation_id.cpp:196] pop_latest")
    assert omp.first_error(out.split("\nW1211")[0]) == "python: x.cpp:1: Assertion `x' failed."
    fb = [dict(j, line="OMPW offloaded=0") if j["mode"] == "kernel" else j for j in oj]
    assert omp.judge(8, fb, [], 20000, oref).findings[0].check == "openmp_host_fallback_only_under_tool"
    fb0 = [dict(j, line="OMPW offloaded=0") if j["mode"] == "none" else j for j in oj]
    assert omp.judge(8, fb0, [], 20000, oref).status == INFRA_ERROR


def test_75_overhead():
    from tests.e2e.profiler.overhead import _case_vllm_replicas as m

    jobs = [
        dict(j, line=f"LOAD errors=0 req_per_s={j['v']} replica_p99_ms=100", missing=0)
        for j in _rj({"none": 10.0, "kernel": 9.8}, noise=0.002)
    ]
    v = m.judge(jobs, {})
    assert v.status == PASS
    assert v.evidence["kernel_throughput_overhead_pct"] == pytest.approx(2.04, abs=0.01)
    slow = [dict(j, line=f"LOAD errors=0 req_per_s={j['v'] * 0.9 if j['mode'] == 'kernel' else j['v']}") for j in jobs]
    assert m.judge(slow, {}).status == FAIL
    nostart = [*jobs, {"mode": "kernel", "round": 4, "rc": 1, "line": ""}]
    assert m.judge(nostart, {}).findings[0].detail == "kernel_4_replicas_did_not_start"
    src = inspect.getsource(m.run)
    # each session starts its own servers (server-to-server variation in the interval); a round's sessions share prompts
    assert '"run": [*load, nreq, conc, str(1000 + r)]' in src
    drv = (pathlib.Path(m.__file__).parent / "drivers" / "vllm_replica_load.py").read_text()
    assert "random.Random(int(sys.argv[6]) if len(sys.argv) > 6 else 1234)" in drv


def test_79_itl_checks():
    from tests.e2e.profiler.overhead import _case_vllm_tp8_serving as m

    def job(mode, r, itl, inside=None, after=None, rc=0, kp=8, tr=None):
        return {
            "mode": mode,
            "round": r,
            "rc": rc,
            "lines": {"main": "LOAD errors=0"},
            "itl": itl,
            "itl_inside": inside if inside is not None else itl,
            "itl_after": after if after is not None else itl,
            "kp": kp,
            "tr": tr or {"files_with_kernels": 8},
            "stop_s": 2.0,
        }

    def jobs(kern=20.4, before=20.1, noise=0.0005):
        out = []
        for r in range(1, 4):
            f = 1 + noise * (r % 3 - 1)
            out += [job("none", r, 20.0 * f), job("kernel", r, kern / f), job("tprof", r, before / f, 40.0, 21.0)]
        return out

    v = m.judge(jobs(), {}, "unset", 8, 0.0)
    assert v.status == PASS, v.reason or v.findings
    assert any(x.startswith("ITL inside") for x in v.reported)
    v = m.judge(jobs(kern=21.6), {}, "unset", 8, 0.0)
    assert v.status == FAIL
    assert v.findings[0].where == "kernel_itl_overhead"
    v = m.judge(jobs(before=20.5), {}, "unset", 8, 0.0)
    assert v.status == FAIL
    assert v.findings[0].where == "before_itl_overhead"
    inl = jobs() + [job("kernel_inline", r, 25.0) for r in range(1, 4)]
    assert m.judge(inl, {}, "0", 8, 0.0).status == PASS
    assert m.judge(inl, {}, "unset", 8, 0.0).status == FAIL
    notr = [dict(j, tr={"files_with_kernels": 0}) if j["mode"] == "tprof" else j for j in jobs()]
    assert m.judge(notr, {}, "unset", 8, 0.0).findings[0].detail.startswith("torch_traces_with_kernels_0_of_8")
    assert m.judge(notr, {}, "unset", 8, 30.0).findings[0].known == "kineto_clock_gap"
    # a load round without a result line (client crashed or timed out): a failure of a profiled session, INFRA_ERROR
    # in an unprofiled one; the session no longer just drops out of the rounds
    lost = [dict(j, expect=["main"], step_rc={"main": 137}, lines={}) if (j["mode"], j["round"]) == ("kernel", 2) else j
            for j in jobs()]  # fmt: skip
    v = m.judge(lost, {}, "unset", 8, 0.0)
    assert v.status == FAIL
    assert any(f.detail == "kernel_2_main_no_load_result(rc=137)" for f in v.findings)
    base_lost = [dict(j, expect=["main"], step_rc={"main": 1}, lines={}) if (j["mode"], j["round"]) == ("none", 1)
                 else j for j in jobs()]  # fmt: skip
    assert m.judge(base_lost, {}, "unset", 8, 0.0).status == INFRA_ERROR


def test_96_caliper_check_and_judge(tmp_path):
    from tests.e2e.profiler.overhead import _case_laghos_caliper as m

    hdr = "Path            Min time/rank Max time/rank Calls/rank (min) Calls/rank (max) Total GPU time (E)"
    rows = [
        "timestep loop        1.0           1.1                1                1             0.5",
        "  ForceMult          0.5           0.6               20               20             0.25",
    ]
    log = tmp_path / "job.log"
    log.write_text("\n".join(["x", hdr, *rows, "", "rocprofiler: wrote 42 activity records"]) + "\n")
    tdir = tmp_path / "t" / "0"
    tdir.mkdir(parents=True)
    db = sqlite3.connect(tdir / "run_results.db")
    db.execute("create table kernels (n)")
    db.execute("create table memory_copies (n)")
    db.execute("create table regions (name, category)")
    db.executemany("insert into kernels values (?)", [(1,)] * 40)
    db.executemany("insert into memory_copies values (?)", [(1,)] * 2)
    db.executemany("insert into regions values (?, ?)", [("ForceMult", "MARKER_CORE_API")] * 20)
    db.commit()
    db.close()
    r = subprocess.run(
        [sys.executable, str(DRIVERS / "caliper_check.py"), str(log), str(tmp_path / "t"), "1"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    c = json.loads(r.stdout)
    assert c["report"] == 1
    assert c["cali_records_r0"] == "42"
    assert c["rocprofv3_records_r0"] == 42
    assert c["marker_mismatch"] == "none"
    assert c["regions"] == 1
    assert c["cali_gpu_s"] == "0.750"
    state: dict = {}
    assert m.judge_run("none", "none_1", {"rc": 0, "tt": "10.0", "energy": "1.5"}, 1, state) == []
    assert m.judge_run("two_sdk", "two_sdk_1", {"rc": 0, "tt": "10.2", "energy": "1.5", "check": c}, 1, state) == []
    assert m.judge_run("cali", "cali_1", {"rc": 0, "tt": "10.1", "energy": "1.6", "check": c}, 1, state) == [
        "cali_1_energy_1.6_vs_1.5"
    ]
    assert m.median(["1", "2", "3", "4"]) == 2.5
    assert m.solver("Major kernels total time (seconds): 12.5\nstep 10 |e| = 1.25e+00\n") == ("12.5", "1.25e+00")
    jobs = _rj({"none": 10.0, "cali": 10.05, "all3": 10.3, "two_sdk": 19.0, "cali_gpu": 11.0}, key="tt", noise=0.001)
    v = m.conclude([], jobs, {})
    assert v.status == PASS
    assert any(x.startswith("two_sdk_clients:") for x in v.reported)
    v = m.conclude([], [dict(j, tt=10.4) if j["mode"] == "cali" else j for j in jobs], {})
    assert v.status == FAIL
    assert v.findings[0].where == "caliper"
    # two variants of one case: MI300A unified memory and a discrete Instinct GPU with explicit device memory
    ids = {c.id: c.args for c in CASES if c.module == "_case_laghos_caliper"}
    assert ids == {"rpo_96_laghos_caliper_apu": ("apu",), "rpo_96_laghos_caliper_dgpu": ("dgpu",)}
    assert m.VARIANTS["apu"] == ("hip:uvm", {"HSA_XNACK": "1"})
    assert m.VARIANTS["dgpu"] == ("hip", {})


def test_overhead_mode_cases_judge_the_no_sdk_reference():
    """no_sdk is in the default modes (and 01): the baseline against it is the always-loaded cost (limit 1%, T0b)."""
    from tests.e2e.profiler.overhead.drivers.rocprof_overhead.modes import MODES

    assert "no_sdk" in ovh.DEFAULT_MODES
    assert MODES["no_sdk"].threshold_pct == 1.0
    one = next(c for c in CASES if c.id == "rpo_01_overhead_launch_bound")
    assert "no_sdk" in one.args
    assert "--seed" in inspect.getsource(ovh.run)
