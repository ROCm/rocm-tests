# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the collection-period oracle (drivers/period_check.py and its loaders in feature_combo_run.py) and
of the runner paths changed with it: --minimum-output-data cells, the attach-parent signature, a run with no checks, a
run that hung or ended on a signal, and the known keys a run reports as checked. No GPU required."""

from __future__ import annotations

import csv
import importlib
import json
import pathlib
import sqlite3
import sys

import pytest

from tests.common.profiler.verdict import FAIL, INFRA_ERROR, PASS
from tests.e2e.profiler.combinations import _result
from tests.e2e.profiler.combinations._cases import CATALOG

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

SUB = pathlib.Path(__file__).resolve().parents[1]
DRIVERS = SUB / "drivers"
sys.path.insert(0, str(DRIVERS))
fc = importlib.import_module("feature_combo_run")
pc = importlib.import_module("period_check")

MS = 1_000_000
T0 = 1_000_000 * MS  # an arbitrary clock origin
WINDOWS_MS = ((100, 150), (200, 250), (300, 350))  # on windows; off: before 100, 150-200, 250-300, after 350
EXP = {
    "kernels": fc.FEAT_KERNELS,
    "copies": 400,
    "graph_launches": 50,
    "markers": 7,
    "hip_events": 100,
    "allocs_min": 1,
}


@pytest.fixture(autouse=True)
def _runner_state(monkeypatch):
    monkeypatch.setattr(fc, "hw", lambda: {"wave_size": 64})
    fc.SPEC.clear()
    fc.REPORTED.clear()


def _log(windows=WINDOWS_MS, open_last=False):
    out = []
    prev = 0
    for i, (a, b) in enumerate(windows):
        out += ["--", f"delay:{T0 + prev * MS}:{T0 + a * MS}", f"start:{T0 + a * MS}:{T0 + a * MS + 10_000}"]
        if open_last and i == len(windows) - 1:
            break
        out += [f"duration:{T0 + a * MS + 10_000}:{T0 + b * MS}", f"stop:{T0 + b * MS}:{T0 + b * MS + 10_000}"]
        prev = b
    return "\n".join(out) + "\n"


def _t(ms):
    return T0 + int(ms * MS)


def _launches(times_ms, tid=1, first_id=1, name="hipLaunchKernel"):
    """(API records, kernel records): one HIP launch call (with a nested HSA call that launches the kernel) per time."""
    api, gpu = [], []
    rid, did = first_id, 1
    for t in times_ms:
        hip = pc.Api(rid, tid, _t(t), _t(t + 0.02), name, "HIP_RUNTIME_API_EXT")
        hsa = pc.Api(rid + 1, tid, _t(t + 0.005), _t(t + 0.015), "hsa_signal_store_screlease", "HSA_CORE_API", rid)
        api += [hip, hsa]
        gpu.append(pc.Gpu("kernel", _t(t + 0.5), rid + 1, did))
        rid, did = rid + 2, did + 1
    return api, gpu


def _named(results):
    return {n: (ok, d) for n, ok, d in results}


def _judge(api, gpu, **kw):
    kw.setdefault("full", 1000)
    kw.setdefault("launch_counts", {"hipLaunchKernel": {1}, "hipGraphLaunch": {16}})
    return _named(pc.judge(pc.parse_log(_log()), api, gpu, **kw))


# ------------------------------------------------------------------------------------------------ period_check


def test_window_log_parsing():
    w = pc.parse_log(_log())
    assert [(x.beg - T0, x.end - T0) for x in w] == [
        (100 * MS, 150 * MS + 10_000),
        (200 * MS, 250 * MS + 10_000),
        (300 * MS, 350 * MS + 10_000),
    ]
    assert {(x.g_beg, x.g_end) for x in w} == {(pc.GUARD_MIN_NS, pc.GUARD_MIN_NS)}  # fast calls: the 2 ms floor
    assert (w[0].on, w[0].off) == (_t(100) + 10_000, _t(150))
    slow = _log().replace(f"stop:{_t(150)}:{_t(150) + 10_000}", f"stop:{_t(150)}:{_t(158)}")
    assert pc.parse_log(slow)[0].g_end == 64 * MS  # 8 x an 8 ms stop call
    opened = pc.parse_log(_log(open_last=True))
    assert (opened[-1].end, opened[-1].off) == (None, None)
    assert pc.parse_log("") == []
    assert pc.parse_log("garbage\n--\ndelay:1:2\n") == []
    assert [pc.off_gap(w, _t(ms)) for ms in (50, 175, 400)] == [0, 1, 3]
    assert [pc.off_gap(w, _t(ms)) for ms in (120, 151)] == [None, None]  # inside, or inside a guard
    assert pc.in_core(w, _t(120), _t(121))
    assert not pc.in_core(w, _t(100.5), _t(101))  # less than 1 ms after start returned


def test_a_period_the_profiler_ignores_fails():
    """Every launch recorded across the whole run: nothing excluded, API and kernels in every off window."""
    api, gpu = _launches([10 * i for i in range(40)])
    got = _judge(api, gpu, full=40)
    assert got["collection_period_cut"][0] is False
    assert got["collection_period_api_outside"][0] is False
    assert got["collection_period_gpu_outside_kernel"][0] is False


def test_an_honoured_period_passes_and_tolerates_one_in_flight_call():
    inside = [102 + 2 * i for i in range(20)] + [202 + 2 * i for i in range(20)]
    api, gpu = _launches(inside)
    # a thread descheduled across stop: one call (with its kernel) in the next off window
    late_api, late_gpu = _launches([160], first_id=1000)
    late_api = [a for a in late_api if a.name == "hipLaunchKernel"]
    late_gpu = [pc.Gpu("kernel", g.start, 1000, 999) for g in late_gpu]
    got = _judge(api + late_api, gpu + late_gpu, full=1000)
    assert all(ok for ok, _ in got.values()), got
    assert "tolerated one in-flight call per thread and off window: 1" in got["collection_period_api_outside"][1]
    assert got["collection_period_launches_exact"] == (True, "40 launch calls inside the windows, wrong kernel count 0")


def test_two_calls_of_one_thread_in_an_off_window_fail():
    api, gpu = _launches([110, 160, 170])
    got = _judge(api, gpu)
    assert got["collection_period_api_outside"][0] is False
    assert got["collection_period_gpu_outside_kernel"][0] is False


def test_a_launch_inside_a_window_without_its_kernel_fails():
    api, gpu = _launches([110, 120, 130])
    got = _judge(api, gpu[:-1])
    assert got["collection_period_launches_exact"][0] is False
    assert "hipLaunchKernel with 0 kernel records" in got["collection_period_launches_exact"][1]
    # with kernel filters a launch may have no record
    assert _judge(api, gpu[:-1], launch_counts={"hipLaunchKernel": {0, 1}})["collection_period_launches_exact"][0]
    # no launch call inside any window: exactness cannot be shown
    assert (
        _judge([], [], full=10, launch_counts={"hipLaunchKernel": {1}}).get("collection_period_launches_exact") is None
    )
    api2, gpu2 = _launches([160])
    assert _judge(api2, gpu2)["collection_period_launches_exact"][0] is False


def test_graph_launch_needs_one_record_per_node():
    hip = pc.Api(1, 1, _t(110), _t(111), "hipGraphLaunch", "HIP_RUNTIME_API_EXT")
    hsa = pc.Api(2, 1, _t(110.2), _t(110.4), "hsa_signal_store_screlease", "HSA_CORE_API", 1)
    gpu = [pc.Gpu("kernel", _t(112), 2, i) for i in range(1, 17)]
    assert _judge([hip, hsa], gpu)["collection_period_launches_exact"][0] is True
    assert _judge([hip, hsa], gpu[:15])["collection_period_launches_exact"][0] is False
    # CSV has no parent ids: the HIP call on the same thread that holds the launching call in time
    flat = pc.Api(2, 1, _t(110.2), _t(110.4), "hsa_signal_store_screlease", "HSA_CORE_API")
    assert _judge([hip, flat], gpu)["collection_period_launches_exact"][0] is True


def test_counter_rows_must_name_the_recorded_kernels():
    api, gpu = _launches([110, 120])
    assert _judge(api, gpu, pmc_ids=[1, 2])["collection_period_pmc_matches_kernels"][0] is True
    got = _judge(api, gpu, pmc_ids=[1, 2, 3, 4])  # counters for dispatches outside the windows
    assert got["collection_period_pmc_matches_kernels"] == (
        False,
        "kernel records 2, dispatches with counter rows 4, without rows 0, rows without a kernel record 2",
    )


def test_dispatch_id_holes_must_fall_on_off_windows():
    def recs(spec):
        return [pc.Gpu("kernel", _t(ms), None, did) for did, ms in spec]

    w = pc.parse_log(_log())
    across = recs([(1, 110), (2, 111), (40, 205), (41, 206)])  # 3..39 dispatched in the off window 150-200
    assert pc.judge(w, [], across, full=100)[-1] == (
        "collection_period_dispatch_holes",
        True,
        "4 dispatch ids, 1 holes, holes not on an off window 0",
    )
    # holes inside one window: dispatches missing although collection was on
    inside = recs([(1, 110), (3, 111), (5, 112), (7, 113), (9, 114), (11, 115)])
    assert pc.judge(w, [], inside, full=100)[-1][1] is False
    assert pc.judge(w, [], recs([(1, 110), (2, 111)]), full=100, holes_judged=False)[-1][0] != (
        "collection_period_dispatch_holes"
    )


def test_gpu_record_without_a_launch_call_before_the_first_window_fails():
    got = _judge([], [pc.Gpu("copy", _t(50)), pc.Gpu("kernel", _t(120), None, 1)], full=10)
    assert got["collection_period_gpu_outside_copy"] == (
        False,
        "1 copy records: launched outside the windows 0 (of 0 with a launching call), "
        "started before the first window 1",
    )
    assert got["collection_period_gpu_outside_kernel"][0] is True  # one check per record kind
    assert "collection_period_gpu_outside_pmc" not in got  # no counter rows in this run
    assert got["collection_period_cut"][0] is True


def test_counter_rows_outside_the_windows_have_their_own_check():
    """MX5's case: counter rows before the first window are reported apart from kernel and copy records, so a known key
    for the counter part (once its issue is filed) cannot hide a kernel or copy record outside the windows."""
    gpu = [pc.Gpu("pmc", _t(50), None, 1), pc.Gpu("pmc", _t(120), None, 2), pc.Gpu("copy", _t(121))]
    got = _judge([], gpu, full=10, primary="pmc", holes_judged=False)
    assert got["collection_period_gpu_outside_pmc"][0] is False
    assert got["collection_period_gpu_outside_copy"][0] is True
    # the counter key is prepared but not used: the counter checks fail as new until the issue is filed
    assert not fc.PERIOD_COUNTER_KEY_FILED
    assert fc.period_known("collection_period_gpu_outside_pmc", "pmc") == ""


def test_counter_key_covers_only_counter_checks(monkeypatch):
    monkeypatch.setattr(fc, "PERIOD_COUNTER_KEY_FILED", True)
    k = fc.PERIOD_COUNTER_KEY
    assert fc.period_known("collection_period_gpu_outside_pmc", "pmc") == k
    assert fc.period_known("collection_period_cut", "pmc") == k
    assert fc.period_known("collection_period_cut", "kernel") == ""
    assert fc.period_known("collection_period_gpu_outside_kernel", "pmc") == ""
    assert fc.period_known("collection_period_gpu_outside_copy", "pmc") == ""
    # without kernel trace the kernel records are written by counter collection (MX5): counter-derived
    assert fc.period_known("collection_period_gpu_outside_kernel", "pmc", kernels_from_counters=True) == k
    assert fc.period_known("collection_period_gpu_outside_copy", "pmc", kernels_from_counters=True) == ""


def test_nothing_inside_the_windows_fails():
    assert _judge([], [], full=10)["collection_period_cut"][0] is False


def test_roctx_ranges_are_not_judged_outside():
    rng = pc.Api(5, 1, _t(20), _t(330), "phase_compute", "MARKER_CORE_RANGE_API")
    api, gpu = _launches([110])
    got = _judge([*api, rng], gpu)
    assert got["collection_period_api_outside"][0] is True
    assert "ROCTx ranges not judged: 1" in got["collection_period_api_outside"][1]


# ------------------------------------------------------------------------------------------------ loaders


def _ctx(run_dir, features, formats):
    return {
        "features": fc.values(features),
        "wl": fc.Workload("feat_app", [], EXP, [0]),
        "run_dir": run_dir,
        "formats": formats,
        "include": "k_(compute|scratch|graph)",
        "exclude": "k_graph",
        "include_on": "include_regex" in features,
        "exclude_on": "exclude_regex" in features,
    }


def _write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _csv_run(d, times_ms):
    d.mkdir(parents=True, exist_ok=True)
    (d / "run_collection_periods.log").write_text(_log())
    api, gpu = _launches(times_ms)
    _write_csv(
        d / "run_hip_api_trace.csv",
        [
            {
                "Domain": a.category,
                "Function": a.name,
                "Thread_Id": a.tid,
                "Correlation_Id": a.rid,
                "Start_Timestamp": a.start,
                "End_Timestamp": a.end,
            }
            for a in api
            if a.name == "hipLaunchKernel"
        ],
    )
    _write_csv(
        d / "run_hsa_api_trace.csv",
        [
            {
                "Domain": a.category,
                "Function": a.name,
                "Thread_Id": a.tid,
                "Correlation_Id": a.rid,
                "Start_Timestamp": a.start,
                "End_Timestamp": a.end,
            }
            for a in api
            if a.name != "hipLaunchKernel"
        ],
    )
    _write_csv(
        d / "run_kernel_trace.csv",
        [
            {
                "Dispatch_Id": g.dispatch_id,
                "Kernel_Name": "k_compute(float*, int)",
                "Correlation_Id": g.launcher,
                "Start_Timestamp": g.start,
                "End_Timestamp": g.start + 1000,
            }
            for g in gpu
        ],
    )


def _period_checks(d, features, formats):
    ch = fc.Checks()
    fc.check_period(fc.Out(d), _ctx(d, features, formats), ch, {"kernel", "hip_runtime"})
    return {n: (ok, det) for n, ok, det, _ in ch.items}, ch.unchecked


FEATS = {"hip_trace": None, "kernel_trace": None, "collection_period": "one period repeated"}


def test_csv_run_is_judged(tmp_path):
    _csv_run(tmp_path, [102 + i for i in range(30)])
    got, unchecked = _period_checks(tmp_path, FEATS, ["csv"])
    assert unchecked == []
    assert set(got) == {
        "collection_period_cut_csv",
        "collection_period_api_outside_csv",
        "collection_period_gpu_outside_kernel_csv",
        "collection_period_launches_exact_csv",
        "collection_period_dispatch_holes_csv",
    }
    assert all(ok for ok, _ in got.values()), got
    assert got["collection_period_launches_exact_csv"][1].startswith("30 launch calls inside")


def test_csv_run_with_records_in_an_off_window_fails(tmp_path):
    _csv_run(tmp_path, [102, 103, 160, 170, 180])
    got, _ = _period_checks(tmp_path, FEATS, ["csv"])
    assert got["collection_period_api_outside_csv"][0] is False
    assert got["collection_period_gpu_outside_kernel_csv"][0] is False


def test_rocpd_run_is_judged(tmp_path):
    (tmp_path / "run_collection_periods.log").write_text(_log())
    db = sqlite3.connect(tmp_path / "run_results.db")
    db.execute("create table regions (stack_id, tid, start, end, name, category, parent_stack_id)")
    db.execute("create table kernels (start, stack_id, dispatch_id)")
    db.execute("create table memory_copies (start, stack_id)")
    db.execute("create table pmc_events (dispatch_id, start)")
    api, gpu = _launches([110, 120, 130])
    db.executemany(
        "insert into regions values (?,?,?,?,?,?,?)",
        [(a.rid, a.tid, a.start, a.end, a.name, a.category, a.parent or 0) for a in api],
    )
    db.executemany("insert into kernels values (?,?,?)", [(g.start, g.launcher, g.dispatch_id) for g in gpu])
    db.executemany("insert into pmc_events values (?,?)", [(d, _t(110)) for d in (1, 2, 3, 4)])
    db.commit()
    db.close()
    feats = dict(FEATS, pmc="single pass")
    got, _ = _period_checks(tmp_path, feats, ["rocpd"])
    assert got["collection_period_launches_exact_rocpd"][0] is True
    assert got["collection_period_pmc_matches_kernels_rocpd"][0] is False  # dispatch 4: counters outside the kernels


def test_json_run_is_judged(tmp_path):
    (tmp_path / "run_collection_periods.log").write_text(_log())
    (tmp_path / "stats_ui_output_agent_1_dispatch_1.csv").write_text("x\n1\n")  # the thread-trace decoder's CSV
    api, gpu = _launches([110, 120])
    strings = {
        "buffer_records": [
            {"kind": "NONE", "operations": []},
            {"kind": "HSA_CORE_API", "operations": ["hsa_signal_store_screlease"]},
            {"kind": "HIP_RUNTIME_API_EXT", "operations": ["hipLaunchKernel"]},
        ]
    }

    def rec(a):
        return {
            "kind": 2 if a.name == "hipLaunchKernel" else 1,
            "operation": 0,
            "thread_id": a.tid,
            "start_timestamp": a.start,
            "end_timestamp": a.end,
            "correlation_id": {"internal": a.rid, "external": 0, "ancestor": a.parent or 0},
        }

    br = {
        "hip_api": [rec(a) for a in api if a.name == "hipLaunchKernel"],
        "hsa_api": [rec(a) for a in api if a.name != "hipLaunchKernel"],
        "kernel_dispatch": [
            {
                "start_timestamp": g.start,
                "correlation_id": {"internal": g.launcher, "external": 0},
                "dispatch_info": {"dispatch_id": g.dispatch_id},
            }
            for g in gpu
        ],
    }
    doc = {"rocprofiler-sdk-tool": [{"strings": strings, "buffer_records": br}]}
    (tmp_path / "run_results.json").write_text(json.dumps(doc))
    got, _ = _period_checks(tmp_path, FEATS, ["json"])
    assert got["collection_period_launches_exact_json"] == (
        True,
        "2 launch calls inside the windows, wrong kernel count 0",
    )


def test_no_window_log_is_not_checked(tmp_path):
    got, unchecked = _period_checks(tmp_path, FEATS, ["csv"])
    assert got == {}
    assert unchecked == [("collection_period_windows", "no_window_log(ROCPROF_COLLECTION_PERIOD_TESTING_not_honoured)")]


def test_period_arguments_cut_the_run():
    assert fc.period_spec("one period repeated", True) == ["50:50:100"]
    one = fc.period_spec("one cycle per period", False)
    assert (one[0], set(one[1:]), len(one)) == ("0:0.05:0", {"0.05:0.05:0"}, 40)
    for cid in ("MX5", "MX16", "MX17", "MX18", "S2"):
        feats = fc.values({c[0]: c[2] for c in CATALOG.COMBOS}[cid])
        args = fc.ARG["collection_period"](feats["collection_period"], {"features": feats})
        assert args[0] == "--collection-period"
        unit = 1 if "collection_period_unit" in feats else 1000  # msec, else seconds
        on = [float(a.split(":")[1]) * unit for a in args[1:]]
        assert set(on) == {50.0}, cid  # 50 ms windows: they cut feat_app's work
    src = (DRIVERS / "feature_combo_run.py").read_text()
    assert 'ROCPROF_COLLECTION_PERIOD_TESTING="true"' in src


# ------------------------------------------------------------------------------------------------ runner paths


def test_minimum_output_data_cells_need_the_database(tmp_path):
    """A domain's CSV may be missing below the limit; the database holds the domain and its cell is exact."""
    _write_csv(
        tmp_path / "run_kernel_trace.csv",
        [{"Dispatch_Id": 1, "Kernel_Name": "k", "Correlation_Id": 1, "Start_Timestamp": 1, "End_Timestamp": 2}],
    )
    db = sqlite3.connect(tmp_path / "run_results.db")
    db.execute("create table memory_copies (start, stack_id)")
    db.executemany("insert into memory_copies values (?,?)", [(i, 0) for i in range(400)])
    db.commit()
    db.close()
    feats = {"memory_copy_trace": None, "minimum_output_data": None}

    def cells(formats):
        ch = fc.Checks()
        ctx = _ctx(tmp_path, feats, formats)
        fc.check_feat(fc.Out(tmp_path), ctx, ch, "")
        return {n: (ok, d) for n, ok, d, _ in ch.items if n.startswith("copy_")}

    got = cells(["csv", "rocpd"])
    assert got["copy_csv"] == (True, "0, CSV file not written (--minimum-output-data); rocpd 400")
    assert got["copy_rocpd"] == (True, "400/400")
    assert cells(["csv"])["copy_csv"][0] is False  # nothing to show the domain was recorded
    (tmp_path / "run_memory_copy_trace.csv").write_text("Dispatch_Id\n")  # written, but empty
    assert cells(["csv", "rocpd"])["copy_csv"][0] is False
    mx2 = fc.values({c[0]: c[2] for c in CATALOG.COMBOS}["MX2"])
    assert "rocpd" in fc.formats(mx2)
    assert "minimum_output_data" in mx2


def test_attach_parent_key_needs_its_signature():
    sig = (
        'Traceback (most recent call last):\n  File "rocprofv3", line 1\n'
        "RuntimeError: 'rocp-bg-attach' thread not found in process 12\n"
    )
    assert fc.attach_parent_signature(sig)
    assert not fc.attach_parent_signature("Traceback (most recent call last):\nValueError: bad option\n")
    assert not fc.attach_parent_signature("'rocp-bg-attach' thread not found\n")  # no traceback: other output
    src = (DRIVERS / "feature_combo_run.py").read_text()
    assert 'if res["rc"] == 1 and attach_parent_signature(runlog):' in src
    assert 'ch.arm("attach_parent_without_gpu")' in src


def test_known_keys_of_checks_that_ran_are_reported(capsys):
    ch = fc.Checks()
    ch.add("app_exit", True, "rc=0", "pmc_kernel_trace_period_abort")
    ch.add("kfd_csv", False, "0", "kfd_csv_empty")
    ch.add("plain", True, "")
    ch.arm("attach_parent_without_gpu", "")
    with pytest.raises(fc.Done):
        fc.verdict(FAIL, {}, ch)
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith(fc.RESULT_MARKER))
    res = json.loads(line[len(fc.RESULT_MARKER) :])
    assert res["known_checked"] == ["attach_parent_without_gpu", "kfd_csv_empty", "pmc_kernel_trace_period_abort"]
    assert res["checks"][0] == ["app_exit", True, "rc=0", ""]  # a passed check carries no key
    v = _result.to_verdict("S2", dict(res, status=PASS, checks=[res["checks"][0]]), rc=0, timed_out=False)
    assert v.checked == {"attach_parent_without_gpu", "kfd_csv_empty", "pmc_kernel_trace_period_abort"}


def _fake_run_main(monkeypatch, run):
    monkeypatch.setattr(fc, "gpu_under_test", lambda: 0)
    monkeypatch.setattr(fc, "gpu_gate", lambda: None)
    monkeypatch.setattr(fc, "hw_gaps", lambda f: [])
    monkeypatch.setattr(fc, "run_combo", run)


def test_a_run_with_no_check_is_infra_error(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(fc, "OUT", tmp_path)
    _fake_run_main(monkeypatch, lambda *a: "")
    with pytest.raises(fc.Done):
        fc.run_main("MX4", fc.combos()["MX4"])
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith(fc.RESULT_MARKER))
    res = json.loads(line[len(fc.RESULT_MARKER) :])
    assert (res["status"], res["reason"]) == (INFRA_ERROR, "no_check_made")


class _Sampler:
    pids: set = set()

    def __init__(self, gpus):
        self.stop_ev = type("E", (), {"set": lambda s: None})()

    def start(self):
        pass

    def join(self):
        pass

    def summary(self):
        return {}


@pytest.mark.parametrize(("rc", "hung", "gfx", "note"), [(124, 1, "gfx1151", True), (139, 0, "gfx942", False)])
def test_a_hung_or_crashed_run_is_one_finding(monkeypatch, tmp_path, rc, hung, gfx, note):
    """The exit check fails; the outputs are listed as not checked instead of one failure each."""
    monkeypatch.setattr(fc, "OUT", tmp_path)
    monkeypatch.setattr(fc, "hw", lambda: {"wave_size": 32, "gfx": gfx})
    monkeypatch.setattr(
        fc, "GPUS", [{"index": 0, "node": 1, "gpu_id": 1, "bdf": "0000:01:00.0", "nx": 1, "ses": 1, "arch": gfx}]
    )
    monkeypatch.setattr(fc, "program", lambda name: pathlib.Path("/bin/true"))
    for name, value in (
        ("kmark", lambda: None),
        ("ksince", lambda t: None),
        ("amdgpu_irqs", lambda: 0),
        ("Sampler", _Sampler),
        ("kfd_left", lambda pids: []),
    ):
        monkeypatch.setattr(fc, name, value)

    def run_cmd(cmd, env, log_path, **kw):
        log_path.write_text("EXPECT k_compute=1100\n")
        prof = fc.RPV3 in cmd
        return dict(
            rc=rc if prof else 0,
            hung=hung if prof else 0,
            timed_out=bool(hung and prof),
            stalled="no output for 900 s" if hung and prof else "",
            stacks=[{}] if hung and prof else [],
            wall_s=1.0,
            cpu_s=1.0,
            maxrss_mb=1,
            pids=[],
        )

    monkeypatch.setattr(fc, "run_cmd", run_cmd)
    feats = {c[0]: c[2] for c in CATALOG.COMBOS}["MX1"]
    ch = fc.Checks()
    assert fc.run_combo("MX1", "feat_app", feats, "p", 0, {}, ch) == ""
    failed = [n for n, ok, _, _ in ch.items if not ok]
    assert failed == ["app_exit"]
    assert ch.unchecked[0][0] == "app_outputs"
    assert (any("gfx1151" in r for r in fc.REPORTED)) is note
    if hung:
        assert "(no output for 900 s) stacks=1" in next(d for n, _, d, _ in ch.items if n == "app_exit")


def test_kernel_filters_do_not_filter_the_kernel_trace(tmp_path, monkeypatch):
    """--kernel-include/exclude-regex select counters, thread trace and replay only: a graph launch inside a window
    keeps all its kernels and the whole program is the reference count."""
    (tmp_path / "run_collection_periods.log").write_text(_log())
    hip = pc.Api(1, 1, _t(110), _t(111), "hipGraphLaunch", "HIP_RUNTIME_API_EXT")
    hsa = pc.Api(2, 1, _t(110.2), _t(110.4), "hsa_signal_store_screlease", "HSA_CORE_API", 1)
    ctx = dict(_ctx(tmp_path, dict(FEATS, include_regex=None, exclude_regex=None), ["csv"]))
    gpu = [pc.Gpu("kernel", _t(112), 2, i) for i in range(1, 17)]
    monkeypatch.setattr(fc, "period_records", lambda o, fmts: ("csv", [hip, hsa], gpu, None))
    ch = fc.Checks()
    fc.check_period(fc.Out(tmp_path), ctx, ch, {"kernel", "hip_runtime"})
    got = {n: (ok, d) for n, ok, d, _ in ch.items}
    assert got["collection_period_launches_exact_csv"][0] is True
    assert got["collection_period_cut_csv"][1].startswith("16 of 2160 kernel records")


def test_summary_group_heading_names_the_recorded_domains(tmp_path):
    _write_csv(
        tmp_path / "run_kernel_trace.csv",
        [{"Dispatch_Id": 1, "Kernel_Name": "k", "Correlation_Id": 1, "Start_Timestamp": 1, "End_Timestamp": 2}],
    )
    feats = {
        "kernel_trace": None,
        "memory_copy_trace": None,
        "summary_groups": None,
        "collection_period": "one period repeated",
    }
    ctx = dict(_ctx(tmp_path, feats, ["csv"]), formats=["csv"])

    def groups(runlog):
        ch = fc.Checks()
        fc.check_feat(fc.Out(tmp_path), ctx, ch, runlog)
        return {n: (ok, d) for n, ok, d, _ in ch.items}["summary_groups"]

    assert groups("KERNEL_DISPATCH SUMMARY\n") == (True, "group table 'KERNEL_DISPATCH SUMMARY'")
    assert groups("KERNEL_DISPATCH + MEMORY_COPY SUMMARY\n")[0] is False  # no copy record inside the windows


def test_launches_during_a_stream_capture_are_not_judged():
    """A launch between hipStreamBeginCapture and hipStreamEndCapture records a graph node: no kernel record."""
    begin = pc.Api(900, 1, _t(120), _t(120.01), "hipStreamBeginCapture", "HIP_RUNTIME_API_EXT")
    end = pc.Api(901, 1, _t(121), _t(121.01), "hipStreamEndCapture", "HIP_RUNTIME_API_EXT")
    api, gpu = _launches([110])
    cap, _ = _launches([120.2, 120.5], first_id=500)
    got = _judge([*api, begin, *cap, end], gpu)
    assert got["collection_period_launches_exact"] == (
        True,
        "1 launch calls inside the windows, wrong kernel count 0; launches during a stream capture not judged: 2",
    )
    # the capture began before the trace (in an off window): every launch on that thread before its end is captured
    after, after_gpu = _launches([130], first_id=700)
    got = _judge([*cap, end, *after], after_gpu)
    assert got["collection_period_launches_exact"][1].startswith(
        "1 launch calls inside the windows, wrong kernel count 0"
    )
    # without the capture calls the same launches are judged and fail
    assert _judge([*api, *cap], gpu)["collection_period_launches_exact"][0] is False


def test_a_failed_avail_query_is_unknown_not_unsupported(monkeypatch):
    feats = {"pcs_beta": None, "pcs_method": "host_trap", "spm": "one counter"}
    monkeypatch.setattr(fc, "hw", lambda: {"avail_ok": True, "pcs_methods": [], "spm": False})
    assert fc.hw_gaps(feats) == ["pc_sampling_host_trap", "spm"]
    monkeypatch.setattr(
        fc,
        "hw",
        lambda: {
            "avail_ok": True,
            "pcs_methods": [],
            "spm": False,
            "pcs_query_error": "rc 1",
            "spm_query_error": "rc 1",
        },
    )
    assert fc.hw_gaps(feats) == []
