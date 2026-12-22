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
    # the HIP runtime API was traced (launch counts given) but no API record exists: no launch call inside any window
    # is a failure, not a skipped check
    none = _judge([], [], full=10, launch_counts={"hipLaunchKernel": {1}})["collection_period_launches_exact"]
    assert none == (False, "0 launch calls inside the windows, wrong kernel count 0")
    assert "collection_period_launches_exact" not in _judge([], [], full=10, launch_counts=None)
    # HIP API records exist but no launch call lies wholly inside a window (timing): not judged, not a pass of
    # anything (a kernel launched outside is the gpu_outside check's finding)
    api2, gpu2 = _launches([160])
    ok, detail = _judge(api2, gpu2)["collection_period_launches_exact"]
    assert ok is True
    assert detail.startswith("0 launch calls inside the windows: not judged")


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
    # the counter key is used now that its issue is filed: only the counter checks carry it
    assert fc.PERIOD_COUNTER_KEY_FILED
    assert fc.period_known("collection_period_gpu_outside_pmc", "pmc") == fc.PERIOD_COUNTER_KEY
    assert fc.period_known("collection_period_gpu_outside_copy", "pmc") == ""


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


def test_attach_parent_traceback_is_named_not_known():
    """The attach-parent failure of earlier builds was never filed: its traceback only names it in the detail."""
    sig = (
        'Traceback (most recent call last):\n  File "rocprofv3", line 1\n'
        "RuntimeError: 'rocp-bg-attach' thread not found in process 12\n"
    )
    assert fc.attach_parent_signature(sig)
    assert not fc.attach_parent_signature("Traceback (most recent call last):\nValueError: bad option\n")
    assert not fc.attach_parent_signature("'rocp-bg-attach' thread not found\n")  # no traceback: other output
    src = (DRIVERS / "feature_combo_run.py").read_text()
    assert "attach_parent_without_gpu" not in src
    assert "pmc_kernel_trace_period_abort" not in src


def test_known_keys_of_checks_that_ran_are_reported(capsys):
    ch = fc.Checks()
    ch.add("app_exit", True, "rc=0", "spm_unit_refclk_abort")
    ch.add("kfd_csv", False, "0", "kfd_csv_empty")
    ch.add("plain", True, "")
    ch.arm("att_consecutive_reset", "")
    with pytest.raises(fc.Done):
        fc.verdict(FAIL, {}, ch)
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith(fc.RESULT_MARKER))
    res = json.loads(line[len(fc.RESULT_MARKER) :])
    assert res["known_checked"] == ["att_consecutive_reset", "kfd_csv_empty", "spm_unit_refclk_abort"]
    assert res["checks"][0] == ["app_exit", True, "rc=0", ""]  # a passed check carries no key
    v = _result.to_verdict("S7", dict(res, status=PASS, checks=[res["checks"][0]]), rc=0, timed_out=False)
    assert v.checked == {"att_consecutive_reset", "kfd_csv_empty", "spm_unit_refclk_abort"}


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


# ------------------------------------------------------------------------------------------------ exit signatures


def _patch_runner(monkeypatch, tmp_path, run_cmd, gfx="gfx942", klog=None):
    monkeypatch.setattr(fc, "OUT", tmp_path)
    monkeypatch.setattr(fc, "hw", lambda: {"wave_size": 64, "gfx": gfx})
    monkeypatch.setattr(
        fc, "GPUS", [{"index": 0, "node": 1, "gpu_id": 1, "bdf": "0000:01:00.0", "nx": 1, "ses": 1, "arch": gfx}]
    )
    monkeypatch.setattr(fc, "program", lambda name: pathlib.Path("/bin/true"))
    for name, value in (
        ("kmark", lambda: None),
        ("ksince", lambda t: klog),
        ("amdgpu_irqs", lambda: 0),
        ("Sampler", _Sampler),
        ("kfd_left", lambda pids: []),
        ("run_cmd", run_cmd),
    ):
        monkeypatch.setattr(fc, name, value)


def _fake_run(prof_rc, prof_log, hung=0):
    def run_cmd(cmd, env, log_path, **kw):
        prof = fc.RPV3 in cmd
        log_path.write_text(prof_log if prof else "EXPECT k_compute=1100\nDONE\n")
        return dict(
            rc=prof_rc if prof else 0,
            hung=hung if prof else 0,
            timed_out=bool(hung and prof),
            stalled="no output for 900 s" if hung and prof else "",
            stacks=[],
            wall_s=1.0,
            cpu_s=1.0,
            maxrss_mb=1,
            pids=[],
        )

    return run_cmd


def _combo(cid):
    return {c[0]: c for c in [*CATALOG.COMBOS, *((r[0], r[1], r[2], r[3], False) for r in CATALOG.RECIPES)]}[cid]


def _items(cid, ch=None):
    ch = ch or fc.Checks()
    c = _combo(cid)
    assert fc.run_combo(cid, c[1], c[2], "p", 0, {}, ch) == ""
    return {n: (ok, known) for n, ok, _, known in ch.items}, ch


S7_FATAL = "F1212 10:20:30.123456 4242 tool.cpp:123] Invalid input parameter\n"
S5_FATAL = "F1212 10:20:30.123456 4242 att.cpp:88] thread trace: error code 19\n"
RESET_LINE = "[ 10.0] amdgpu 0000:01:00.0: amdgpu: GPU reset begin!"
REFUSAL = "[rocprofv3] Fatal error: --spm-sample-interval-unit refclk_cycles is not supported on gfx942\n"


@pytest.mark.parametrize(
    ("cid", "rc", "hung", "log", "klog", "known"),
    [
        ("S3", 135, 0, "Bus error\n", [RESET_LINE], "att_consecutive_reset"),
        ("S3", 124, 1, "", [RESET_LINE], "att_consecutive_reset"),
        ("S3", 135, 0, "Bus error\n", [], ""),  # SIGBUS without a reset line: new
        ("S3", 139, 0, "", [RESET_LINE], ""),  # SIGSEGV is not this defect
        ("S5", 134, 0, S5_FATAL, [], "att_no_intercept_all_se"),
        ("S5", 124, 1, "SQTT data buffer full, SE(3)\n", [], "att_no_intercept_all_se"),
        ("S5", 135, 0, "", [RESET_LINE], "att_no_intercept_all_se"),
        ("S5", 139, 0, S5_FATAL, [], ""),
        ("S5", 124, 1, "", [], ""),  # a hang without the buffer-full messages: new
        ("S5", 134, 0, "Aborted\n", [], ""),  # an abort without the fatal line: new
        ("S7", 134, 0, S7_FATAL, [], "spm_unit_refclk_abort"),
        ("S7", -6, 0, S7_FATAL, [], "spm_unit_refclk_abort"),
        ("S7", 139, 0, S7_FATAL, [], ""),
        ("S7", 1, 0, "error\n", [], ""),
        ("S2", 134, 0, S7_FATAL, [], ""),  # no key without a filed issue
    ],
)
def test_exit_known_needs_the_defect_signature(cid, rc, hung, log, klog, known):
    assert fc.exit_known(cid, rc, hung, log, klog) == known


@pytest.mark.parametrize(
    ("cid", "rc", "log", "known"),
    [
        ("S2", 139, "Segmentation fault\n", ""),  # the graph-replay SIGSEGV is not the old period abort
        ("S2", 134, "F1212 10:20:30.1 1 x.cpp:1] stable_vector::at\n", ""),
        ("S7", 134, S7_FATAL, "spm_unit_refclk_abort"),
        ("S7", 139, S7_FATAL, ""),
    ],
)
def test_runner_tags_the_exit_only_on_the_signature(monkeypatch, tmp_path, cid, rc, log, known):
    _patch_runner(monkeypatch, tmp_path, _fake_run(rc, log), klog=[])
    items, ch = _items(cid)
    assert items["app_exit"] == (False, known)
    if cid == "S7":
        assert "spm_unit_refclk_abort" in ch.armed


def test_a_crashed_run_keeps_where_it_died(monkeypatch, tmp_path):
    """A run that exits non-zero keeps where it died (stack frames, the SDK's pool release) in the evidence."""
    log = "EXPECT k_compute=1100\n#0 0x1 in rocprofiler::common::container::pool<x>::release()\nSegmentation fault\n"
    _patch_runner(monkeypatch, tmp_path, _fake_run(139, log), klog=[])
    ev: dict = {}
    ch = fc.Checks()
    c = _combo("S2")
    fc.run_combo("S2", c[1], c[2], "p", 0, ev, ch)
    assert "pool<x>::release" in ev["app_crash"]


@pytest.mark.parametrize("cid", ["S5", "S7"])
def test_a_documented_refusal_passes(monkeypatch, tmp_path, cid):
    """rc 1, rocprofv3's refusal message, feat_app never started: PASS, and no output is expected."""
    monkeypatch.setattr(fc, "risky_sets", lambda *a, **k: [])
    _patch_runner(monkeypatch, tmp_path, _fake_run(1, "+ rocprofv3 ...\n" + REFUSAL), klog=[])
    items, ch = _items(cid)
    assert items["app_refused_with_message"] == (True, "")
    assert "app_exit" not in items
    assert not [n for n in items if n.startswith(("output_", "kernel_"))]
    assert not ch.unchecked


@pytest.mark.parametrize(
    ("rc", "log", "why"),
    [
        (1, REFUSAL + "EXPECT k_compute=1100\n", "program_ran(rc1)"),  # refused too late: the program ran
        (134, REFUSAL, "crashed(rc134)"),  # an abort is never a refusal
        (1, "error: something\n", "no_message(rc1)"),
    ],
)
def test_not_a_refusal_is_judged_as_an_exit(monkeypatch, tmp_path, rc, log, why):
    _patch_runner(monkeypatch, tmp_path, _fake_run(rc, log), klog=[])
    ev: dict = {}
    ch = fc.Checks()
    c = _combo("S7")
    assert fc.run_combo("S7", c[1], c[2], "p", 0, ev, ch) == ""
    items = {n: ok for n, ok, _, _ in ch.items}
    assert items["app_exit"] is False
    assert "app_refused_with_message" not in items
    assert ev["refusal_outcome"] == why


def test_s4_crash_with_a_refusal_word_is_not_a_refusal(monkeypatch, tmp_path):
    """S4's own word list accepted any line with 'cannot': an abort that prints one is not a refusal."""
    monkeypatch.setattr(fc, "risky_sets", lambda *a, **k: [])
    monkeypatch.setattr(fc, "pcs_busy_reason", lambda *a: "")
    monkeypatch.setattr(fc, "gpu_procs_on", lambda *a, **k: [])
    log = "hsa error: cannot map the queue\nAborted\n"
    _patch_runner(monkeypatch, tmp_path, _fake_run(134, log), klog=[])
    items, _ = _items("S4")
    assert items["app_exit"] == (False, "")
    assert "app_pcs_pmc_refused_with_message" not in items
    ref = "[rocprofv3] Fatal error: PC sampling is not compatible with --pmc\n"
    _patch_runner(monkeypatch, tmp_path, _fake_run(1, ref), klog=[])
    items, _ = _items("S4")
    assert items["app_pcs_pmc_refused_with_message"] == (True, "")


def test_s3_kernel_log_fault_is_known_only_with_a_reset_line(monkeypatch, tmp_path):
    for klog, known in (([RESET_LINE], "att_consecutive_reset"), (["[1.0] amdgpu 0000:01:00.0: page fault"], "")):
        monkeypatch.setattr(fc, "own_gpu_lines", lambda lines, bdfs, pids: list(lines))
        monkeypatch.setattr(fc, "risky_sets", lambda *a, **k: [])
        _patch_runner(monkeypatch, tmp_path, _fake_run(0, "EXPECT x\n"), klog=klog)
        ch = fc.Checks()
        c = _combo("S3")
        fc.run_combo("S3", c[1], c[2], "p", 0, {}, ch)
        got = {n: (ok, k) for n, ok, _, k in ch.items if n.endswith("_no_gpu_faults")}
        assert got
        assert all(v == (False, known) for v in got.values()), got


# ------------------------------------------------------------------------------------------------ attach target exit

ABORT_LINE = "F1212 1 2 tool.cpp:1] Check failed: ptr != nullptr 'get_code_objects()'\n"


@pytest.mark.parametrize(
    ("rc", "txt", "kids", "ok", "known"),
    [
        (0, "DONE pid=1\n", 0, True, ""),
        (134, "DONE pid=1\n" + ABORT_LINE, 0, False, "attach_exit_during_detach"),
        (-6, "DONE pid=1\n" + ABORT_LINE, 0, False, "attach_exit_during_detach"),
        (134, "DONE pid=1\n", 0, False, ""),  # abort without the defect's own line: new
        (139, "DONE pid=1\n" + ABORT_LINE, 0, False, ""),  # SIGSEGV: new
        (0, "PARENT child=5 exit=0 signal=0\nPARENT child=6 exit=0 signal=0\n", 2, True, ""),
        (
            1,
            ABORT_LINE + "PARENT child=5 exit=0 signal=0\nPARENT child=6 exit=-1 signal=6\n",
            2,
            False,
            "attach_exit_during_detach",
        ),
        (1, "PARENT child=5 exit=0 signal=0\nPARENT child=6 exit=-1 signal=11\n" + ABORT_LINE, 2, False, ""),
        (0, "PARENT child=5 exit=0 signal=0\n", 2, False, ""),  # a child's line is missing
        (139, "PARENT child=5 exit=0 signal=0\nPARENT child=6 exit=0 signal=0\n", 2, False, ""),
        (None, "", 0, False, ""),
    ],
)
def test_attach_target_exit(rc, txt, kids, ok, known):
    got = fc.attach_target_exit(rc, txt, kids)
    assert (got[0], got[2]) == (ok, known), got


@pytest.mark.parametrize(
    ("body", "ok", "known"),
    [
        ("exit 0", True, ""),
        # the children's records may be complete, but a child crashed at exit: new
        ('echo "PARENT child=1 exit=0 signal=0"; echo "PARENT child=2 exit=-1 signal=11"; exit 1', False, ""),
        (
            "echo \"F1212 10:20:30.1 1 tool.cpp:1] Check failed: ptr != nullptr 'get_code_objects()'\"; "
            'echo "PARENT child=1 exit=0 signal=0"; echo "PARENT child=2 exit=-1 signal=6"; exit 1',
            False,
            "attach_exit_during_detach",
        ),
    ],
)
def test_mx7_judges_the_attach_target_exit(monkeypatch, tmp_path, body, ok, known):
    """MX7's target prints DONE before it exits: its exit status and the children's PARENT lines are judged."""
    if body == "exit 0":
        body = 'echo "PARENT child=1 exit=0 signal=0"; echo "PARENT child=2 exit=0 signal=0"; exit 0'
    target = tmp_path / "attach_target"
    target.write_text(f'#!/bin/sh\necho "STEP pid=$$ i=0"\nsleep 1\necho "DONE pid=$$ launched=1"\n{body}\n')
    target.chmod(0o755)
    _patch_runner(monkeypatch, tmp_path, _fake_run(0, "ok\n"), klog=[])
    monkeypatch.setattr(fc, "program", lambda name: target if name == "attach_target" else None)
    monkeypatch.setattr(fc, "sudo_ok", lambda: True)
    monkeypatch.setattr(fc.privileged, "as_root", lambda argv, env: list(argv))
    monkeypatch.setattr(fc.privileged, "run_as_root", lambda *a, **k: None)
    items, ch = _items("MX7")
    assert items["app_target_exit"] == (ok, known)
    assert "attach_exit_during_detach" in ch.armed


# ------------------------------------------------------------------------------------------------ period domains


def _period_cells(d, features, runlog=""):
    ch = fc.Checks()
    fc.check_feat(fc.Out(d), _ctx(d, features, ["csv"]), ch, runlog)
    return {n: (ok, det) for n, ok, det, _ in ch.items}


def test_period_requires_the_api_domains_and_keeps_the_launch_check(tmp_path):
    """Under --collection-period a traced HIP runtime API with no record fails its cell, and the launch check stays
    (it fails with 0 launch calls inside the windows) instead of disappearing."""
    _csv_run(tmp_path, [102 + i for i in range(30)])
    feats = {"hip_runtime_trace": None, "kernel_trace": None, "collection_period": "one period repeated"}
    got = _period_cells(tmp_path, feats)
    assert got["hip_runtime_csv"] == (True, "30 recorded under the period")
    assert got["kernel_csv"][0] is True
    assert got["collection_period_launches_exact_csv"][0] is True
    # the API records are lost: the domain cell and the launch check fail
    (tmp_path / "run_hip_api_trace.csv").write_text("Domain,Function,Thread_Id,Correlation_Id,Start_Timestamp\n")
    got = _period_cells(tmp_path, feats)
    assert got["hip_runtime_csv"] == (False, "0 recorded under the period")
    assert got["collection_period_launches_exact_csv"] == (
        False,
        "0 launch calls inside the windows, wrong kernel count 0",
    )


def test_period_copy_is_required_only_with_a_copy_call_inside_a_window(tmp_path, monkeypatch):
    """feat_app's copies come in one phase that can fall outside every window: a copy record is required under a
    period only when a hipMemcpy call lies inside a window."""
    _csv_run(tmp_path, [102 + i for i in range(30)])
    feats = {"memory_copy_trace": None, "kernel_trace": None, "collection_period": "one period repeated"}
    monkeypatch.setattr(fc, "period_copy_calls", lambda o, ctx: 0)
    got = _period_cells(tmp_path, feats)
    assert got["copy_csv"] == (True, NOT_REQUIRED)
    monkeypatch.setattr(fc, "period_copy_calls", lambda o, ctx: 3)
    assert _period_cells(tmp_path, feats)["copy_csv"] == (False, "0 recorded under the period")


def test_period_copy_stays_required_without_hip_api_records(tmp_path):
    """MX5 traces copies under a period without the HIP API: with no HIP API record the run cannot show that its copies
    fell outside the windows, so a copy record stays required; a hipMemcpy only in an off window does not need one."""
    _csv_run(tmp_path, [102 + i for i in range(30)])
    feats = {"memory_copy_trace": None, "kernel_trace": None, "collection_period": "one period repeated"}
    ok, detail = _period_cells(tmp_path, feats)["copy_csv"]
    assert ok is True
    assert detail.startswith(NOT_REQUIRED)
    (tmp_path / "run_hip_api_trace.csv").unlink()
    (tmp_path / "run_hsa_api_trace.csv").unlink()
    ok, detail = _period_cells(tmp_path, feats)["copy_csv"]
    assert ok is False
    assert detail.startswith("0 recorded under the period; copy phase ")


NOT_REQUIRED = "0 recorded under the period (no copy call or copy phase inside a window: not required)"


def _no_api_run(d, kernels, compute_rows=1000):
    """A run with a window log and kernel rows (name, start ms, end ms) but no HIP or HSA API record (MX5's shape);
    the first k_compute row gets compute_rows - 1 earlier ones at its start (feat_app's 1,000 compute dispatches)."""
    first = next((i for i, (n, _a, _b) in enumerate(kernels) if "k_compute" in n), None)
    if first is not None:
        a = kernels[first][1]
        kernels = kernels[:first] + [(kernels[first][0], a, a)] * (compute_rows - 1) + kernels[first:]
    _csv_run(d, [102])
    (d / "run_hip_api_trace.csv").unlink()
    (d / "run_hsa_api_trace.csv").unlink()
    (d / "run_kernel_trace.csv").unlink()
    if kernels:
        _write_csv(
            d / "run_counter_collection.csv",
            [
                {
                    "Dispatch_Id": i + 1,
                    "Kernel_Name": n,
                    "Counter_Name": "SQ_WAVES",
                    "Counter_Value": 1,
                    "Start_Timestamp": _t(a),
                    "End_Timestamp": _t(b),
                }
                for i, (n, a, b) in enumerate(kernels)
            ],
        )


@pytest.mark.parametrize(
    ("kernels", "required", "evidence"),
    [
        # the enqueue window (last k_compute end + at most 25 ms, cut at the first k_scratch) lies in the off window
        # 150-200 ms: not required
        (
            [("k_compute(float*, int)", 120, 160), ("k_scratch(float*, int)", 175, 176)],
            False,
            "copy phase 60.0..75.0 ms after the first window opened, placed by kernel rows: last k_compute end + at "
            "most 25 ms enqueue window (cut at "
            "the first k_scratch); overlaps windows [none]",
        ),
        # the old wide interval (152..230 ms) reached the window 200-250 ms; the copies' enqueue window (152..177 ms)
        # does not: not required (a copy made after 177 ms is not possible, feat_app enqueues within about 12 ms)
        (
            [("k_compute(float*, int)", 120, 152), ("k_scratch(float*, int)", 230, 231)],
            False,
            "copy phase 52.0..77.0 ms after the first window opened, placed by kernel rows: last k_compute end + at "
            "most 25 ms enqueue window; "
            "overlaps windows [none]",
        ),
        # the enqueue window overlaps the window 200-250 ms: a copy record is required, so 0 copies fail
        (
            [("k_compute(float*, int)", 120, 205), ("k_scratch(float*, int)", 240, 241)],
            True,
            "copy phase 105.0..130.0 ms after the first window opened, placed by kernel rows: last k_compute end + at "
            "most 25 ms enqueue window; "
            "overlaps windows [100.0..150.0]",
        ),
        # a k_compute after the first k_scratch (feat_app's event phase) does not move the copy phase
        (
            [
                ("k_compute(float*, int)", 120, 160),
                ("k_scratch(float*, int)", 190, 191),
                ("k_compute(float*, int)", 210, 211),
            ],
            False,
            "copy phase 60.0..85.0 ms",
        ),
        # no kernel rows (and no API records): nothing shows where the copies were made, so they stay required
        ([], True, "copy phase not placed: no k_compute row before a k_scratch row"),
        # kernel rows without a k_scratch: the phase cannot be placed, required
        ([("k_compute(float*, int)", 120, 160)], True, "copy phase not placed"),
    ],
)
def test_period_copy_phase_from_the_kernel_rows_without_hip_api(tmp_path, kernels, required, evidence):
    """MX5 (counters and copies under a period, no HIP API trace): the copies' enqueue window is placed in time by the
    kernel rows before it (counter collection writes them for every dispatch); copies are required only when that
    window overlaps a window's core, and losing every copy then fails; the cell names the placed phase, the windows it
    overlaps and which records placed it."""
    _no_api_run(tmp_path, kernels)
    feats = {"memory_copy_trace": None, "pmc": "SQ_WAVES", "collection_period": "one period repeated"}
    ok, detail = _period_cells(tmp_path, feats)["copy_csv"]
    assert ok is (not required)
    assert detail.startswith("0 recorded under the period" if required else NOT_REQUIRED)
    assert evidence in detail


@pytest.mark.parametrize(
    ("loop_ms", "required", "evidence"),
    [
        # the loop in the off window 150-200 ms: not required, although the kernel rows' bound would reach 200 ms
        (
            (176, 190),
            False,
            "copy phase 76.0..90.0 ms after the first window opened, placed by feat_app's COPY_ENQUEUE "
            "line (its copy loop); overlaps windows [none]",
        ),
        # the loop runs into the window 200-250 ms: copies made inside it, so 0 copies fail
        (
            (190, 204),
            True,
            "copy phase 90.0..104.0 ms after the first window opened, placed by feat_app's "
            "COPY_ENQUEUE line (its copy loop); overlaps windows [100.0..150.0]",
        ),
        # inside the 1 ms guard of the window's start only: not judged
        ((190, 200.5), False, "overlaps windows [none]"),
    ],
)
def test_copy_enqueue_from_feat_app_line(tmp_path, loop_ms, required, evidence):
    """feat_app prints its copy loop's first call and last return on the records' clock (COPY_ENQUEUE): without HIP
    API records that line places the copies, ahead of the kernel rows' bound."""
    _no_api_run(tmp_path, [("k_compute(float*, int)", 120, 176), ("k_scratch(float*, int)", 260, 261)])
    feats = {"memory_copy_trace": None, "pmc": "SQ_WAVES", "collection_period": "one period repeated"}
    runlog = f"EXPECT k_compute=1100\nCOPY_ENQUEUE begin_ns={_t(loop_ms[0])} end_ns={_t(loop_ms[1])}\nDONE\n"
    ok, detail = _period_cells(tmp_path, feats, runlog)["copy_csv"]
    assert ok is (not required)
    assert evidence in detail


def test_copy_enqueue_lines_of_several_processes_are_joined(tmp_path):
    _no_api_run(tmp_path, [("k_compute(float*, int)", 120, 176), ("k_scratch(float*, int)", 260, 261)])
    feats = {"memory_copy_trace": None, "pmc": "SQ_WAVES", "collection_period": "one period repeated"}
    runlog = f"COPY_ENQUEUE begin_ns={_t(176)} end_ns={_t(180)}\nCOPY_ENQUEUE begin_ns={_t(195)} end_ns={_t(205)}\n"
    ok, detail = _period_cells(tmp_path, feats, runlog)["copy_csv"]
    assert ok is False
    assert (
        "copy phase 76.0..105.0 ms after the first window opened, placed by feat_app's COPY_ENQUEUE line (its copy "
        "loop) x2" in detail
    )


def test_feat_app_prints_its_copy_enqueue_window():
    src = (DRIVERS.parent.parent / "src" / "feat_app.cpp").read_text()
    assert "CLOCK_BOOTTIME" in src
    assert fc.COPY_ENQUEUE_RE.search("COPY_ENQUEUE begin_ns=1 end_ns=2\n")
    assert 'printf("COPY_ENQUEUE begin_ns=%lld end_ns=%lld\\n", copy_beg, copy_end);' in src


def test_copy_enqueue_window_needs_every_compute_row(tmp_path):
    """A missing last k_compute row would move the enqueue window before the copies: with fewer than 1,000 compute
    rows the window is not placed and the copies stay required."""
    _no_api_run(
        tmp_path, [("k_compute(float*, int)", 120, 160), ("k_scratch(float*, int)", 190, 191)], compute_rows=999
    )
    feats = {"memory_copy_trace": None, "pmc": "SQ_WAVES", "collection_period": "one period repeated"}
    ok, detail = _period_cells(tmp_path, feats)["copy_csv"]
    assert (ok, detail) == (
        False,
        "0 recorded under the period; copy phase not placed: 999 of 1000 k_compute rows before the first k_scratch",
    )


@pytest.mark.parametrize(("gfx", "required"), [("gfx1151", False), ("gfx942", True), ("gfx950", True), ("", True)])
def test_copy_enqueue_bound_per_gpu(tmp_path, monkeypatch, gfx, required):
    """The enqueue window's length follows the loop measured on that GPU (Strix Halo 12 ms, others 25 ms): a window
    opening 14 ms after the last k_compute is reached only with the longer bound."""
    monkeypatch.setattr(fc, "hw", lambda: {"gfx": gfx})
    _no_api_run(tmp_path, [("k_compute(float*, int)", 120, 187), ("k_scratch(float*, int)", 260, 261)])
    feats = {"memory_copy_trace": None, "pmc": "SQ_WAVES", "collection_period": "one period repeated"}
    ok, detail = _period_cells(tmp_path, feats)["copy_csv"]
    assert ok is (not required)
    assert f"at most {12 if gfx == 'gfx1151' else 25} ms enqueue window" in detail


def test_copy_evidence_lists_at_most_four_windows():
    wins = pc.parse_log(_log())
    text = fc.copy_evidence(wins, (wins[0].on - 1, wins[-1].on + 2 * MS), "copy rows (execution starts)")
    assert text.endswith("overlaps windows [0.0..50.0, 100.0..150.0, 200.0..250.0]")
    many = [pc.Window(0, None, 0, 0, on=_t(100 + 100 * i), off=_t(150 + 100 * i)) for i in range(6)]
    text = fc.copy_evidence(many, (many[0].on, many[-1].on + 2 * MS), "x")
    assert text.endswith("overlaps windows [0.0..50.0, 100.0..150.0, 200.0..250.0, 300.0..350.0, +2 more]")


def test_copy_cell_evidence_goes_into_the_combo_result(tmp_path):
    """The copy cell's detail (count, placed phase, windows, placing records) is kept for the run's COMBO_RESULT
    evidence; run_combo copies ctx["_period_copy_cell"] into ev["<run>_copy_phase"]."""
    _no_api_run(tmp_path, [("k_compute(float*, int)", 120, 205), ("k_scratch(float*, int)", 240, 241)])
    feats = {"memory_copy_trace": None, "pmc": "SQ_WAVES", "collection_period": "one period repeated"}
    ctx = _ctx(tmp_path, feats, ["csv"])
    ch = fc.Checks()
    fc.check_feat(fc.Out(tmp_path), ctx, ch, "")
    assert ctx["_period_copy_cell"] == (
        "csv: 0 recorded under the period; copy phase 105.0..130.0 ms after the first window opened, placed by kernel "
        "rows: last k_compute end + at "
        "most 25 ms enqueue window; overlaps windows [100.0..150.0]"
    )
    src = (DRIVERS / "feature_combo_run.py").read_text()
    assert 'ev[f"{rname}_copy_phase"] = c3["_period_copy_cell"]' in src


def test_copy_enqueue_window_from_copy_rows_and_evidence():
    copies = [pc.Gpu("copy", _t(205), 1), pc.Gpu("copy", _t(212), 2)]
    phase, by = fc.copy_enqueue_window(copies, [])
    assert (phase, by) == ((_t(205), _t(212)), "copy rows (execution starts)")
    wins = pc.parse_log(_log())
    assert (
        fc.copy_evidence(wins, phase, by)
        == "copy phase 105.0..112.0 ms after the first window opened, placed by copy rows (execution starts); overlaps "
        "windows "
        "[100.0..150.0]"
    )
    assert fc.copy_evidence([], phase, by) == "no window log"


def test_kernel_spans_read_the_rocpd_kernel_rows(tmp_path):
    """MX5 writes rocpd: the kernel rows counter collection writes there place the copy phase."""
    import sqlite3

    db = sqlite3.connect(tmp_path / "run_results.db")
    db.execute("create table kernels (name text, start integer, end integer)")
    db.executemany(
        "insert into kernels values (?, ?, ?)", [("k_compute(float*, int)", 1, 5), ("k_scratch(float*, int)", 9, 10)]
    )
    db.commit()
    db.close()
    spans = fc.kernel_spans(fc.Out(tmp_path), ["rocpd"])
    assert fc.copy_phase(spans) == (5, 9)


def test_copy_phase_and_core_overlap():
    assert fc.copy_phase([("k_compute", 1, 5), ("k_scratch", 9, 10), ("k_compute", 20, 21)]) == (5, 9)
    assert fc.copy_phase([("k_scratch", 9, 10)]) is None
    wins = pc.parse_log(_log())
    assert fc.overlaps_core(wins, _t(160), _t(190)) is False
    assert fc.overlaps_core(wins, _t(160), _t(205)) is True
    assert fc.overlaps_core(wins, _t(240), _t(260)) is True


def test_period_report_only_domains_say_so(tmp_path):
    _csv_run(tmp_path, [102 + i for i in range(30)])
    (tmp_path / "run_marker_api_trace.csv").write_text("Domain,Function\n")
    feats = {"marker_trace": None, "kernel_trace": None, "collection_period": "one period repeated"}
    got = _period_cells(tmp_path, feats)
    assert got["marker_csv"] == (True, "0 recorded under the period (report-only under a period)")
    # without the HIP runtime API there is nothing to tie launches to: no launch check
    assert "collection_period_launches_exact_csv" not in got
