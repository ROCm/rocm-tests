# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the feature-coverage oracles for thread-trace data, kernel rename, the --sdk-soversion control,
the system Perfetto backend split, the ROCTx library source and the missing-tool rule of the coverage cases. No GPU
required."""

from __future__ import annotations

import pathlib
import sqlite3
import sys
import types

import pytest

from tests.e2e.profiler.coverage import _lab, _oracles as o
from tests.e2e.profiler.coverage._all import CASES

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

SUB = pathlib.Path(__file__).resolve().parents[1]
DRIVERS = SUB / "drivers"
if str(DRIVERS) not in sys.path:
    sys.path.insert(0, str(DRIVERS))

import labcommon  # noqa: E402

CASE = {c.sid: c for c in CASES}


def _line(cfg: str, files: str, kernels: str = "") -> str:
    return f"feat {cfg} rc=0 wall_s=0.5 files[{files}] kernels[{kernels}] errors=0 done=True\n"


# ----------------------------------------------------------------------------- thread-trace files with data


def test_empty_thread_trace_files_fail_fc_08_and_cb_05():
    stats = "stats_ui_output_agent_1_dispatch_2.csv:5"
    empty = (
        _line("att", f"se0.att:0KB {stats}")
        + _line("att_nodetail", "se0.att:0KB")
        + _line("att_perfcounters", "se0.att:0KB")
    )
    v, ev = o.feat_oracle("fc_08")(empty)
    assert v == "FAIL"
    assert ev["att"] != "ok"
    assert ev["att_nodetail"] != "ok"
    full = (
        _line("att", f"se0.att:12KB {stats}")
        + _line("att_nodetail", "se0.att:3KB")
        + _line("att_perfcounters", "se0.att:1KB")
    )
    assert o.feat_oracle("fc_08")(full)[0] == "PASS"
    cb = _line("c_att_kt", "se0.att:0KB results.db:memory_copies=400") + _line(
        "c_att_pmc", "se0.att:0KB results.db:rocpd_pmc_event=9"
    )
    assert o.feat_oracle("cb_05")(cb)[0] == "FAIL"
    assert o.feat_oracle("cb_05")(cb.replace(":0KB", ":7KB"))[0] == "PASS"


# ----------------------------------------------------------------------------- kernel rename


def test_rename_needs_the_renamed_kernels(tmp_path):
    marker = "marker_api_trace.csv:7 MARKER_CORE_RANGE_API:7"
    kept = _line("rename", f"results.db:regions=MARKER_CORE_RANGE_API:7 {marker}", "k_compute=1100 k_scratch=50")
    assert o.feat_oracle("fc_04")(kept + _line("include", "x", "k_graph=800"))[1]["rename"] != "ok"
    renamed = "results.db:renamed=phase_compute:1000/phase_events:100/phase_scratch:50,regions=MARKER_CORE_RANGE_API:7"
    good = _line("rename", f"{renamed} {marker}")
    assert o.feat_oracle("fc_04")(good)[1]["rename"] == "ok"
    pmc_kept = _line("c_pmc_marker_rename", "results.db:rocpd_pmc_event=9,regions=MARKER:7")
    assert o.feat_oracle("cb_02")(pmc_kept)[1]["c_pmc_marker_rename"] != "ok"
    pmc_csv = _line(
        "c_pmc_marker_rename",
        "results.db:rocpd_pmc_event=9,regions=MARKER:7",
        "phase_compute=1000 " "phase_events=100 phase_scratch=50",
    )
    assert o.feat_oracle("cb_02")(pmc_csv)[1]["c_pmc_marker_rename"] == "ok"
    # the driver's summary reads the rename from the kernels' region
    db = tmp_path / "out" / "run_results.db"
    db.parent.mkdir()
    c = sqlite3.connect(db)
    c.executescript(
        "CREATE TABLE kernels(name TEXT, region TEXT);"
        "INSERT INTO kernels VALUES ('k_compute', 'phase_compute'), ('k_compute', 'phase_compute'),"
        "('k_scratch', 'phase_scratch'), ('k_graph', 'k_graph');"
        "CREATE TABLE regions(category TEXT);"
    )
    c.commit()
    c.close()
    s = labcommon.feat_summary(tmp_path / "out", tmp_path / "none.log")
    assert "renamed=phase_compute:2/phase_scratch:1" in s


# ----------------------------------------------------------------------------- --sdk-soversion control


def test_opt06_judges_the_valid_soversion_control():
    ok = "opt {n} rc=0 files=[kernel_trace.csv:10]"
    res = {
        "preload": "opt preload rc=0 note=[PRELOAD_PROBE_LOADED]",
        **{n: ok.format(n=n) for n in ("sdk_version_bad", "sdk_soversion_bad", "sdk_soversion_1")},
    }
    assert o.opt06(res)[0] == "PASS"
    res["sdk_soversion_1"] = "opt sdk_soversion_1 rc=134 files=[] note=[]"
    v, ev = o.opt06(res)
    assert v == "FAIL"
    assert "sdk_soversion_1" in ev["new"]
    del res["sdk_soversion_1"]
    v, ev = o.opt06(res)
    assert v == "FAIL"
    assert ev["sdk_soversion_1"] == "not_run"


# ----------------------------------------------------------------------------- system Perfetto backend


def test_fc_09_passes_only_on_what_ran_and_the_system_backend_is_its_own_case():
    assert "perfetto_system" not in o.FEAT["fc_09"]
    assert set(o.FEAT["fc_09b"]) == {"perfetto_system"}
    assert CASE["fc_09b"].ci == "weekly"
    assert CASE["fc_09b"].id == "rpo_114_fc_09b"
    v, ev = o.feat_oracle("fc_09b")("feat perfetto_system skipped=no_tool(traced_or_tracebox_not_installed)\n")
    assert v == "SKIP_NO_TOOL"
    assert "traced" in ev["reason"]
    assert _lab.to_verdict(CASE["fc_09b"], v, ev).status == "BLOCKED"


# ----------------------------------------------------------------------------- ROCTx library of the build under test


def test_t22_takes_roctx_only_from_the_build_under_test():
    src = (DRIVERS / "torch_window_api.py").read_text()
    assert "/opt/rocm" not in src
    assert "_rocm_sdk" not in src
    assert "ROCTX_LIBRARY_MISSING" in src
    text = "window mode=none opts=[] rc=0 kernels=240\nwindow roctx_library_missing=1\n"
    v, ev = o.t22(text)
    assert v == "INFRA_ERROR"
    assert "ROCm build under test" in ev["reason"]


# ----------------------------------------------------------------------------- the missing-tool rule


def test_case_tools_of_the_rocm_build_are_infra_error_node_tools_blocked():
    def ctx(missing):
        return types.SimpleNamespace(
            sh=lambda cmd: types.SimpleNamespace(
                ok=not any(f"command -v '{m}'" in cmd or f"command -v {m}" in cmd for m in missing)
            ),
            node=types.SimpleNamespace(rock_dir="/r"),
        )

    assert _lab.missing_tools(ctx(["rocgdb"]), ("rocgdb",)) == ["rocgdb"]
    assert "rocgdb" in _lab.ROCK_TOOLS
    assert "all_reduce_perf" in _lab.TESTS_PACKAGE_TOOLS  # only a -tests build ships it: UNSUPPORTED
    assert "bpftrace" not in _lab.ROCK_TOOLS | _lab.TESTS_PACKAGE_TOOLS


def test_ob08_missing_debug_agent_is_infra_error():
    v, _ev = o.g_tools("tools debug_agent_missing lib=/r/lib/librocm-debug-agent.so\n")
    assert v == "INFRA_ERROR"
