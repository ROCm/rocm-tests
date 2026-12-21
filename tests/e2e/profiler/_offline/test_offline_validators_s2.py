# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline tests for the S2 validators: ``amd_log``, ``att``, ``csv_out``, ``json_out``, ``rocpd`` (no GPU).

Run: ``pytest tests/e2e/profiler/_offline/test_offline_validators_s2.py -m hw.cpu_only --no-gpu``.
"""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3

import pytest

from tests.common.profiler.node_helper import trace_records
from tests.common.profiler.validators import amd_log, att, csv_out, json_out, perfetto, rocpd
from tests.common.profiler.validators.base import Checks
from tests.common.profiler.verdict import FAIL, PASS

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]


# ---------------------------------------------------------------------------------------------------------------------
# amd_log
# ---------------------------------------------------------------------------------------------------------------------


def test_validate_amd_log_clean_and_errors(tmp_path: Path):
    clean = tmp_path / "clean.log"
    clean.write_text("info: everything ok\n")
    assert amd_log.validate_amd_log(clean) == set()

    dirty = tmp_path / "dirty.log"
    dirty.write_text(
        "start\nerr HW Exception on SE 0\nerr GPU Hang detected\nFAILED: dispatch timeout\nring_buffer: munmap failed\n"
    )
    errs = amd_log.validate_amd_log(dirty)
    assert any("HW Exception" in e for e in errs)
    assert any("GPU Hang" in e for e in errs)
    assert any("FAILED:" in e for e in errs)
    assert any("ring_buffer: munmap failed" in e for e in errs)

    assert amd_log.validate_amd_log(tmp_path / "missing.log") == {"Failed to read the AMD log level output file"}


def test_extract_result_paths_and_guids(tmp_path: Path):
    log = tmp_path / "amd.log"
    log.write_text(
        "Opened result file: /tmp/out/b.db (UUID=1111-2222)\n"
        "Opened result file: /tmp/out/a.csv (UUID=3333-4444)\n"
        "Opened result file: /tmp/out/a.csv (UUID=3333-4444)\n"
    )
    assert amd_log.extract_result_file_paths(log) == ["/tmp/out/a.csv", "/tmp/out/b.db"]
    assert amd_log.extract_guids_from_log(log) == {
        "/tmp/out/b.db": "1111-2222",
        "/tmp/out/a.csv": "3333-4444",
    }


def test_crash_rccl_and_profiler_fatal_checks():
    c = Checks("log")
    assert amd_log.check_for_crashes("all good", checks=c) is True
    assert amd_log.check_for_rccl_errors("all good", checks=c) is True
    assert amd_log.check_for_profiler_fatals("all good", checks=c) is True
    assert c.verdict().status == PASS

    c2 = Checks("bad-log")
    assert amd_log.check_for_crashes("oops SIGSEGV and core dumped", checks=c2) is False
    assert amd_log.check_for_rccl_errors("NCCL ERROR: ring broken", checks=c2) is False
    assert amd_log.check_for_profiler_fatals("Check failed: info && ctx", checks=c2) is False
    assert c2.verdict().status == FAIL
    assert len(c2.findings) == 4


# ---------------------------------------------------------------------------------------------------------------------
# att
# ---------------------------------------------------------------------------------------------------------------------


def _make_att_tree(root: Path, *, wave_begin: int = 100, wave_end: int = 200, include_results: bool = True) -> Path:
    ui = root / "ui_output_agent_0_dispatch_1"
    ui.mkdir(parents=True)
    wave_name = "se0_sm0_sl0_wv0.json"
    manifest = {"wave_filenames": {"0": {"0": {"0": {"0": [wave_name, 100, 200]}}}}}
    (ui / "filenames.json").write_text(json.dumps(manifest))
    wave = {"wave": {"begin": wave_begin, "end": wave_end, "instructions": [{"pc": 0}]}}
    (ui / wave_name).write_text(json.dumps(wave))

    host = root / "node01"
    host.mkdir()
    raw = host / "1234_shader_engine_0_1.att"
    raw.write_bytes(b"ATT")
    results = host / "1234_results.json"
    if include_results:
        payload = {"rocprofiler-sdk-tool": [{"strings": {"att_filenames": [raw.name]}}]}
        results.write_text(json.dumps(payload))
    return results


def test_att_valid_payload_passes(tmp_path: Path):
    results = _make_att_tree(tmp_path)
    assert len(att.find_ui_output_dirs(tmp_path)) == 1
    assert att.count_wave_files(tmp_path) == 1
    assert len(att.find_raw_att_files(tmp_path)) == 1

    c = Checks("att")
    assert att.validate_att_payload(tmp_path, c, label="cycle1", results_json_path=results) is True
    assert c.verdict().status == PASS


def test_att_missing_dirs_and_bad_wave_timestamps(tmp_path: Path):
    empty = tmp_path / "empty"
    empty.mkdir()
    c_empty = Checks("att")
    assert att.validate_att_payload(empty, c_empty, label="c0") is False
    assert "No ui_output_agent_* directory" in c_empty.findings[0].detail

    bad = tmp_path / "bad"
    results = _make_att_tree(bad, wave_begin=100, wave_end=999)
    c_bad = Checks("att")
    assert att.validate_att_payload(bad, c_bad, results_json_path=results) is False
    assert any("timestamps disagree" in f.detail for f in c_bad.findings)


def test_att_unresolved_results_json_entry_fails(tmp_path: Path):
    results = _make_att_tree(tmp_path, include_results=False)
    results.write_text(json.dumps({"rocprofiler-sdk-tool": [{"strings": {"att_filenames": ["ghost.att"]}}]}))
    c = Checks("att")
    assert att.validate_att_payload(tmp_path, c, results_json_path=results) is False
    assert any("do not resolve on disk" in f.detail for f in c.findings)


# ---------------------------------------------------------------------------------------------------------------------
# csv_out
# ---------------------------------------------------------------------------------------------------------------------

KERNEL_HEADER = "Dispatch_Id,Kernel_Name,Agent_Id,Start_Timestamp,End_Timestamp\n"


def _write(p: Path, text: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def test_csv_kernel_trace_valid_and_counted_by_trace_records(tmp_path: Path):
    f = _write(tmp_path / "host" / "1_kernel_trace.csv", KERNEL_HEADER + "1,vec_add,1,10,20\n2,vec_add,1,30,40\n")
    c = Checks("csv")
    assert csv_out.check_csv_file(f, c) is True
    assert csv_out.check_csv_output(tmp_path, c) is True
    assert c.verdict().status == PASS
    # the count comes from trace_records (node side); the validator only checks structure
    assert trace_records.records(tmp_path, formats=("csv",))["csv"]["kernel"] == 2


def test_csv_kernel_trace_defects_fail(tmp_path: Path):
    cases = {
        "missing column": ("Dispatch_Id,Kernel_Name,Start_Timestamp,End_Timestamp\n1,k,1,2\n", "missing columns"),
        "reversed time": (KERNEL_HEADER + "1,k,1,20,10\n", "Start_Timestamp > End_Timestamp"),
        "dispatch zero": (KERNEL_HEADER + "0,k,1,10,20\n", "Dispatch_Id <= 0"),
        "no rows": (KERNEL_HEADER, "no data rows"),
    }
    for label, (text, needle) in cases.items():
        f = _write(tmp_path / label.replace(" ", "_") / "1_kernel_trace.csv", text)
        c = Checks(label)
        assert csv_out.check_csv_file(f, c) is False, label
        assert any(needle in x.detail for x in c.findings), (label, [x.detail for x in c.findings])


def test_csv_counter_values_must_be_numeric(tmp_path: Path):
    header = "Dispatch_Id,Kernel_Name,Counter_Name,Counter_Value\n"
    good = _write(tmp_path / "g" / "1_counter_collection.csv", header + "1,k,SQ_WAVES,12.5\n")
    bad = _write(tmp_path / "b" / "1_counter_collection.csv", header + "1,k,SQ_WAVES,oops\n")
    c = Checks("counter")
    assert csv_out.check_csv_file(good, c) is True
    assert csv_out.check_csv_file(bad, c) is False
    assert any("non-numeric Counter_Value" in f.detail for f in c.findings)


def test_csv_unknown_kind_is_not_checked(tmp_path: Path):
    f = _write(tmp_path / "1_agent_info.csv", "Node_Id,Domain\n0,ROCP\n")
    c = Checks("agent")
    assert csv_out.check_csv_file(f, c) is True
    assert c.findings == []


# ---------------------------------------------------------------------------------------------------------------------
# json_out
# ---------------------------------------------------------------------------------------------------------------------


def _results(tmp_path: Path, tools, name: str = "1234_results.json") -> Path:
    p = tmp_path / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"rocprofiler-sdk-tool": tools}))
    return p


def test_json_valid_single_process(tmp_path: Path):
    f = _results(tmp_path, [{"agents": [{"id": 1}], "metadata": {"pid": 1234}}])
    c = Checks("json")
    assert json_out.check_json_results(f, c) is True
    assert json_out.check_json_output(tmp_path, c) is True
    assert c.verdict().status == PASS


def test_json_defects_fail(tmp_path: Path):
    two = _results(tmp_path / "two", [{"agents": [1], "metadata": {"pid": 1}}] * 2)
    no_agents = _results(tmp_path / "noag", [{"agents": [], "metadata": {"pid": 1}}])
    pid_zero = _results(tmp_path / "pid", [{"agents": [1], "metadata": {"pid": 0}}])
    pid_bool = _results(tmp_path / "bool", [{"agents": [1], "metadata": {"pid": True}}])
    for path, needle in (
        (two, "2 process elements"),
        (no_agents, "agents has 0 entries"),
        (pid_zero, "metadata.pid = 0"),
        (pid_bool, "metadata.pid = True"),
    ):
        c = Checks(path.name)
        assert json_out.check_json_results(path, c) is False, path
        assert any(needle in f.detail for f in c.findings), [f.detail for f in c.findings]


def test_json_unparsable_file_fails(tmp_path: Path):
    bad = tmp_path / "1_results.json"
    bad.write_text("{not json")
    c = Checks("json")
    assert json_out.check_json_results(bad, c) is False
    assert c.findings[0].check == "json parses"


def test_json_counts_match_trace_records(tmp_path: Path):
    tool = {
        "agents": [{"id": 1}],
        "metadata": {"pid": 9},
        "buffer_records": {"kernel_dispatch": [{}, {}, {}]},
    }
    _results(tmp_path, [tool])
    assert json_out.check_json_output(tmp_path, Checks("json")) is True
    assert trace_records.records(tmp_path, formats=("json",))["json"]["kernel"] == 3


# ---------------------------------------------------------------------------------------------------------------------
# rocpd
# ---------------------------------------------------------------------------------------------------------------------

ROCPD_SCHEMA = (
    "create table processes (id integer);"
    "create table kernels (id integer, start integer, end integer);"
    "create table kernel_symbols (id integer);"
    "create table code_objects (id integer);"
)


def _db(path: Path, script: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as db:
        db.executescript(script)
    return path


def test_rocpd_valid_database_passes(tmp_path: Path):
    db = _db(
        tmp_path / "ok" / "r.db",
        ROCPD_SCHEMA
        + "insert into processes values (1);"
        + "insert into kernels values (1, 10, 20);"
        + "insert into kernel_symbols values (1);"
        + "insert into code_objects values (1);",
    )
    c = Checks("rocpd")
    assert rocpd.check_rocpd_db(db, c) is True
    assert rocpd.check_rocpd_output(tmp_path, c) is True
    assert c.verdict().status == PASS
    assert trace_records.records(tmp_path, formats=("rocpd",))["rocpd"]["kernel"] == 1


def test_rocpd_defects_fail(tmp_path: Path):
    no_processes = _db(tmp_path / "np" / "r.db", ROCPD_SCHEMA + "insert into kernels values (1, 1, 2);")
    no_symbols = _db(
        tmp_path / "ns" / "r.db",
        ROCPD_SCHEMA + "insert into processes values (1);insert into kernels values (1, 1, 2);",
    )
    reversed_ts = _db(
        tmp_path / "rt" / "r.db",
        ROCPD_SCHEMA
        + "insert into processes values (1);insert into kernels values (1, 30, 20);"
        + "insert into kernel_symbols values (1);insert into code_objects values (1);",
    )
    for path, needle in (
        (no_processes, "processes has 0 rows"),
        (no_symbols, "kernel_symbols is empty"),
        (reversed_ts, "1 kernel rows with start > end"),
    ):
        c = Checks(path.name)
        assert rocpd.check_rocpd_db(path, c) is False, path
        assert any(needle in f.detail for f in c.findings), [f.detail for f in c.findings]


def test_rocpd_half_written_file_fails(tmp_path: Path):
    empty = tmp_path / "e" / "r.db"
    empty.parent.mkdir(parents=True)
    empty.write_bytes(b"")  # a 0-byte database has no rocpd schema
    c = Checks("rocpd")
    assert rocpd.check_rocpd_db(empty, c) is False
    assert "no rocpd table or view" in c.findings[0].detail


# ---------------------------------------------------------------------------------------------------------------------
# perfetto
# ---------------------------------------------------------------------------------------------------------------------


def _fake_tp(tmp_path: Path, body: str) -> Path:
    tp = tmp_path / "fake_tp.sh"
    tp.write_text("#!/bin/sh\n" + body)
    tp.chmod(0o755)
    return tp


def test_perfetto_valid_trace_and_categories(tmp_path: Path):
    tp = _fake_tp(
        tmp_path,
        'case "$2" in\n'
        '  *"DISTINCT category"*) printf "category\\nkernel\\nhip_api\\n" ;;\n'
        '  *) printf "n,neg\\n12,0\\n" ;;\n'
        "esac\n",
    )
    trace = tmp_path / "r.pftrace"
    trace.write_bytes(b"\x0a\x02hi")
    c = Checks("pf")
    assert perfetto.check_perfetto_output(tmp_path, c, tp_path=tp, required_categories=["kernel", "hip_api"]) is True
    assert c.verdict().status == PASS


def test_perfetto_defects_and_missing_categories_fail(tmp_path: Path):
    tp = _fake_tp(
        tmp_path,
        'case "$2" in\n'
        '  *"DISTINCT category"*) printf "category\\nhip_api\\n" ;;\n'
        '  *) printf "n,neg\\n3,2\\n" ;;\n'
        "esac\n",
    )
    trace = tmp_path / "r.proto"
    trace.write_bytes(b"\x0a\x02hi")
    c = Checks("pf")
    assert perfetto.check_perfetto_trace(trace, c, tp_path=tp, min_slices=5, required_categories=["kernel"]) is False
    details = [f.detail for f in c.findings]
    assert any("3 slices, expected >= 5" in d for d in details)
    assert any("2 slices with dur < 0" in d for d in details)
    assert any("missing categories ['kernel']" in d for d in details)


def test_perfetto_unavailable_processor_fails_cleanly(tmp_path: Path):
    trace = tmp_path / "r.pftrace"
    trace.write_bytes(b"\x0a\x02hi")
    c = Checks("pf")
    assert perfetto.check_perfetto_trace(trace, c, tp_path=tmp_path / "no_such_tp") is False
    assert c.findings[0].check == "perfetto query"
