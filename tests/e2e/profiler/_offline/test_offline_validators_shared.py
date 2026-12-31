# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline tests of the helpers shared by the rocprofv3, rocprof-sys and rocprof-compute validators (no GPU).

Covers ``validators/assertions.py``, ``validators/gates.py`` and ``FailureReport`` / ``Checks.execution_failed`` of
``validators/base.py``. ``test_helpers_work_on_each_suite_layout`` runs the same checks on the output layout of each of
the three tools. Run: ``pytest tests/e2e/profiler -m hw.cpu_only --no-gpu``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.common.profiler.validators import assertions as asserts, gates
from tests.common.profiler.validators.base import IMPORTANT_ENV_KEYS, Checks, FailureReport
from tests.common.profiler.verdict import FAIL, PASS, UNSUPPORTED, outcome

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

# hardware profiles shaped like ``profiler_node.py hw-profile`` output
GFX950 = {
    "gfx": "gfx950",
    "family": "cdna",
    "avail_ok": True,
    "pcs_methods": ["host_trap", "stochastic"],
    "spm": True,
    "att": True,
    "xnack": True,
    "counters": ["SQ_WAVES", "TCC_HIT", "TCC_MISS"],
}
GFX90A = {
    "gfx": "gfx90a",
    "avail_ok": True,
    "pcs_methods": [],
    "spm": False,
    "att": False,
    "xnack": True,
    "counters": ["SQ_WAVES"],
}
RDNA = {
    "gfx": "gfx1100",
    "avail_ok": True,
    "pcs_methods": [],
    "spm": False,
    "att": True,
    "counters": ["SQ_WAVES", "GL2C_HIT"],
}
UNREAD = {"gfx": "gfx942", "avail_ok": False, "counters": []}


# ---------------------------------------------------------------------------------------------------------------------
# FailureReport / Checks.execution_failed
# ---------------------------------------------------------------------------------------------------------------------


def test_environment_keys_cover_both_suites():
    need = {
        "HIP_VISIBLE_DEVICES",  # rocprofv3 multi-GPU
        "ROCR_VISIBLE_DEVICES",
        "HIPFILE_TEST_DIR",  # rocprof-sys hipFile
        "ROCP_TOOL_ATTACH",  # attach
        "ROCPROF_ATTACH_TOOL_LIBRARY",
        "ROCM_DEVICE_LIB_PATH",
    }
    assert need <= set(IMPORTANT_ENV_KEYS)
    assert len(IMPORTANT_ENV_KEYS) == len(set(IMPORTANT_ENV_KEYS))


def test_failure_report_from_run_filters_env_and_cuts_output(monkeypatch):
    monkeypatch.setenv("SECRET_TOKEN", "s3cret")
    monkeypatch.setenv("ROCM_PATH", "/opt/rocm")
    out = "x" * 2000 + "\nlast line"
    r = FailureReport.from_run("execution", "rocprofv3 -- ./app", 3, out, cwd="/work", env={"HIP_VISIBLE_DEVICES": "1"})
    assert r.env["HIP_VISIBLE_DEVICES"] == "1"
    assert r.env["ROCM_PATH"] == "/opt/rocm"
    assert "SECRET_TOKEN" not in r.env
    assert len(r.output_tail) == 500
    assert r.output_tail.endswith("last line")


def test_failure_report_format_has_every_section():
    r = FailureReport("execution", "tool --x", "/work", {"PATH": "/bin"}, 2, "a\nb", ["boom"])
    text = r.format_report()
    for part in (
        "Phase: execution",
        "Command: tool --x",
        "Cwd: /work",
        "Env: PATH=/bin",
        "Exit code: 2",
        "  | a",
        "  | b",
        "  - boom",
    ):
        assert part in text
    assert FailureReport("setup").format_report() == "Phase: setup"


def test_failure_report_summarize_errors():
    assert FailureReport.summarize_errors([]) == ""
    assert FailureReport.summarize_errors(["a"]) == "a"
    assert FailureReport.summarize_errors(["a", "b", "c"]) == "a (+2 more)"


def test_checks_execution_failed_records_the_report():
    c = Checks("run", known={"hang": "a hang"})
    rep = FailureReport.from_run("execution", "tool", 124, "timed out")
    assert c.option("profiled").execution_failed(rep) is False
    f = c.findings[0]
    assert f.where == "run"
    assert f.check == "profiled > command exit"
    assert "Exit code: 124" in f.detail
    assert c.execution_failed(rep, known="hang") is False
    assert c.findings[1].known == "hang"
    with pytest.raises(KeyError):
        c.execution_failed(rep, known="nope")
    assert c.verdict().status == FAIL


# ---------------------------------------------------------------------------------------------------------------------
# assertions
# ---------------------------------------------------------------------------------------------------------------------


def test_file_checks(tmp_path: Path):
    f = tmp_path / "a.csv"
    f.write_text("abc")
    empty = tmp_path / "e.csv"
    empty.write_text("")
    c = Checks("dir")
    assert asserts.check_file_exists(f, checks=c)
    assert asserts.check_file_exists(f, min_size=3, checks=c)
    assert not asserts.check_file_exists(f, min_size=4, checks=c)
    assert not asserts.check_file_exists(tmp_path / "missing", checks=c)
    assert asserts.check_file_nonempty(f, checks=c)
    assert not asserts.check_file_nonempty(empty, checks=c)
    details = [x.detail for x in c.findings]
    assert details[0].startswith("File too small")
    assert "(3 bytes, expected >= 4)" in details[0]
    assert details[1].startswith("File does not exist")
    assert details[2].startswith("File too small")
    assert c.passed == 3


def test_checks_are_optional(tmp_path: Path):
    assert asserts.check_file_exists(tmp_path / "missing") is False
    assert asserts.check_regex_in_text("abc", "b") is True
    assert asserts.check_json_has_keys({"a": 1}, ["b"]) is False


def test_files_match_pattern(tmp_path: Path):
    for n in ("1_kernel_trace.csv", "2_kernel_trace.csv", "1_agent_info.csv"):
        (tmp_path / n).write_text("x")
    c = Checks("dir")
    assert asserts.check_files_match_pattern(tmp_path, "*_kernel_trace.csv", min_count=2, checks=c)
    assert not asserts.check_files_match_pattern(tmp_path, "*_kernel_trace.csv", min_count=3, checks=c)
    assert not asserts.check_files_match_pattern(tmp_path, "*.pftrace", checks=c)
    assert "found 2" in c.findings[0].detail
    assert "found 0" in c.findings[1].detail


def test_find_output_files(tmp_path: Path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.proto").write_text("x")
    (tmp_path / "a.pftrace").write_text("x")
    (tmp_path / ".hidden.proto").write_text("x")
    (tmp_path / "c.db").write_text("x")
    assert [Path(p).name for p in asserts.find_trace_files(tmp_path)] == ["a.pftrace", "b.proto"]
    assert [Path(p).name for p in asserts.find_rocpd_files(tmp_path)] == ["c.db"]
    assert asserts.find_output_files(tmp_path, ".db") == asserts.find_rocpd_files(tmp_path)
    assert asserts.find_output_files(tmp_path / "nope", ".db") == []


def test_regex_json_and_events():
    c = Checks("x")
    assert asserts.check_regex_in_text("kernel_trace done", r"kernel_\w+", checks=c)
    assert not asserts.check_regex_in_text("nothing", r"kernel", checks=c)
    assert asserts.check_regex_in_text("nothing", r"kernel", must_match=False, checks=c)
    assert not asserts.check_regex_in_text("kernel", r"kernel", must_match=False, checks=c)
    assert asserts.check_json_has_keys({"a": 1, "b": 2}, ["a", "b"], checks=c)
    assert not asserts.check_json_has_keys({"a": 1}, ["a", "b", "c"], checks=c)
    ev = [{"cat": "kernel", "name": "k"}, {"cat": "cpu_op", "name": "op"}]
    assert asserts.check_events_have_category(ev, "kernel", checks=c)
    assert not asserts.check_events_have_category(ev, "gpu_memcpy", checks=c)
    assert [f.detail for f in c.findings] == [
        "Pattern 'kernel' not found in text",
        "Pattern 'kernel' unexpectedly found in text",
        "Missing keys in JSON data: ['b', 'c']",
        "No events found with category 'gpu_memcpy'",
    ]


def test_mangled_names_accept_kernel_descriptors():
    c = Checks("x")
    ok = [{"name": "vec_add(float*)"}, {"name": "_Z6kernelPf.kd"}, {"name": 7}, {}]
    assert asserts.check_no_mangled_names(ok, checks=c)
    bad = [*ok, {"name": "_Z6kernelPf"}, {"name": "_Z3fooi"}, {"name": "_Z1bv"}, {"name": "_Z1cv"}]
    assert not asserts.check_no_mangled_names(bad, checks=c)
    d = c.findings[0].detail
    assert "Found 4 unexpected mangled names" in d
    assert "1 AMDGPU kernel-descriptor (.kd) symbols accepted" in d
    assert asserts.check_no_mangled_names([{"label": "_Z1av"}], name_key="other")


def test_proto_contains(tmp_path: Path):
    f = tmp_path / "t.pftrace"
    f.write_bytes(b"\x00\x01hipLaunchKernel\x02\x03vec_add\x00")
    c = Checks("trace")
    assert asserts.check_proto_contains(f, ["hipLaunchKernel", "vec_add"], checks=c)
    assert asserts.check_proto_contains(f, "vec_add", checks=c)
    assert not asserts.check_proto_contains(f, ["vec_add", "no_such_name"], checks=c)
    assert asserts.check_proto_contains(f, ["no_such_name"], must_match=False, checks=c)
    assert not asserts.check_proto_contains(f, ["vec_add", "x"], must_match=False, checks=c)
    assert not asserts.check_proto_contains(tmp_path / "missing", "a", checks=c)
    assert not asserts.check_proto_contains(tmp_path, "a", checks=c)  # a directory: unreadable
    d = [x.detail for x in c.findings]
    assert d[0] == "Expected name(s) not found in t.pftrace: ['no_such_name']"
    assert d[1] == "Unexpected name(s) found in t.pftrace: ['vec_add']"
    assert d[2].startswith("File does not exist")
    assert d[3].startswith("Could not read")


@pytest.mark.parametrize("chunk", [1, 2, 3, 7, 16])
def test_names_in_file_finds_a_name_across_chunk_boundaries(tmp_path: Path, monkeypatch, chunk):
    monkeypatch.setattr(asserts, "_SCAN_CHUNK", chunk)
    f = tmp_path / "t.proto"
    f.write_bytes(b"....hipLaunchKernel....vec_add....")
    assert asserts.names_in_file(f, ["hipLaunchKernel", "vec_add", "absent"]) == {"hipLaunchKernel", "vec_add"}
    assert asserts.names_in_file(f, []) == set()


# ---------------------------------------------------------------------------------------------------------------------
# the same helpers on the output layout of each tool
# ---------------------------------------------------------------------------------------------------------------------


def _touch(p: Path, data: bytes | str = "x") -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data if isinstance(data, bytes) else data.encode())
    return p


def test_helpers_work_on_each_suite_layout(tmp_path: Path):
    """rocprofv3 (csv, json, pftrace, rocpd), rocprof-sys (proto, rocpd) and rocprof-compute (workload csv) outputs."""
    # rocprofv3: <out>/<host>/<pid>_kernel_trace.csv, _results.json, _results.pftrace, _results.db
    v3 = tmp_path / "v3"
    host = v3 / "node01"
    _touch(host / "1234_kernel_trace.csv", "Kernel_Name\nvec_add\n")
    _touch(host / "1234_results.json", json.dumps({"rocprofiler-sdk-tool": [{"metadata": {}}]}))
    _touch(host / "1234_results.pftrace", b"\x0a\x08vec_add")
    _touch(host / "1234_results.db", b"SQLite format 3\x00")
    # rocprof-sys: <out>/perfetto-trace-0.proto, rocpd-0.db
    rs = tmp_path / "sys" / "rocprofsys-app-output"
    _touch(rs / "perfetto-trace-0.proto", b"\x0a\x0chipMemcpy vec_add")
    _touch(rs / "rocpd-0.db", b"SQLite format 3\x00")
    # rocprof-compute: workloads/<name>/<arch>/pmc_perf.csv, sysinfo.csv, roofline.csv
    rc = tmp_path / "compute" / "workloads" / "app" / "MI350"
    for n in ("pmc_perf.csv", "sysinfo.csv", "roofline.csv"):
        _touch(rc / n, "a,b\n1,2\n")

    c = Checks("three tools")
    assert asserts.check_files_match_pattern(host, "*_kernel_trace.csv", checks=c)
    assert asserts.check_file_nonempty(host / "1234_results.json", checks=c)
    data = json.loads((host / "1234_results.json").read_text())
    assert asserts.check_json_has_keys(data, ["rocprofiler-sdk-tool"], checks=c)
    assert [Path(p).name for p in asserts.find_trace_files(v3)] == ["1234_results.pftrace"]
    assert asserts.check_proto_contains(asserts.find_trace_files(v3)[0], "vec_add", checks=c)
    assert len(asserts.find_rocpd_files(v3)) == 1

    assert [Path(p).name for p in asserts.find_trace_files(tmp_path / "sys")] == ["perfetto-trace-0.proto"]
    assert asserts.check_proto_contains(
        asserts.find_trace_files(tmp_path / "sys")[0], ["hipMemcpy", "vec_add"], checks=c
    )
    assert len(asserts.find_rocpd_files(tmp_path / "sys")) == 1

    assert asserts.check_files_match_pattern(rc, "*.csv", min_count=3, checks=c)
    assert asserts.check_file_exists(rc / "pmc_perf.csv", min_size=1, checks=c)
    assert (
        asserts.check_regex_in_text((rc / "sysinfo.csv").read_text(), r"^a,b$", checks=c) is False
    )  # no re.M: line 2 only
    assert asserts.check_regex_in_text((rc / "sysinfo.csv").read_text(), r"(?m)^a,b$", checks=c)

    v = c.verdict()
    assert [f.check for f in v.findings] == ["regex in text"]
    assert v.evidence["checks_passed"] == 8


# ---------------------------------------------------------------------------------------------------------------------
# gates
# ---------------------------------------------------------------------------------------------------------------------


def test_unsupported_reason():
    assert gates.unsupported_reason("spm", GFX950) is None
    assert gates.unsupported_reason("spm", GFX90A) == "streaming performance monitor (SPM) is not supported on gfx90a"
    assert gates.unsupported_reason("att", GFX90A) is not None
    assert gates.unsupported_reason("xnack", GFX90A) is None
    assert gates.unsupported_reason("pcs", GFX90A) == "PC sampling is not supported on gfx90a"
    with pytest.raises(ValueError, match="no_such"):
        gates.unsupported_reason("no_such", GFX950)


def test_unknown_is_not_unsupported():
    # the counter list could not be read: the test runs and shows the tool's error instead of skipping
    for feature in ("pcs", "pcs_host_trap", "pcs_stochastic", "spm"):
        assert gates.unsupported_reason(feature, UNREAD) is None
    assert gates.unsupported_reason("att", UNREAD) is not None  # not an rocprofv3-avail feature
    busy = {**GFX90A, "pcs_busy": True}
    assert gates.pc_sampling_skip_reason("host_trap", busy) is None


def test_pc_sampling_skip_reason():
    assert gates.pc_sampling_skip_reason("host_trap", GFX950) is None
    assert gates.pc_sampling_skip_reason("stochastic", GFX950) is None
    only_host = {**GFX950, "pcs_methods": ["host_trap"]}
    assert gates.pc_sampling_skip_reason("stochastic", only_host) == (
        "PC sampling method 'stochastic' is not supported on gfx950"
    )
    assert gates.pc_sampling_skip_reason("host_trap", GFX90A) is not None
    with pytest.raises(ValueError, match="unknown PC sampling method"):
        gates.pc_sampling_skip_reason("hosttrap", GFX950)


def test_missing_counters_uses_family_equivalents():
    assert gates.missing_counters(["SQ_WAVES", "TCC_HIT"], GFX950) == []
    assert gates.missing_counters(["SQ_WAVES", "TCC_MISS"], GFX90A) == ["TCC_MISS"]
    assert gates.missing_counters(["TCC_HIT"], RDNA) == []  # GL2C_HIT is the RDNA name
    assert gates.missing_counters(["NO_SUCH"], UNREAD) == []  # list unread: not absent


def test_arch_reason():
    assert gates.arch_reason(GFX950, ["gfx9"]) is None
    assert gates.arch_reason(GFX950, ["gfx94", "gfx950"]) is None
    assert gates.arch_reason(RDNA, ["gfx9"]) == "gfx1100 is not one of the architectures this test covers (gfx9)"
    assert gates.arch_reason(RDNA, []) is None
    assert gates.arch_reason({}, ["gfx9"]) is None


def test_require_collects_every_reason_and_maps_to_a_skip():
    assert gates.require(GFX950, features=["spm", "att", "pcs"], counters=["SQ_WAVES"], arch=["gfx9"]) is None
    assert gates.require(GFX950) is None
    v = gates.require(GFX90A, features=["spm", "att"], counters=["SQ_WAVES", "TCC_MISS"], arch=["gfx95"])
    assert v is not None
    assert v.status == UNSUPPORTED
    for part in (
        "streaming performance monitor",
        "advanced thread trace",
        "counters not available on gfx90a: TCC_MISS",
        "gfx95",
    ):
        assert part in v.reason
    with pytest.raises(pytest.skip.Exception, match="TEST PLATFORM: streaming performance monitor"):
        outcome(v, {})
    assert v.status != PASS
