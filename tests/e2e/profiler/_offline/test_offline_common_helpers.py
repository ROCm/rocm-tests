# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline tests of tests/common/profiler: command builders, verdict mapping, gates, readers, the node-side helper.

No GPU required: the node-side helper runs local subprocesses (sleep, sh) and reads files written here. These tests live
in the profiler area because pytest does not collect tests/common (``norecursedirs``); their module markers
(``hw.cpu_only``, ``ci.pr``) override the area's ``hw.gpu`` profile, so a GPU job (``ci.nightly and hw.gpu``) never
selects them. Run: ``pytest tests/e2e/profiler -m hw.cpu_only --no-gpu``.
"""

from __future__ import annotations

import contextlib
import csv
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

import pytest

from framework.common.helpers import ExecutionResult
from tests.common.profiler import hw_profile, priv, readers, risky
from tests.common.profiler.command import cd_prefix, env_prefix, join, rocprofv3_argv
from tests.common.profiler.node import ProfilerNode, library_path, not_started, parse_result
from tests.common.profiler.node_helper.attach_session import detach_console
from tests.common.profiler.run import run_watched
from tests.common.profiler.verdict import (
    BLOCKED,
    FAIL,
    INCONCLUSIVE,
    INFRA_ERROR,
    NOT_REPRODUCED_PROPERTY,
    PASS,
    UNSUPPORTED,
    Finding,
    Verdict,
    conclude,
    not_reproduced_rows,
)

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

NODE_HELPER = Path(__file__).resolve().parents[3] / "common" / "profiler" / "node_helper"
HELPER = NODE_HELPER / "profiler_node.py"
KNOWN = {"k1": "known defect one", "k2": "known defect two"}


# ------------------------------------------------------------------ command builders


def test_env_prefix_quotes_values_and_unsets():
    p = env_prefix({"A": "x y", "B": "$HOME"}, unset=["C"])
    assert p == "env -u C A='x y' B='$HOME' "
    assert env_prefix() == ""


def test_env_prefix_rejects_bad_names():
    with pytest.raises(ValueError, match="not an environment variable name"):
        env_prefix({"A;rm": "1"})


def test_cd_prefix_and_join_quote():
    assert cd_prefix("/w/a b") == "cd '/w/a b' && "
    assert join(["ls", "a b", "c"]) == "ls 'a b' c"


def test_rocprofv3_argv_order():
    argv = rocprofv3_argv("rv3", ["--kernel-trace"], ["app", "1"], output_dir="d", output_format="csv")
    assert argv == ["rv3", "--kernel-trace", "-d", "d", "-o", "run", "--output-format", "csv", "--", "app", "1"]
    assert rocprofv3_argv("rv3", [], ["app"], output_name=None) == ["rv3", "--", "app"]


def test_parse_result_splits_output():
    out, res = parse_result('hello\nworld\nPROFILER_NODE_RESULT {"rc": 3}')
    assert out == "hello\nworld"
    assert res == {"rc": 3}
    assert parse_result("no marker")[1] is None
    assert parse_result('PROFILER_NODE_RESULT {"a": 1}')[1] == {"a": 1}


# ------------------------------------------------------------------ verdict mapping


def test_pass_returns():
    conclude(Verdict(PASS, reported=["x"]), KNOWN)


@pytest.mark.parametrize(
    ("status", "prefix"),
    [(UNSUPPORTED, "TEST PLATFORM: "), (BLOCKED, "BLOCKED: "), (INCONCLUSIVE, "INCONCLUSIVE: ")],
)
def test_skip_statuses(status, prefix):
    with pytest.raises(pytest.skip.Exception, match=prefix):
        conclude(Verdict(status, reason="why"), KNOWN)


def test_infra_error_fails():
    with pytest.raises(pytest.fail.Exception, match="INFRA_ERROR"):
        conclude(Verdict(INFRA_ERROR, reason="workload broken"), KNOWN)


def test_known_only_is_xfail_with_description():
    v = Verdict.from_findings([Finding("cfg", "chk", "detail", "k1"), Finding("cfg2", "chk", "d2", "k1")])
    assert v.status == FAIL
    with pytest.raises(pytest.xfail.Exception, match="known defect one"):
        conclude(v, KNOWN)


def test_new_finding_fails_and_lists_known():
    v = Verdict.from_findings([Finding("cfg", "new_check", "boom"), Finding("cfg", "chk", "d", "k2")])
    with pytest.raises(pytest.fail.Exception, match=r"(?s)1 new finding.*cfg:new_check.*also known.*cfg:chk"):
        conclude(v, KNOWN)


def test_undefined_known_key_fails():
    with pytest.raises(pytest.fail.Exception, match="undefined known-defect keys"):
        conclude(Verdict.from_findings([Finding("", "c", "d", "nope")]), KNOWN)


def test_fail_without_findings_fails():
    with pytest.raises(pytest.fail.Exception, match="FAIL without findings"):
        conclude(Verdict(FAIL, reason="x"), KNOWN)


# ------------------------------------------------------------------ known defects that did not reproduce


class _Item:
    def __init__(self):
        self.user_properties: list[tuple[str, str]] = []


def _verdict_json(caplog) -> dict:
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("PROFILER_VERDICT "))
    return json.loads(line.split(" ", 1)[1])


def test_pass_with_checked_keys_reports_each_as_not_reproduced(caplog):
    item = _Item()
    with caplog.at_level("INFO", logger="rocm.test"):
        conclude(Verdict(PASS, reported=["x"]).mark_checked("k2", "k1"), KNOWN, expected=("k2", "k1"), item=item)
    doc = _verdict_json(caplog)
    assert doc["known_not_reproduced"] == ["k1", "k2"]
    assert doc["known_checked"] == ["k1", "k2"]
    assert doc["reported"][0] == "x"
    assert doc["reported"][1] == (
        "known defect not reproduced in this run: k1 (known defect one); intermittent defects can simply not occur "
        "in one run"
    )
    assert any(r.getMessage().startswith("REPORTED (not judged): known defect not reproduced") for r in caplog.records)
    assert item.user_properties == [(NOT_REPRODUCED_PROPERTY, "k1, k2")]


def test_unmarked_case_reports_nothing_and_logs_unconfirmed(caplog):
    item = _Item()
    with caplog.at_level("INFO", logger="rocm.test"):
        conclude(Verdict(PASS), KNOWN, expected=("k2", "k1"), item=item)
    doc = _verdict_json(caplog)
    assert doc["known_not_reproduced"] == []
    assert doc["known_unconfirmed"] == ["k1", "k2"]
    assert doc["known_checked"] is None
    assert item.user_properties == []
    assert any("did not mark as run: k1, k2" in r.getMessage() for r in caplog.records)


def test_only_checked_keys_are_reported(caplog):
    item = _Item()
    with caplog.at_level("INFO", logger="rocm.test"):
        conclude(Verdict(PASS).mark_checked("k1"), KNOWN, expected=("k1", "k2"), item=item)
    assert _verdict_json(caplog)["known_not_reproduced"] == ["k1"]
    assert item.user_properties == [(NOT_REPRODUCED_PROPERTY, "k1")]


def test_intermittent_key_is_logged_not_reported(caplog):
    item = _Item()
    with caplog.at_level("INFO", logger="rocm.test"):
        conclude(Verdict(PASS).mark_checked("k1", "k2"), KNOWN, expected=("k1", "k2"), item=item, intermittent=("k2",))
    doc = _verdict_json(caplog)
    assert doc["known_not_reproduced"] == ["k1"]
    assert doc["known_not_seen_intermittent"] == ["k2"]
    assert item.user_properties == [(NOT_REPRODUCED_PROPERTY, "k1")]
    assert any(r.getMessage() == "known defect not seen in this run (intermittent): k2" for r in caplog.records)


def test_not_applicable_key_is_not_listed(caplog):
    item = _Item()
    v = Verdict(PASS).mark_checked("k1", "k2").mark_not_applicable("k2", "needs a GPU with at most 32 CUs")
    with caplog.at_level("INFO", logger="rocm.test"):
        conclude(v, KNOWN, expected=("k1", "k2"), item=item)
    doc = _verdict_json(caplog)
    assert doc["known_not_reproduced"] == ["k1"]
    assert doc["known_not_applicable"] == {"k2": "needs a GPU with at most 32 CUs"}
    assert item.user_properties == [(NOT_REPRODUCED_PROPERTY, "k1")]


def test_checked_key_outside_the_table_is_ignored(caplog):
    item = _Item()
    with caplog.at_level("INFO", logger="rocm.test"):
        conclude(Verdict(PASS).mark_checked("k1", "nope"), KNOWN, item=item)
    assert _verdict_json(caplog)["known_not_reproduced"] == ["k1"]


def test_xfail_reports_only_the_checked_keys_without_a_finding(caplog):
    item = _Item()
    v = Verdict.from_findings([Finding("cfg", "chk", "d", "k1")]).mark_checked("k1", "k2")
    with caplog.at_level("INFO", logger="rocm.test"), pytest.raises(pytest.xfail.Exception, match="known defect one"):
        conclude(v, KNOWN, expected=("k1", "k2"), item=item)
    assert _verdict_json(caplog)["known_not_reproduced"] == ["k2"]
    assert item.user_properties == [(NOT_REPRODUCED_PROPERTY, "k2")]


def test_xfail_with_every_checked_key_seen_has_no_note(caplog):
    item = _Item()
    v = Verdict.from_findings([Finding("a", "chk", "d", "k1"), Finding("b", "chk", "d", "k2")]).mark_checked("k1", "k2")
    with caplog.at_level("INFO", logger="rocm.test"), pytest.raises(pytest.xfail.Exception):
        conclude(v, KNOWN, expected=("k1", "k2"), item=item)
    doc = _verdict_json(caplog)
    assert doc["known_not_reproduced"] == []
    assert doc["reported"] == []
    assert item.user_properties == []


def test_new_finding_still_fails_without_a_note(caplog):
    item = _Item()
    v = Verdict.from_findings([Finding("cfg", "new_check", "boom")]).mark_checked("k1")
    with caplog.at_level("INFO", logger="rocm.test"), pytest.raises(pytest.fail.Exception, match="1 new finding"):
        conclude(v, KNOWN, expected=("k1",), item=item)
    assert _verdict_json(caplog)["known_not_reproduced"] == []
    assert item.user_properties == []


@pytest.mark.parametrize("status", [UNSUPPORTED, BLOCKED, INCONCLUSIVE, INFRA_ERROR])
def test_no_note_when_the_case_did_not_judge(status):
    item = _Item()
    with pytest.raises((pytest.skip.Exception, pytest.fail.Exception)):
        conclude(Verdict(status, reason="why").mark_checked("k1"), KNOWN, expected=("k1",), item=item)
    assert item.user_properties == []


def test_case_without_known_keys_has_no_note(caplog):
    item = _Item()
    with caplog.at_level("INFO", logger="rocm.test"):
        conclude(Verdict(PASS), KNOWN, item=item)
    assert _verdict_json(caplog)["known_not_reproduced"] == []
    assert item.user_properties == []


def test_pass_with_findings_is_a_case_error():
    with pytest.raises(pytest.fail.Exception, match="PASS with findings"):
        conclude(Verdict(PASS, findings=[Finding("cfg", "chk", "d")]), KNOWN)


def test_not_reproduced_rows_reads_call_reports_only():
    class R:
        def __init__(self, nodeid, when, props):
            self.nodeid, self.when, self.user_properties = nodeid, when, props

    a = R("t::a", "call", [(NOT_REPRODUCED_PROPERTY, "k1")])
    stats = {
        "passed": [a, R("t::a", "teardown", [])],
        "xfailed": [R("t::b", "call", [("other", "x"), (NOT_REPRODUCED_PROPERTY, "k1, k2")])],
        "warnings": [object()],
        "failed": [R("t::c", "setup", [(NOT_REPRODUCED_PROPERTY, "k9")])],
        "": [a],  # the same report under a second statistics key: listed once
    }
    assert not_reproduced_rows(stats) == [("t::a", "k1"), ("t::b", "k1, k2")]


# ------------------------------------------------------------------ gates


@pytest.mark.parametrize(
    ("value", "case", "allowed"),
    [("", "c1", False), ("all", "c1", True), ("c0, c1", "c1", True), ("c0", "c1", False), ("c10", "c1", False)],
)
def test_risky_allowed(value, case, allowed):
    assert risky.risky_allowed(case, value) is allowed


def test_require_risky_skips_with_variable_name(monkeypatch):
    monkeypatch.delenv(risky.ENV, raising=False)
    with pytest.raises(pytest.skip.Exception, match=f"{risky.ENV}=c1"):
        risky.require_risky_allowed("c1", "suspends the host")


def test_privilege():
    assert priv.privilege({"euid": 0}) == priv.ROOT
    assert priv.privilege({"euid": 1000, "sudo_n": True}) == priv.SUDO
    assert priv.privilege({"euid": 1000, "sudo_n": False}) == priv.NONE
    assert priv.sudo_prefix({"euid": 0}) == []
    assert priv.sudo_prefix({"euid": 5, "sudo_n": True}) == ["sudo", "-n"]
    with pytest.raises(pytest.skip.Exception, match="BLOCKED: needs root or passwordless sudo"):
        priv.require_root_or_sudo({"euid": 5, "sudo_n": False}, "attach")


def test_hw_counter_and_supports():
    cdna = {"counters": ["SQ_WAVES", "TCC_HIT"], "avail_ok": True, "att": True, "pcs_methods": ["host_trap"]}
    rdna = {"counters": ["SQ_WAVES", "GL2C_HIT"], "avail_ok": True}
    assert hw_profile.counter("TCC_HIT", cdna) == "TCC_HIT"
    assert hw_profile.counter("TCC_HIT", rdna) == "GL2C_HIT"
    assert hw_profile.counter("GRBM_GUI_ACTIVE", rdna) == ""
    assert hw_profile.counter("X", {"counters": [], "avail_ok": False}) == "X"
    assert hw_profile.supports("att", cdna)
    assert not hw_profile.supports("att", rdna)
    assert hw_profile.supports("pcs_host_trap", cdna)
    assert not hw_profile.supports("pcs_stochastic", cdna)
    assert hw_profile.supports("spm", {"avail_ok": False})


def test_hw_profile_cache_builds_once(tmp_path):
    class FakeNode:
        calls = 0

        def facts(self):
            return {"hostname": "h", "rocr_visible_devices": "0", "rocprofv3_avail": "/x"}

        def call(self, sub, timeout):
            FakeNode.calls += 1
            return "", {"gfx": "gfx942", "pcs_busy": []}

    n = FakeNode()
    assert hw_profile.load(n, tmp_path, "s1")["gfx"] == "gfx942"
    assert hw_profile.load(n, tmp_path, "s1")["gfx"] == "gfx942"
    assert FakeNode.calls == 1
    hw_profile.load(n, tmp_path, "s2")
    assert FakeNode.calls == 2


# ------------------------------------------------------------------ readers


def test_norm_kernel_and_records():
    assert readers.norm_kernel("k_inc(int*) [clone .kd]") == "k_inc"
    assert readers.norm_kernel("k_count.kd") == "k_count"
    scan = {"kernel_names": {"k_count.kd": 3, "k_count": 2, "Cijk_x": 1}}
    assert readers.kernel_records(scan) == {"k_count": 5, "Cijk_x": 1}
    assert readers.rocpd_total({"rocpd": {"a.db": {"kernels": 4}, "b.db": {"kernels": "error: x"}}}, "kernels") == 4


def test_detach_console_rules():
    ok = "Attaching to PID 5 ... :: success\nDetaching. Please wait\nDetaching from PID 5 ... :: success\n"
    bad = ok.replace(
        "Detaching from", "rocprofiler_register_detach function returned non-zero status 1\nDetaching from"
    )
    assert detach_console(ok) == (True, "")
    assert detach_console(bad)[0] is False
    assert detach_console("Attaching to PID 5 ... :: success\n") == (False, "no_detach_line")


# ------------------------------------------------------------------ node-side helper (local subprocesses)


def _helper(*args, cwd=None, timeout=120):
    r = subprocess.run([sys.executable, str(HELPER), *args], capture_output=True, text=True, cwd=cwd, timeout=timeout)
    out, res = parse_result(r.stdout)
    assert res is not None, r.stdout + r.stderr
    return out, res


def test_run_reports_exit_status_and_output(tmp_path):
    out, res = _helper("run", "--timeout", "30", "--kfd-wait", "0", "--", "sh", "-c", "echo hi; exit 3", cwd=tmp_path)
    assert res["rc"] == 3
    assert not res["timed_out"]
    assert "hi" in out


def test_run_duration_is_the_exit_time_not_the_poll_step(tmp_path):
    durs = [
        _helper("run", "--timeout", "30", "--kfd-wait", "0", "--", "sleep", s, cwd=tmp_path)[1]["duration"]
        for s in ("0.05", "0.13")
    ]
    # quantised to the wrapper's 0.2 s poll both would read 0.2: their difference shows the exit time is measured
    assert 0.04 < durs[0] < 0.5
    assert 0.12 < durs[1] < 0.5
    assert durs[1] - durs[0] > 0.05


def test_leftover_check_in_a_child_pid_namespace(monkeypatch, tmp_path):
    from tests.common.profiler.node_helper import procs, profiler_node as pn

    monkeypatch.setattr(pn, "kfd_sysfs_pids", lambda: {os.getpid(), 4242})
    monkeypatch.setattr(pn, "in_child_pidns", lambda: False)
    assert pn.wait_kfd_clear({4242}, 0) == ([4242], "kfd_sysfs")
    # a child pid namespace: KFD lists host pids, so the run's own live processes with /dev/kfd open are checked
    monkeypatch.setattr(pn, "in_child_pidns", lambda: True)
    monkeypatch.setattr(procs, "in_child_pidns", lambda: True)
    holder = subprocess.Popen(["sleep", "30"])
    try:
        monkeypatch.setattr(procs, "holds_kfd", lambda pid: pid == holder.pid)
        left, how = pn.wait_kfd_clear({holder.pid, 4242}, 0)
        assert left == [holder.pid]
        assert how == "own_pids_with_dev_kfd(child_pid_namespace)"
        monkeypatch.setattr(procs, "holds_kfd", lambda pid: None if pid == holder.pid else False)
        assert pn.wait_kfd_clear({holder.pid}, 0) == (
            [],
            "own_pids_with_dev_kfd(child_pid_namespace,fd_tables_unreadable:1)",
        )
    finally:
        holder.kill()
        holder.wait()
    assert pn.wait_kfd_clear({holder.pid}, 0) == ([], "own_pids_with_dev_kfd(child_pid_namespace)")


def test_run_timeout_kills_the_whole_group(tmp_path):
    marker = tmp_path / "grandchild_pid"
    script = f"sh -c 'echo $$ > {marker}; sleep 60' & sleep 60"
    t0 = time.monotonic()
    _, res = _helper("run", "--timeout", "2", "--kfd-wait", "0", "--", "sh", "-c", script, cwd=tmp_path)
    assert res["rc"] == 124
    assert res["timed_out"]
    assert time.monotonic() - t0 < 30
    pid = int(marker.read_text())
    time.sleep(0.5)
    assert not Path(f"/proc/{pid}").exists() or "Z" in Path(f"/proc/{pid}/stat").read_text().split()[2]


def test_run_stderr_after(tmp_path):
    out, res = _helper(
        "run",
        "--timeout",
        "30",
        "--kfd-wait",
        "0",
        "--stderr-after",
        "--",
        "sh",
        "-c",
        "echo E >&2; echo O",
        cwd=tmp_path,
    )
    assert res["rc"] == 0
    assert out.index("O") < out.index("E")


def test_run_scans_and_removes_outputs(tmp_path, monkeypatch):
    monkeypatch.delenv("ROCM_TEST_PROFILER_KEEP_OUTPUTS", raising=False)
    d = tmp_path / "rp" / "123"
    d.mkdir(parents=True)
    with open(d / "run_kernel_trace.csv", "w", newline="") as fh:
        w = csv.writer(fh, quoting=csv.QUOTE_ALL)
        w.writerow(["Kernel_Name", "Start_Timestamp"])
        w.writerows([["k_count", "10"], ["k_count", "20"], ["Cijk_gemm", "30"]])
    (d / "run_hip_api_trace.csv").write_text("h\n1\n2\n")
    with sqlite3.connect(d / "run_results.db") as c:
        c.execute("create table kernels(x)")
        c.executemany("insert into kernels values (?)", [(1,), (2,)])
    opts = {
        "csv_lines": ["hip_api_trace.csv"],
        "rocpd_tables": ["kernels", "regions"],
        "timestamps": ["kernel_trace.csv"],
    }
    _, res = _helper(
        "run",
        "--timeout",
        "30",
        "--kfd-wait",
        "0",
        "--scan",
        str(tmp_path / "rp"),
        "--scan-opts",
        json.dumps(opts),
        "--rm",
        str(tmp_path / "rp"),
        "--",
        "true",
        cwd=tmp_path,
    )
    sc = res["scan"]
    assert sc["kernel_names"] == {"k_count": 2, "Cijk_gemm": 1}
    assert sc["csv_lines"] == {"123/run_hip_api_trace.csv": 2}
    assert sc["rocpd"]["123/run_results.db"]["kernels"] == 2
    assert str(sc["rocpd"]["123/run_results.db"]["regions"]).startswith("error")
    assert sc["timestamps"] == {"123/run_kernel_trace.csv": [10, 20, 30]}
    assert sc["subdirs"] == ["123"]
    assert not (tmp_path / "rp").exists()


def test_scan_att_waves(tmp_path):
    f = tmp_path / "x" / "stats_ui_output_agent_1_dispatch_1.csv"
    f.parent.mkdir()
    with open(f, "w", newline="") as fh:
        w = csv.DictWriter(fh, ["Instruction", "Source", "Hitcount"])
        w.writeheader()
        w.writerows(
            [
                {"Instruction": "; k_long", "Source": "k_long(float*)", "Hitcount": ""},
                {"Instruction": "s_load", "Source": "", "Hitcount": "40"},
                {"Instruction": "s_endpgm", "Source": "", "Hitcount": "38"},
            ]
        )
    (tmp_path / "x" / "se0.att").write_bytes(b"\0" * 10)
    _, res = _helper("scan", str(tmp_path), "--scan-opts", json.dumps({"att_kernel": "k_long", "kernel_names": False}))
    assert res["att_waves"] == [40, 38]
    assert res["att_sizes"] == [10]


def test_facts_and_gpu_procs_run_without_gpu():
    _, f = _helper("facts")
    assert f["euid"] == os.geteuid()
    assert len(f["glibc"]) == 2
    _, g = _helper("gpu-procs")
    assert set(g) >= {"pids", "fd_only", "idle_check", "gpu_ids", "on_gpu"}


def _fake_kfd(tmp_path, monkeypatch):
    """Two readable GPU nodes (gpu_ids 11, 22) and one unreadable node; process 101 uses GPU 11, 102 holds memory on
    GPU 22 and only an empty memory file for GPU 11, 103 has a queue on GPU 22, 104 has no KFD sysfs entry."""
    from tests.common.profiler.node_helper import profiler_node as pn

    topo, proc = tmp_path / "nodes", tmp_path / "proc"
    for i, (simd, gid) in enumerate(((0, 0), (4, 11), (4, 22))):
        (topo / str(i)).mkdir(parents=True)
        (topo / str(i) / "properties").write_text(f"simd_count {simd}\n")
        (topo / str(i) / "gpu_id").write_text(f"{gid}\n")
    for pid, files in {
        101: {"vram_11": "4096"},
        102: {"vram_11": "0", "vram_22": "8192"},
        103: {"vram_22": "0", "queues/0/gpuid": "22"},
    }.items():
        for name, text in files.items():
            (proc / str(pid) / name).parent.mkdir(parents=True, exist_ok=True)
            (proc / str(pid) / name).write_text(text + "\n")
    monkeypatch.setattr(pn, "KFD_TOPOLOGY", topo)
    monkeypatch.setattr(pn, "KFD_PROC", proc)
    monkeypatch.setattr(pn, "kfd_sysfs_pids", lambda: {101, 102, 103})
    monkeypatch.setattr(pn, "kernel_at_least", lambda *_: True)
    monkeypatch.setattr(pn, "kfd_fd_holders", lambda: ({101, 102, 103, 104}, ""))
    monkeypatch.setattr(pn, "proc_comm", lambda pid: "app")
    return pn


@pytest.mark.parametrize(
    ("visible", "gpu_ids", "on_gpu"),
    [("0", [11], [101, 104]), ("1", [22], [102, 103, 104]), ("0,1", [11, 22], [101, 102, 103, 104])],
)
def test_gpu_procs_on_gpu_counts_only_the_visible_gpus(tmp_path, monkeypatch, visible, gpu_ids, on_gpu):
    pn = _fake_kfd(tmp_path, monkeypatch)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", visible)
    g = pn.gpu_processes()
    assert g["pids"] == [101, 102, 103, 104]
    assert (g["gpu_ids"], g["on_gpu"]) == (gpu_ids, on_gpu)


@pytest.mark.parametrize("visible", [None, "GPU-1234", "5"])
def test_gpu_procs_on_gpu_is_every_process_when_the_gpu_is_unknown(tmp_path, monkeypatch, visible):
    pn = _fake_kfd(tmp_path, monkeypatch)
    if visible is None:
        monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("ROCR_VISIBLE_DEVICES", visible)
    g = pn.gpu_processes()
    assert g["gpu_ids"] is None
    assert g["on_gpu"] == g["pids"] == [101, 102, 103, 104]


class _SnapNode:
    def __init__(self, snaps):
        self.snaps = list(snaps)

    def gpu_procs(self):
        return self.snaps.pop(0) if len(self.snaps) > 1 else self.snaps[0]


def test_leftovers_waits_only_for_processes_on_the_test_gpu():
    from tests.common.profiler import gpu_idle

    before = {"pids": [7]}
    node = _SnapNode([{"pids": [7, 8, 9], "on_gpu": [8]}, {"pids": [7, 9], "on_gpu": []}])
    elsewhere: list[int] = []
    assert gpu_idle.leftovers(node, before, wait_s=30, poll_s=0, elsewhere=elsewhere) == []
    assert elsewhere == [9]
    t0 = time.monotonic()
    node = _SnapNode([{"pids": [7, 9, 10], "on_gpu": [7]}])
    elsewhere = []
    assert gpu_idle.leftovers(node, before, wait_s=30, poll_s=5, elsewhere=elsewhere) == []
    assert time.monotonic() - t0 < 1
    assert elsewhere == [9, 10]
    node = _SnapNode([{"pids": [8]}])  # a helper without on_gpu: every new process counts
    assert gpu_idle.leftovers(node, before, wait_s=0, poll_s=0) == [8]


def test_library_path_keeps_the_inherited_entries():
    assert library_path("/r", "/py/lib:/r/lib:/x") == "/r/lib:/r/lib/llvm/lib:/py/lib:/x"
    assert library_path("/r", "/py/lib", compiler_runtime=False) == "/r/lib:/py/lib"
    assert library_path("/r") == "/r/lib:/r/lib/llvm/lib"


def test_not_started_needs_rc_126_127_and_a_start_failure_message():
    loader = "python3: error while loading shared libraries: libpython3.12.so.1.0: cannot open shared object file"
    assert not_started(127, f"x\n{loader}\n") == loader
    assert not_started(126, "sh: 1: ./app: Permission denied").endswith("Permission denied")
    assert not_started(127, "", "FileNotFoundError: [Errno 2] No such file or directory: 'nope'")
    assert not_started(127, "the program chose this exit status") == ""
    assert not_started(1, loader) == ""


class _LocalExec:
    """Executor running commands in a local shell (the node helper is staged in place)."""

    def __iter__(self):
        return iter([self])

    def run(self, command, timeout=None):
        r = subprocess.run(["sh", "-c", command], capture_output=True, text=True, timeout=timeout)
        return ExecutionResult(r.returncode, r.stdout, r.stderr)


def test_profiler_node_records_commands_that_never_ran(tmp_path):
    node = ProfilerNode(
        _LocalExec(), rock_dir=str(tmp_path), ld_library_path="", log_dir=tmp_path, python=sys.executable
    )
    assert node.run(["sh", "-c", "exit 127"], cwd=str(tmp_path), timeout=30, kfd_wait=0).rc == 127
    assert node.not_started == []
    node.run([str(tmp_path / "missing_program")], cwd=str(tmp_path), timeout=30, kfd_wait=0, label="missing")
    msg = "echo 'tool: error while loading shared libraries: libx.so' >&2; exit 127"
    node.run(["sh", "-c", msg], cwd=str(tmp_path), timeout=30, kfd_wait=0, label="loader")
    assert [(lbl, rc) for lbl, rc, _ in node.not_started] == [("missing", 127), ("loader", 127)]
    assert "libx.so" in node.not_started[1][2]


def test_ptrace_probe_runs_a_separate_tracer(monkeypatch):
    from tests.common.profiler.node_helper import attach_session as at

    monkeypatch.setattr(at, "_ptrace_probe", None)
    p = at.ptrace_probe(sudo=False)
    assert p["permitted"] in (True, False)
    assert p["ptrace_scope"]
    reason = at.ptrace_denied(sudo=False)
    assert (reason == "") == p["permitted"]
    if not p["permitted"]:
        assert "PTRACE_SEIZE: errno" in reason
        assert "CAP_SYS_PTRACE" in reason


def test_ptrace_denied_reason_and_unknown_probe(monkeypatch):
    from tests.common.profiler.node_helper import attach_session as at

    denied = {
        "permitted": False,
        "errno": 1,
        "ptrace_scope": "1",
        "cap_sys_ptrace": False,
        "detail": "PTRACE_SEIZE: errno 1 (Operation not permitted)",
    }
    monkeypatch.setattr(at, "_ptrace_probe", denied)
    assert "ptrace_scope=1, CAP_SYS_PTRACE missing; a container needs --cap-add SYS_PTRACE" in at.ptrace_denied()
    monkeypatch.setattr(at, "_ptrace_probe", dict(denied, permitted=None, detail="sudo: a password is required"))
    assert at.ptrace_denied() == ""
    line = "E1208 ptrace_runner.cpp:260] [rocprofiler-sdk-rocattach] ptrace call failed. errno: 1 - Operation not "
    line += "permitted. params(PTRACE_SEIZE(16902), 10389, 0, 0)"
    assert at.PTRACE_DENIED_RE.search(line)


def test_profiler_node_ptrace_probe_is_cached(tmp_path):
    node = ProfilerNode(
        _LocalExec(), rock_dir=str(tmp_path), ld_library_path="", log_dir=tmp_path, python=sys.executable
    )
    p = node.ptrace_probe()
    assert set(p) >= {"permitted", "errno", "ptrace_scope", "cap_sys_ptrace", "reason"}
    assert node.ptrace_probe() is p
    assert node.ptrace_denied() == (p["reason"] or "")


# ------------------------------------------------------------------ thread stacks of hung processes (node stacks.py)

# gdb's "thread apply all bt" of a fork child stuck in rocprofiler-sdk's fork handler (library names shortened)
FORK_HANDLER_STACK = """Thread 1 (process 816143 "interaction_pro"):
#0  0x0000740d25e688e0 in ?? () from libc.so.6
#1  0x0000740d25e6f714 in pthread_mutex_lock () from libc.so.6
#2  0x0000740d2788f9d0 in PTL::ThreadPool::get_thread_id(std::thread::id) () from librocprofiler-sdk.so
#3  0x0000740d278904dc in PTL::ThreadPool::ThreadPool(PTL::ThreadPool::Config const&) () from librocprofiler-sdk.so
#4  0x0000740d26e98a8d in rocprofiler::internal_threading::TaskGroup::TaskGroup(unsigned long) ()
#5  0x0000740d26e9e5e2 in rocprofiler::internal_threading::(anonymous namespace)::create_forked_callback_threads() ()
#6  0x0000740d25ee2686 in ?? () from libc.so.6
#7  0x0000740d25ec5cb8 in fork () from libc.so.6
#8  0x00005fcae19de32e in case_fork_exit() ()
#9  0x00005fcae19db884 in main ()
"""
# a child stuck at exit in the SDK's finalization (not the fork handler)
EXIT_STACK = """Thread 1 (process 900 "fork_child_exit"):
#0  0x00007f0000000001 in ?? () from libc.so.6
#1  0x00007f0000000002 in pthread_mutex_lock () from libc.so.6
#2  0x00007f0000000003 in rocprofiler::counters::consumer_thread_t::exit() () from librocprofiler-sdk.so
#3  0x00007f0000000004 in rocprofiler::registration::finalize() () from librocprofiler-sdk.so
#4  0x00007f0000000005 in exit () from libc.so.6
"""
# the parent of a stuck child: SDK threads, a PTL pool and a lock wait in other threads, no fork in one thread
PARENT_STACK = """Thread 2 (LWP 816140 "interaction_pro"):
#0  0x00007f0000000001 in ?? () from libc.so.6
#1  0x00007f0000000002 in PTL::ThreadPool::execute_thread(PTL::VUserTaskQueue*) () from librocprofiler-sdk.so

Thread 1 (LWP 816138 "interaction_pro"):
#0  0x00007f0000000003 in pthread_mutex_lock () from libc.so.6
#1  0x00007f0000000004 in waitpid () from libc.so.6
#2  0x00007f0000000005 in fork () from libc.so.6
"""


def test_stack_signature_needs_the_fork_handler_in_one_thread():
    from tests.common.profiler.node_helper import stacks

    assert stacks.in_fork_handler(FORK_HANDLER_STACK)
    stripped = FORK_HANDLER_STACK.replace("(anonymous namespace)::create_forked_callback_threads()", "??")
    assert stacks.in_fork_handler(stripped)  # PTL::ThreadPool lock under fork() in the same thread
    assert not stacks.in_fork_handler(stripped.replace(" in fork () ", " in clone3 () "))
    assert not stacks.in_fork_handler(EXIT_STACK)
    assert not stacks.in_fork_handler(PARENT_STACK)  # pool, lock and fork frames are in different threads
    assert not stacks.in_fork_handler("")


def test_stack_capture_says_why_there_are_no_frames(tmp_path, monkeypatch):
    from tests.common.profiler.node_helper import stacks

    monkeypatch.setattr(stacks.shutil, "which", lambda _n: None)
    text, note = stacks.capture(os.getpid())
    assert note == "gdb not installed"
    assert "State:" in text
    gdb = tmp_path / "gdb"
    gdb.write_text("#!/bin/sh\necho 'ptrace: Operation not permitted.'\nexit 1\n")
    gdb.chmod(0o755)
    monkeypatch.setattr(stacks.shutil, "which", lambda _n: str(gdb))
    monkeypatch.setattr(stacks.os, "geteuid", lambda: 0)
    assert stacks.capture(os.getpid())[1] == "ptrace refused: ptrace: Operation not permitted."
    gdb.write_text("#!/bin/sh\ncat <<'X'\n" + FORK_HANDLER_STACK + "X\n")
    rec = stacks.record(os.getpid(), tmp_path / "run")
    assert rec["note"] == ""
    assert rec["fork_handler"]
    assert Path(rec["file"]).read_text().count("#") >= 10
    assert rec["file"].endswith(f"run.child{os.getpid()}.stack.txt")
    assert len(rec["frames"]) == 10


def test_stack_summary_texts():
    from tests.common.profiler.node_helper import stacks

    hit = {"pid": 7, "child": True, "fork_handler": True, "note": "", "file": "/o/k.child7.stack.txt"}
    other = {"pid": 8, "child": True, "fork_handler": False, "note": "", "file": "/o/k.child8.stack.txt"}
    none = {
        "pid": 9,
        "child": True,
        "fork_handler": False,
        "note": "gdb not installed",
        "file": "/o/k.child9.stack.txt",
    }
    leader = {"pid": 6, "child": False, "fork_handler": True, "note": "", "file": "/o/k.pid6.stack.txt"}
    assert stacks.fork_handler([other, hit]) is hit
    assert stacks.fork_handler([leader]) is None  # only a fork child's stack counts
    assert "child 7 is in rocprofiler-sdk's fork handler" in stacks.summary([other, hit])
    assert stacks.summary([other]).startswith("child stack not in rocprofiler-sdk's fork handler: /o/k.child8")
    assert stacks.summary([none]) == "stack not captured: gdb not installed"
    assert stacks.summary([]) == "stack not captured: no fork child of the program was alive long enough"
    assert stacks.summary([leader], watched=False) == "stack not captured: fork children not watched here"


def _fake_probe(tmp_path) -> Path:
    """A copy of the Python interpreter under a name of its own, so its fork children carry that command name."""
    exe = tmp_path / "fakeprobe"
    exe.symlink_to(sys.executable)
    return exe


def test_fork_child_watcher_stops_the_parent_while_it_records(tmp_path, monkeypatch):
    from tests.common.profiler.node_helper import stacks

    sent = []
    monkeypatch.setattr(stacks, "_send", lambda pid, sig: sent.append((pid, sig)))
    monkeypatch.setattr(stacks, "capture", lambda pid, timeout=40.0: (FORK_HANDLER_STACK, ""))
    script = "import os, sys, time\nif os.fork() == 0:\n    time.sleep(30)\n    os._exit(0)\ntime.sleep(30)\n"
    p = subprocess.Popen([str(_fake_probe(tmp_path)), "-c", script], start_new_session=True)
    try:
        with stacks.ForkChildWatcher("fakeprobe", tmp_path / "case", after=0.5, poll=0.1) as w:
            end = time.monotonic() + 20
            while not w.records and time.monotonic() < end:
                time.sleep(0.1)
    finally:
        os.killpg(p.pid, 9)
        p.wait()
    assert len(w.records) == 1
    assert w.records[0]["ppid"] == p.pid
    assert w.records[0]["fork_handler"]
    assert sent == [(p.pid, stacks.signal.SIGSTOP), (p.pid, stacks.signal.SIGCONT)]


def test_run_records_stacks_before_the_timeout_kill(tmp_path):
    script = "import os, time\nif os.fork() == 0:\n    time.sleep(60)\n    os._exit(0)\ntime.sleep(60)\n"
    env = dict(os.environ, PATH=str(tmp_path / "no-gdb-here"))
    args = ["run", "--timeout", "2", "--kfd-wait", "0", "--stacks-on-timeout", "--", str(_fake_probe(tmp_path))]
    r = subprocess.run(
        [sys.executable, str(HELPER), *args, "-c", script], capture_output=True, text=True, cwd=tmp_path, env=env
    )
    out, res = parse_result(r.stdout)
    assert res["rc"] == 124, r.stdout
    assert len(res["stacks"]) == 2, r.stdout
    child = [x for x in res["stacks"] if x["child"]]
    assert len(child) == 1
    assert child[0]["note"] == "gdb not installed"
    assert not child[0]["fork_handler"]
    assert "stack not captured: gdb not installed" in out
    assert Path(child[0]["file"]).parent == tmp_path


# ------------------------------------------------------------------ stalls (node wrapper, controller backstop)


def test_run_stall_stops_the_run_like_a_timeout(tmp_path):
    t0 = time.monotonic()
    out, res = _helper(
        "run",
        "--timeout",
        "60",
        "--stall",
        "1",
        "--kfd-wait",
        "0",
        "--",
        "sh",
        "-c",
        "echo start; sleep 30",
        cwd=tmp_path,
    )
    assert res["rc"] == 124
    assert res["timed_out"]
    assert res["stalled"] == "no output for 1 s"
    assert time.monotonic() - t0 < 20
    assert "start" in out
    assert "[profiler_node] no output for 1 s: stopping the run" in out


def test_run_stall_limit_restarts_with_each_output(tmp_path):
    script = "for i in 1 2 3 4 5; do echo $i; sleep 0.5; done"
    _, res = _helper(
        "run", "--timeout", "60", "--stall", "1.5", "--kfd-wait", "0", "--", "sh", "-c", script, cwd=tmp_path
    )
    assert res["rc"] == 0
    assert "stalled" not in res


def test_run_stall_records_stacks_first(tmp_path):
    script = (
        "import os, time\nif os.fork() == 0:\n    time.sleep(60)\n    os._exit(0)\nprint('up', flush=True)\n"
        "time.sleep(60)\n"
    )
    env = dict(os.environ, PATH=str(tmp_path / "no-gdb-here"))
    args = ["run", "--timeout", "60", "--stall", "1", "--kfd-wait", "0", "--stacks-on-timeout", "--"]
    r = subprocess.run(
        [sys.executable, str(HELPER), *args, str(_fake_probe(tmp_path)), "-c", script],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=env,
        timeout=120,
    )
    out, res = parse_result(r.stdout)
    assert res["stalled"] == "no output for 1 s", r.stdout
    assert [x["child"] for x in res["stacks"]].count(True) == 1
    assert "recording the thread stacks" in out


def test_terminated_wrapper_kills_the_tree_and_reports_first(tmp_path):
    marker = tmp_path / "grandchild_pid"
    script = f"sh -c 'echo $$ > {marker}; sleep 60' & sleep 60"
    p = subprocess.Popen(
        [sys.executable, str(HELPER), "run", "--timeout", "120", "--kfd-wait", "0", "--rm", str(tmp_path / "keep"),
         "--", "sh", "-c", script],
        stdout=subprocess.PIPE,
        text=True,
        cwd=tmp_path,
    )  # fmt: skip
    (tmp_path / "keep").mkdir()
    end = time.monotonic() + 20
    while not marker.exists() and time.monotonic() < end:
        time.sleep(0.1)
    time.sleep(0.3)
    p.send_signal(15)
    out, _ = p.communicate(timeout=60)
    _, res = parse_result(out)
    assert res["terminated"] is True
    assert res["rc"] == 128 + 15
    pid = int(marker.read_text())
    time.sleep(0.5)
    assert not Path(f"/proc/{pid}").exists() or "Z" in Path(f"/proc/{pid}/stat").read_text().split()[2]
    assert (tmp_path / "keep").exists()  # outputs stay for the investigation of a stopped run


def test_run_inner_result_is_the_commands_last_result_line(tmp_path):
    code = "print('x'); print('PROFILER_NODE_RESULT {\"a\": 0}'); print('PROFILER_NODE_RESULT {\"a\": 1}'); print('y')"
    _, res = _helper(
        "run", "--timeout", "30", "--no-kfd-check", "--inner-result", "--", sys.executable, "-c", code, cwd=tmp_path
    )
    assert res["inner"] == {"a": 1}
    assert res["kfd_leftover_check"] == "not_requested"


@pytest.mark.skipif(os.geteuid() == 0, reason="root always has root access")
def test_run_as_root_without_root_access_does_not_start(tmp_path):
    env = dict(os.environ, PATH=str(tmp_path / "no-sudo-here"))
    r = subprocess.run(
        [sys.executable, str(HELPER), "run", "--timeout", "30", "--kfd-wait", "0", "--as-root", "--", "/bin/true"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=env,
    )
    out, res = parse_result(r.stdout)
    assert res["rc"] == 126
    assert "no sudo binary on PATH" in res["as_root_refused"]
    assert not_started(res["rc"], out, res["error"])


class _BgExec(_LocalExec):
    """_LocalExec plus start_background (log file, poll, stop with SIGTERM then SIGKILL after 1 s, like the SSH
    executor)."""

    def start_background(self, command, log_path=None, console_label=None):
        fh = open(log_path, "w")  # noqa: SIM115 - closed in stop()
        p = subprocess.Popen(["sh", "-c", command], stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)

        class H:
            def poll(self):
                return p.poll()

            def stop(self, timeout=30.0):
                if p.poll() is None:
                    os.kill(p.pid, 15)
                    try:
                        p.wait(1)
                    except subprocess.TimeoutExpired:
                        os.killpg(p.pid, 9)
                        p.wait()
                fh.close()
                return ExecutionResult(p.returncode, Path(log_path).read_text(), "")

        return H()


def test_run_watched_stops_a_silent_command(tmp_path):
    w = run_watched(_BgExec(), "echo one; sleep 30", timeout=60, stall=1, log_path=str(tmp_path / "w.log"), poll_s=0.2)
    assert w.stopped == "no output for 1 s"
    assert "one" in w.result.stdout


def test_profiler_node_stall_goes_to_the_verdict_path(tmp_path):
    node = ProfilerNode(_BgExec(), rock_dir=str(tmp_path), ld_library_path="", log_dir=tmp_path, python=sys.executable)
    r = node.run(["sh", "-c", "echo a; sleep 30"], cwd=str(tmp_path), timeout=60, kfd_wait=0, stall=1, label="quiet")
    assert (r.rc, r.timed_out, r.stalled) == (124, True, "no output for 1 s")
    assert [(st.label, st.why) for st in node.unhandled_stalls()] == [(r.label, "no output for 1 s")]
    assert "thread stacks not recorded" in node.stalls[0].detail()
    node.claim_stall(r)
    assert node.unhandled_stalls() == []
    ok = node.run(["sh", "-c", "echo b"], cwd=str(tmp_path), timeout=60, kfd_wait=0, stall=5)
    assert (ok.rc, ok.stalled) == (0, "")
    assert len(node.stalls) == 1


def test_profiler_node_driver_call_with_a_stall_runs_under_the_wrapper(tmp_path):
    node = ProfilerNode(_BgExec(), rock_dir=str(tmp_path), ld_library_path="", log_dir=tmp_path, python=sys.executable)
    code = "print('driver'); print('PROFILER_NODE_RESULT {\"ok\": 1}')"
    out, res = node.call("exec", ["--", sys.executable, "-c", code], timeout=60, stall=5, label="drv")
    assert res["ok"] == 1
    assert "driver" in out
    out, res = node.call("exec", ["--", sys.executable, "-c", "import time; time.sleep(30)"], timeout=60, stall=1)
    assert (res["rc"], res["stalled"]) == (124, "no output for 1 s")
    assert len(node.unhandled_stalls()) == 1


def test_stall_detail_names_the_fork_handler_stack():
    from tests.common.profiler.node import Stall

    hit = {"pid": 7, "child": True, "fork_handler": True, "note": "", "file": "/o/k.child7.stack.txt"}
    assert "child 7 is in rocprofiler-sdk's fork handler" in Stall("l", "no output for 9 s", (hit,)).detail()
    none = {"pid": 8, "child": True, "fork_handler": False, "note": "gdb not installed", "file": "x"}
    assert Stall("l", "w", (none,)).detail() == "w; stack not captured: gdb not installed"


def test_node_base_env_names_the_staged_helper(tmp_path):
    node = ProfilerNode(_LocalExec(), rock_dir=str(tmp_path), ld_library_path="", log_dir=tmp_path)
    assert node.base_env["ROCM_TEST_PROFILER_NODE_HELPER"] == str(NODE_HELPER)


# ------------------------------------------------------------------ process trees, bounded runs


def test_process_tree_never_signals_a_reused_pid():
    from tests.common.profiler.node_helper import procs

    p = procs.spawn_group(["sleep", "30"])
    try:
        tree = procs.ProcessTree(p.pid)
        tree.refresh()
        tree.known[p.pid] += 1  # as if the pid now named another process (its start time differs)
        assert not tree.same(p.pid)
        assert tree.kill() == []
        time.sleep(0.2)
        assert p.poll() is None  # not signalled
        tree.known[p.pid] -= 1
        tree.kill()
        p.wait(10)
        assert p.returncode == -9
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, 9)
        p.wait()


def test_subreaper_tree_adopts_a_process_that_left_the_session(tmp_path):
    script = f"""
import sys, time
sys.path.insert(0, {str(NODE_HELPER)!r})
import procs
assert procs.set_child_subreaper()
p = procs.spawn_group(["sh", "-c", "setsid sleep 30 & echo $! > {tmp_path}/pid; exit 0"])
tree = procs.ProcessTree(p.pid, adopt=True)
p.wait()
time.sleep(0.5)
tree.refresh()
orphan = int(open("{tmp_path}/pid").read())
print("ADOPTED", orphan in tree.live())
tree.kill()
time.sleep(0.3)
procs.reap_orphans()
print("GONE", not procs.alive(orphan))
"""
    r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert "ADOPTED True" in r.stdout, r.stdout + r.stderr
    assert "GONE True" in r.stdout, r.stdout + r.stderr


def test_run_bounded_stall_records_stacks_and_kills(tmp_path, monkeypatch):
    from tests.common.profiler.node_helper import procs, stacks

    monkeypatch.setattr(stacks.shutil, "which", lambda _n: None)
    r = procs.run_bounded(
        ["sh", "-c", "echo up; sleep 30"],
        env=dict(os.environ),
        log_path=tmp_path / "x.log",
        timeout=60,
        stall=1,
        stacks_on_timeout=True,
        poll=0.2,
    )
    assert (r["rc"], r["hung"], r["timed_out"], r["stalled"]) == (124, 1, True, "no output for 1 s")
    assert r["stacks"]
    assert r["stacks"][0]["note"] == "gdb not installed"
    assert (tmp_path / "x.log").read_text().startswith("+ sh -c ")
    done = procs.run_bounded(["sh", "-c", "exit 3"], env=None, log_path=tmp_path / "y.log", timeout=30)
    assert (done["rc"], done["hung"], done["timed_out"]) == (3, 0, False)
    assert procs.run_bounded([str(tmp_path / "nope")], env=None, log_path=tmp_path / "z.log", timeout=5)["rc"] == 127


# ------------------------------------------------------------------ root access, kernel log, refusals, options


def test_as_root_passes_only_the_named_variables(monkeypatch):
    from tests.common.profiler.node_helper import privileged as pv

    monkeypatch.setattr(pv, "_state", {"access": "root", "reason": ""})
    assert pv.as_root(["/bin/x", "a"], {"A": "1"}) == ["env", "A=1", "/bin/x", "a"]
    assert pv.as_root(["/bin/x"]) == ["/bin/x"]
    monkeypatch.setattr(pv, "_state", {"access": "sudo", "reason": ""})
    monkeypatch.setattr(pv, "sudo_path", lambda: "/usr/bin/sudo")
    assert pv.as_root(["/bin/x"], {"A": "1"}) == ["/usr/bin/sudo", "-n", "env", "A=1", "/bin/x"]
    assert pv.as_root(["/bin/x"]) == ["/usr/bin/sudo", "-n", "--", "/bin/x"]
    with pytest.raises(ValueError, match="not an environment variable name"):
        pv.as_root(["/bin/x"], {"A=B": "1"})
    monkeypatch.setattr(pv, "_state", {"access": "", "reason": "no sudo binary on PATH and not root"})
    with pytest.raises(pv.NoRootAccessError, match="no sudo binary"):
        pv.as_root(["/bin/x"])
    r = pv.run_as_root(["/bin/x"])
    assert (r.returncode, r.stderr) == (127, "no root access: no sudo binary on PATH and not root")


def test_root_probe_handles_a_missing_sudo(monkeypatch):
    from tests.common.profiler.node_helper import privileged as pv

    monkeypatch.setattr(pv.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(pv, "sudo_path", lambda: "")
    monkeypatch.setattr(pv, "_state", {})
    assert pv.root_access() == ""
    assert pv.no_root_reason() == "no sudo binary on PATH and not root"


def test_klog_marks_and_own_lines(monkeypatch):
    from tests.common.profiler.node_helper import klog

    log = ["[  10.5] a", "[  11.0] amdgpu 0000:03:00.0: fault pid 77", "[  12.25] other job pid:88", "no stamp"]
    monkeypatch.setattr(klog, "lines", lambda timeout=120.0: (log, True))
    assert klog.mark() == 12.25
    assert klog.since(10.5) == log[1:3]
    assert klog.since(None) is None
    assert klog.own_lines(log, ["0000:03:00.0"]) == [log[1]]
    assert klog.own_lines(log, [], pids=[88]) == [log[2]]
    monkeypatch.setattr(klog, "lines", lambda timeout=120.0: ([], False))
    assert klog.mark() is None
    assert klog.since(1.0) is None


@pytest.mark.parametrize(
    ("rc", "text", "ran", "refused", "why"),
    [
        (1, "error: --spm cannot be enabled along with --pmc", False, True, "refused"),
        (1, "[rocprofv3] Fatal error: SPM feature cannot be enabled along with pc sampling", False, True, "refused"),
        (
            2,
            "E1212 10:20:30.123 77 tool.cpp:3991] selected-regions and collection-period options are mutually "
            "exclusive",
            False,
            True,
            "refused",
        ),
        (2, "options are mutually exclusive", False, False, "no_message(rc2)"),
        (133, "rocprofv3: --x not supported", False, False, "crashed(rc133)"),
        (132, "[rocprofv3] Fatal error: --a not compatible with --b", False, False, "crashed(rc132)"),
        (135, "cannot combine", False, False, "crashed(rc135)"),
        (
            127,
            "x: error while loading shared libraries: libz.so: cannot open shared object file",
            False,
            False,
            "not_started(rc127)",
        ),
        (126, "[rocprofv3] Fatal error: --a not supported", False, False, "not_started(rc126)"),
        (1, "ERROR: cannot open output file /x/y", False, False, "no_message(rc1)"),
        (0, "cannot", False, False, "accepted"),
        (1, "Traceback (most recent call last)", False, False, "no_message(rc1)"),
        (134, "cannot", False, False, "crashed(rc134)"),
        (-11, "cannot", False, False, "crashed(rc-11)"),
        (124, "cannot", False, False, "time_limit(rc124)"),
        (137, "cannot", False, False, "time_limit(rc137)"),
        (1, "--a not compatible with --b", True, False, "program_ran(rc1)"),
        (None, "cannot", False, False, "no_exit_status"),
    ],
)
def test_refusal_outcome(rc, text, ran, refused, why):
    from tests.common.profiler.node_helper.refusal import refusal_outcome

    r = refusal_outcome(rc, text, program_ran=ran)
    assert (r.refused, r.why) == (refused, why)


def test_rocprofv3_options_list():
    from tests.common.profiler.node_helper import rocprofv3_options as o

    assert o.flag("kernel_trace") == "--kernel-trace"
    assert o.flag("att") == "--att"
    assert o.flag("pmc") == "--pmc"
    assert o.flag("benchmark_mode") == "--benchmark-mode"
    assert all(f["group"] in o.GROUPS for f in o.F.values())
    for kind, feats, _src in o.CONSTRAINTS:
        assert kind in ("refused", "broken", "risky")
        assert feats <= set(o.F)
    for feats, _txt in o.INTERACTIONS:
        assert feats <= set(o.F)
    for f in o.F.values():
        assert all(set(alt) <= set(o.F) for alt in f["requires"])


# ------------------------------------------------------------------ shared node-side helpers of the pre-ready fixes


def test_spm_budget_counts_per_boot_and_is_shared(tmp_path, monkeypatch):
    from tests.common.profiler.node_helper import spm_budget as sb

    f = tmp_path / "spm.count"
    monkeypatch.setenv("ROCM_TEST_PROFILER_SPM_BUDGET_FILE", str(f))
    monkeypatch.setenv("ROCM_TEST_PROFILER_SPM_MAX", "2")
    assert sb.take("a") == (True, 1, 2, "")
    assert sb.take("b") == (True, 2, 2, "")
    assert sb.take("c") == (False, 2, 2, "")
    assert sb.count() == (2, 2)
    f.write_text("5 another-boot (old)\n")  # a count of another boot is 0
    assert sb.take() == (True, 1, 2, "")
    f.write_text("1\n")  # a bare count (written by a node-side guard) is taken as is
    assert sb.take() == (True, 2, 2, "")
    assert sb.exhaust() == ""
    assert sb.take()[0] is False
    lock = tmp_path / "spm.count.lock"
    lock.chmod(0o444)  # a lock file another user created: still usable
    f.write_text("0\n")
    assert sb.take()[0] is True
    lock.chmod(0o644)
    monkeypatch.setenv("ROCM_TEST_PROFILER_SPM_MAX", "0")
    f.unlink()
    assert sb.take() == (False, 0, 0, "")
    r = subprocess.run(
        [sys.executable, str(HELPER), "spm-budget", "count"], capture_output=True, text=True, env=dict(os.environ)
    )
    _, res = parse_result(r.stdout)
    assert res == {"ok": False, "count": 0, "max": 0, "file": str(f), "container_local": False}
    monkeypatch.setenv("ROCM_TEST_PROFILER_SPM_MAX", "2")
    f.mkdir()  # a budget file this user cannot write (another user's): not counted, not allowed, error says why
    ok, n, cap, err = sb.take()
    assert (ok, n, cap) == (False, 0, 2)
    assert err.startswith("budget file not writable")
    assert sb.exhaust().startswith("budget file not writable")
    r = subprocess.run(
        [sys.executable, str(HELPER), "spm-budget", "take"], capture_output=True, text=True, env=dict(os.environ)
    )
    _, res = parse_result(r.stdout)
    assert res["ok"] is False
    assert "not writable" in res["error"]


def test_gpu_nodes_records_unreadable_nodes(tmp_path, monkeypatch):
    from tests.common.profiler.node_helper import profiler_node as pn

    for n, simd in (("0", 0), ("1", 4), ("3", 8)):
        (tmp_path / n).mkdir()
        (tmp_path / n / "properties").write_text(f"simd_count {simd}\ngfx_target_version 90402\n")
    (tmp_path / "2").mkdir()
    (tmp_path / "2" / "properties").mkdir()  # reading it fails like an EPERM node outside the device cgroup
    monkeypatch.setattr(pn, "KFD_TOPOLOGY", tmp_path)
    bad: list[int] = []
    nodes = pn.gpu_nodes(bad)
    assert [n.name for n, _ in nodes] == ["1", "3"]
    assert bad == [2]
    assert [n.name for n, _ in pn.gpu_nodes()] == ["1", "3"]


def test_stack_record_keeps_the_main_thread_first():
    from tests.common.profiler.node_helper import stacks

    workers = "".join(
        f'Thread {t} (Thread 0x7f (LWP {900 + t}) "app"):\n'
        + "".join(f"#{i}  0x1 in worker_{t}_{i} ()\n" for i in range(12))
        for t in range(5, 1, -1)
    )
    text = (
        workers
        + 'Thread 1 (Thread 0x7e (LWP 900) "app"):\n#0  0x2 in __GI___nanosleep ()\n#1  0x3 in test_gate_wait ()\n'
    )
    frames = stacks.ordered_frames(text, 900)
    assert frames[:2] == ["#0  0x2 in __GI___nanosleep ()", "#1  0x3 in test_gate_wait ()"]
    assert len(frames) == 40
    assert stacks.main_thread_frames(text, 900)[1].endswith("test_gate_wait ()")
    assert stacks.main_thread_frames(text, 12345)[0].endswith("__GI___nanosleep ()")  # no LWP match: gdb's thread 1
    assert stacks.ordered_frames("#0 a\n#1 b\n", 1) == ["#0 a", "#1 b"]


def test_run_bounded_reap_limit_does_not_wait_for_ever():
    from tests.common.profiler.node_helper import procs

    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    t0 = time.monotonic()
    assert procs._reap(p.pid, 0.5) is None
    assert time.monotonic() - t0 < 5
    p.kill()
    assert procs._reap(p.pid, 10) is not None
    p.returncode = -9


def test_run_bounded_reports_unreaped_zero_normally(tmp_path):
    from tests.common.profiler.node_helper import procs

    r = procs.run_bounded(["sh", "-c", "sleep 5"], env=None, log_path=tmp_path / "x.log", timeout=1, reap_limit=10)
    assert r["rc"] == 124
    assert r["timed_out"]
    assert r["unreaped"] == 0


def test_trace_records_count_every_format(tmp_path):
    from tests.common.profiler.node_helper import trace_records as tr

    d = tmp_path / "out" / "1234"
    d.mkdir(parents=True)
    (d / "run_kernel_trace.csv").write_text("Kernel_Name,Process_Id\nk_a,1234\nk_b,1234\n")
    (d / "run_hip_api_trace.csv").write_text("Function\nhipLaunchKernel\nhipGetLastError\nhipLaunchKernel\n")
    (d / "run_counter_collection.csv").write_text(
        "Dispatch_Id,Counter_Name,Counter_Value,Kernel_Name\n1,SQ_WAVES,4,k_a\n1,GRBM,9,k_a\n2,SQ_WAVES,4,k_b\n"
    )
    db = sqlite3.connect(d / "run_results.db")
    db.executescript(
        "create table kernels(x); insert into kernels values (1),(2);"
        "create table regions(category); insert into regions values ('HIP_RUNTIME_API'),('MARKER_CORE_API');"
    )
    db.commit()
    db.close()
    (d / "run_results.json").write_text(
        json.dumps({"rocprofiler-sdk-tool": [{"buffer_records": {"kernel_dispatch": [1, 2], "hip_api": [1, 2, 3]}}]})
    )
    r = tr.records(tmp_path / "out")
    assert r["csv"] == {"kernel": 2, "api": 3, "counter_rows": 3, "counter_dispatches": 2}
    assert r["rocpd"]["kernel"] == 2
    assert r["rocpd"]["api"] == 1
    assert r["rocpd"]["marker"] == 1
    assert r["rocpd"]["copy"] == 0
    assert "unreadable" in r["rocpd"]
    assert r["rocpd"]["unreadable"] == 0
    assert r["json"]["kernel"] == 2
    assert r["json"]["api"] == 3
    assert set(tr.records(tmp_path / "out", formats=("rocpd",))) == {"rocpd"}
    assert tr.by_pid(tmp_path / "out", ["k_"]) == {"1234": {"k_": 2}}
    assert tr.rank_kernels(tmp_path / "out") == {"per_dir": {"1234": 4}, "unreadable": 0}
    assert tr.counter_values(tmp_path / "out", "SQ_WAVES", "k_") == ([4.0, 4.0], 0)
    (d / "broken_results.db").write_text("not a database")
    assert tr.records(tmp_path / "out")["rocpd"]["unreadable"] >= 1


HEALTH_SERVER = """
import http.server, sys
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404); self.end_headers()
    def log_message(self, *a):
        pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
"""


def test_vllm_server_lifecycle_with_a_stand_in_server(tmp_path):
    import socket

    from tests.common.profiler.node_helper import vllm_server as vs

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = vs.Server(
        [sys.executable, "-c", HEALTH_SERVER, str(port)], log=tmp_path / "srv.log", port=port, short_tmp=tmp_path / "t"
    )
    srv.start()
    try:
        assert len(srv.link) < 40
        assert os.path.realpath(srv.link) == str((tmp_path / "t").resolve())
        ok, exited = vs.wait_up([srv], 30, poll=0.2)
        assert ok
        assert exited == []
        assert srv.live()
    finally:
        took = srv.stop(10)
    assert not srv.live()
    assert took < 15
    assert not os.path.exists(srv.link or "/nonexistent")
    dead = vs.Server([sys.executable, "-c", "raise SystemExit(3)"], log=tmp_path / "d.log", port=port)
    dead.start()
    assert vs.wait_up([dead], 10, poll=0.2) == (False, [0])
    assert vs.stop_all([dead], 1) == []


def test_conclude_reports_only_metrics_with_a_value(monkeypatch):
    from tests.common.profiler import verdict as vd

    got = []
    monkeypatch.setattr(vd, "report_metric", lambda k, v: got.append((k, v)))
    conclude(Verdict(PASS, metrics={"gflops": 3814.0, "counters_pct": None, "runs": 3}), {})  # type: ignore[dict-item]
    assert got == [("gflops", 3814.0), ("runs", 3)]


def test_trace_records_window_counts_inside_the_span(tmp_path):
    import sqlite3

    from tests.common.profiler.node_helper import trace_records as tr

    (tmp_path / "r0").mkdir()
    db = sqlite3.connect(tmp_path / "r0" / "x_results.db")
    db.execute("create table kernels (start integer)")
    db.execute("create table regions (category text, name text, start integer)")
    db.executemany("insert into kernels values (?)", [(5,), (15,), (16,), (30,)])
    db.executemany(
        "insert into regions values (?, ?, ?)",
        [("HIP_RUNTIME_API", "hipLaunchKernel", 12), ("HIP_RUNTIME_API", "hipLaunchKernel", 14),
         ("HSA_CORE_API", "hsa_signal_load", 18), ("HIP_RUNTIME_API", "hipMalloc", 2), ("MARKER_CORE_API", "m", 13)],
    )  # fmt: skip
    db.commit()
    db.close()
    w = tr.window(tmp_path, 10, 20)
    assert (w["kernel"], w["api"], w["kernel_all"], w["unreadable"]) == (2, 3, 4, 0)
    assert w["top_api"] == {"hipLaunchKernel": 2, "hsa_signal_load": 1}


# ------------------------------------------------------------------ exit status rule, reader edge cases


def test_exit_status_rule():
    from tests.common.profiler.node_helper import exit_status as es
    from tests.common.profiler.verdict import exit_findings

    sig = [("abort_at_exit", r"unordered_map::at", {134})]
    # a crash after the result line is a finding; known only on the signature (and its exit status)
    c = es.judge_exit(-11, profiled=True, where="kt", text="RESULT ok\n")
    assert (c.check, c.detail, c.known) == ("run_failed", "signal 11 (SIGSEGV)", None)
    c = es.judge_exit(134, profiled=True, where="kt", text="terminate: unordered_map::at", known=sig)
    assert (c.check, c.known) == ("run_failed", "abort_at_exit")
    assert es.judge_exit(139, profiled=True, where="kt", text="unordered_map::at", known=sig).known is None
    assert es.judge_exit(0, profiled=True, where="kt") is None
    assert es.judge_exit(1, profiled=True, where="refused", expected=(1,)) is None
    assert es.judge_exit(124, profiled=True, where="kt").check == "hung"
    assert es.judge_exit(0, profiled=True, where="kt", hung=True).check == "hung"
    assert es.judge_exit(None, profiled=True, where="kt").check == "no_exit_status"
    # an unprofiled failure is a control failure, never a profiler finding
    c = es.judge_exit(1, profiled=False, where="none")
    assert (c.check, c.profiled, c.known) == ("control_failed", False, None)
    assert es.judge_exit(137, profiled=False, where="none").check == "control_hung"
    rep = es.judge_exits(
        [
            {"rc": 0, "profiled": False, "where": "none"},
            {"rc": 139, "profiled": True, "where": "sys", "text": "RESULT lost=0"},
            {"rc": 2, "profiled": False, "where": "none#2"},
        ]
    )
    assert [c.where for c in rep.findings] == ["sys"]
    assert [c.where for c in rep.control] == ["none#2"]
    assert rep.control_reason == "unprofiled run failed: none#2: exit 2"
    f = exit_findings(rep.findings)[0]
    assert (f.where, f.check, f.known) == ("sys", "run_failed", None)
    assert es.shell_rc(-6) == 134
    assert es.describe(None) == "no exit status"


def test_readers_count_unreadable_files(tmp_path):
    from tests.common.profiler.node_helper import trace_records as tr
    from tests.common.profiler.node_helper.attach_session import kernel_records

    (tmp_path / "x_results.db").write_bytes(b"")  # 0-byte database: no rocpd schema
    assert tr.records(tmp_path)["rocpd"]["unreadable"] == 1
    assert tr.window(tmp_path, 0, 10)["unreadable"] == 1
    p = tmp_path / "p"
    p.mkdir()
    (p / "1_kernel_trace.csv").write_text("Name,Count\nk,1\n")  # header without Kernel_Name
    (p / "2_kernel_trace.csv").write_text('Kernel_Name,Process_Id\n"k_a",2\n')
    (p / "3_counter_collection.csv").write_text("Kernel_Name,Dispatch_Id\nk_a,1\n")
    bad: list = []
    res = tr.by_pid(p, ["k_a"], bad)
    assert res == {"2": {"k_a": 1}}
    assert [Path(b).name for b in bad] == ["1_kernel_trace.csv"]
    bad = []
    assert tr.per_dispatch(p, ["SQ_WAVES"], bad=bad) == {}
    assert [Path(b).name for b in bad] == ["3_counter_collection.csv"]
    bad = []
    assert sum(kernel_records(p, bad).values()) == 1
    assert [Path(b).name for b in bad] == ["1_kernel_trace.csv"]


def test_spm_budget_container_local(monkeypatch):
    from tests.common.profiler.node_helper import spm_budget as sb

    monkeypatch.setenv("ROCM_TEST_PROFILER_SPM_BUDGET_FILE", "/host/spm.count")
    assert sb.container_local() is False
    monkeypatch.delenv("ROCM_TEST_PROFILER_SPM_BUDGET_FILE")
    in_ns = os.stat("/proc/self/ns/pid").st_ino != sb.INIT_PIDNS_INO
    assert sb.container_local() is in_ns


def test_crash_lines_keep_the_signature():
    from tests.common.profiler.node_helper import exit_status as es

    text = "\n".join(
        [f"step {i}" for i in range(50)]
        + ["#0 0x1 in rocprofiler::common::container::pool<x>::release()", "#1 0x2 in main", "Segmentation fault"]
    )
    got = es.crash_lines(text, last=2)
    assert got[0].startswith("#0")
    assert "pool<x>::release" in got[0]
    assert got[-1] == "Segmentation fault"
    assert "step 10" not in "\n".join(got)
    assert es.crash_lines("") == []


def test_crash_lines_keep_the_pc_frame_within_the_evidence():
    """A crash after rocprofv3's finalization (its 'Opened result file' lines are logged at error level): the failure
    handler's PC frame stays within the 900 characters a case keeps as evidence."""
    from tests.common.profiler.node_helper import exit_status as es

    pid = "[PPID=2977404][PID=2977559][TID=2977562][signal_finalization_worker]"
    timer = "W1213 20:57:17.046891 2977559 simple_timer.cpp:55] [rocprofv3] "
    opened = "E1213 20:57:17.059366 2977559 output_stream.cpp:128] Opened result file: /tmp/rocm-test-profiler-197.x/"
    text = "\n".join(
        [f"step {i}" for i in range(20)]
        + [timer + "'/usr/bin/python3 /tmp/tests/e2e/profiler/pytorch/drivers/" + "x" * 50 + ".py' ::     1.911687 sec"]
        + [opened + "lab/tmp/cv/run_kernel_trace.csv", opened + "lab/tmp/cv/run_agent_info.csv"]
        + [timer + "output generation ::     0.008933 sec", timer + "tool finalization ::     0.009665 sec"]
        + [f"W1213 20:57:17.065281 2977562 tool.cpp:4960] {pid} rocprofv3 finalizing after signal 0..."]
        + ["*** SIGSEGV received at time=1797195437 on cpu 9 ***"]
        + ["PC: @     0x76c4101459ca  (unknown)  rocr::HSA::hsa_signal_wait_relaxed()"]
    )
    got = es.crash_lines(text)
    assert "hsa_signal_wait_relaxed" in " | ".join(got)[:900]
