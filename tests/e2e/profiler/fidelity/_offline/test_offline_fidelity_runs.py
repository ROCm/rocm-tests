# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the fidelity cases' run judgement: the exit status of every profiled and unprofiled run, unreadable
output files, the bounded node-side steps (PC-sampling kill and huge-interval steps, the interrupt and fault probes,
the thread-trace neighbour, the vLLM load client and analysis) and the paired interval of the baseline harness check.
Each case runs against a recorded fake node: a profiled run that crashed (rc -11) after writing complete records must
not pass. No GPU required."""

from __future__ import annotations

import importlib
import json
import pathlib
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tests.common.profiler.node import RunResult
from tests.common.profiler.verdict import FAIL, INCONCLUSIVE, INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler.fidelity import _util as u

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

SUB = pathlib.Path(__file__).resolve().parents[1]
PKG = "tests.e2e.profiler.fidelity"
SEGV = -11  # Python's form of a SIGSEGV exit


def _mod(name: str):
    return importlib.import_module(f"{PKG}.{name}")


class Ctx:
    """A recorded node for one case: ``runs`` maps a run label to (rc, output) (others exit 0 with ``default``),
    ``readers`` answers fidelity_check.py subcommands, ``scripts`` maps a node-side driver label to its result."""

    def __init__(self, runs=None, default="", readers=None, scripts=None, hw=None, facts=None):
        self.runs, self.default = dict(runs or {}), default
        self.readers = readers or (lambda sub, args: {})
        self.scripts = dict(scripts or {})
        self._hw = {"gfx": "gfx942", **(hw or {})}
        self._facts = {"euid": 0, "rocr_visible_devices": "0", **(facts or {})}
        self.binaries = {b: f"/b/{b}" for b in ("feat_app", "opt_app", "mp_children", "graph_nodes", "um_app")}
        self.rocprofv3 = "/r/bin/rocprofv3"
        self.work = "/w"
        self.case = SimpleNamespace(id="rpo_0_recorded")
        self.staged = {"drivers": "/s"}
        self.torch_python: str | None = None
        self.labels: list[str] = []
        self.budget = {"ok": True, "count": 1, "max": 12, "container_local": False}
        self.node = SimpleNamespace(
            python="/usr/bin/python3",
            rock_dir="/r",
            base_env={},
            python_script=self._script,
            call=lambda sub, args, **kw: ("", self.scripts.get(kw.get("label"), {})),
            spm_budget=lambda *_a: dict(self.budget),
            gpu_procs=lambda *_a, **_k: {"pids": [], "idle_check": "verified"},
        )

    def _script(self, _driver, _args, **kw):
        self.labels.append(kw["label"])
        return "", dict(self.scripts.get(kw["label"], {"rc": 0}))

    def path(self, *parts):
        return "/".join([self.work, *parts])

    def staged_path(self, stage, *parts):
        return "/".join([self.staged[stage], *parts])

    def run(self, argv, *, cwd, timeout, label=None, **kw):
        lbl = label or str(argv[0])
        self.labels.append(lbl)
        rc, out = self.runs.get(lbl, (0, self.default))
        return RunResult(rc=rc, output=out, timed_out=rc in (124, 137), duration=1.0, label=lbl)

    def tool(self, script, *args, **kw):
        return json.dumps(self.readers(args[0], list(args[1:])))

    def claim_stall(self, _rr):
        return None

    def sh(self, *_a, **_k):
        return SimpleNamespace(ok=True, stdout="", exit_code=0)

    def hw(self):
        return self._hw

    def facts(self):
        return self._facts

    def log(self, _m):
        return None

    def rm(self, *_a):
        return None


# ---------------------------------------------------------------- shared helpers


def test_exit_problem_follows_the_area_exit_rule():
    assert u.exit_problem("kt", 0, profiled=True) is None
    f = u.exit_problem("kt", SEGV, profiled=True, text="k_tiny done\nSegmentation fault")
    assert (f.where, f.check, f.known) == ("kt", "run_failed", None)
    assert f.detail.startswith("signal 11 (SIGSEGV): ")
    assert "Segmentation fault" in f.detail
    assert u.exit_problem("none", 1, profiled=False) == "unprofiled run none: exit 1"
    assert u.exit_problem("kt", 124, profiled=True, timed_out=True).check == "hung"
    assert u.exit_problem("kt", None, profiled=True).check == "no_exit_status"
    # a stalled run is the runner's HUNG finding, not a second one here
    assert u.exit_problem("kt", 124, profiled=True, timed_out=True, stalled=True) is None
    # known only on the defect's signature
    known = [("some_defect", r"F\d{4} .*buffer\.hpp", {134})]
    assert u.exit_problem("kt", 134, profiled=True, text="F1205 x buffer.hpp:1] boom", known=known).known == (
        "some_defect"
    )
    assert u.exit_problem("kt", SEGV, profiled=True, text="F1205 x buffer.hpp:1] boom", known=known).known is None
    rr = RunResult(rc=SEGV, output="x", timed_out=False, duration=1.0, label="sys")
    assert u.run_exit(rr).where == "sys"
    assert u.driver_exit({"output": "x"}, "d").check == "no_exit_status"


def test_with_problems_turns_a_crash_into_a_failure_whatever_the_records_say():
    crash = Finding("kt", "run_failed", "signal 11 (SIGSEGV)")
    assert u.with_problems(Verdict(PASS), [None]).status == PASS
    v = u.with_problems(Verdict(PASS, evidence={"a": 1}, metrics={"m": 1.0}), [crash])
    assert (v.status, v.findings, v.metrics) == (FAIL, [crash], {"m": 1.0})
    v = u.with_problems(Verdict(INCONCLUSIVE, reason="no samples"), [crash])
    assert v.status == FAIL
    assert v.evidence["verdict_before_exit_check"] == "INCONCLUSIVE: no samples"
    v = u.with_problems(Verdict(FAIL, findings=[Finding("", "x", "y", "k")]), [crash])
    assert [f.check for f in v.findings] == ["x", "run_failed"]
    v = u.with_problems(Verdict(PASS), [crash, "unprofiled run none: exit 1"])
    assert v.status == INFRA_ERROR
    assert v.reason.startswith("unprofiled run none: exit 1; profiled runs: kt: run_failed")
    assert u.with_problems(Verdict(UNSUPPORTED, reason="no GPU"), [crash]).status == UNSUPPORTED


def test_unreadable_output_is_a_finding_not_zero_records():
    assert u.unreadable({"csv": {"kernel": 4, "unreadable": 1}, "rocpd": {"unreadable": 2}}) == 3
    assert u.unreadable({"unreadable": ["/o/a.csv"], "per_pid": {}}) == 1
    assert u.read_problem("kt", {"csv": {"kernel": 4}}) is None
    f = u.read_problem("kt", {"unreadable": ["/o/1/run_kernel_trace.csv"]})
    assert (f.check, f.detail) == (
        "output_unreadable",
        "1 output file(s) or queries could not be read: /o/1/run_kernel_trace.csv",
    )
    assert u.read_problem("none", {"unreadable": 1}, profiled=False).startswith("run none: 1 output")


def test_a_crashed_reader_stops_the_case_instead_of_reading_as_empty():
    assert u.parse_check('x\n{"path": "/p"}\n') == {"path": "/p"}
    assert u.parse_check("Traceback (most recent call last):\nKeyError: 'x'") is None
    assert u.parse_check("") is None
    ctx = Ctx()
    ctx.tool = lambda *_a, **_k: "Traceback (most recent call last):\nsqlite3.DatabaseError: file is not a database"
    with pytest.raises(pytest.fail.Exception, match=r"printed no result.*not a database"):
        u.check(ctx, "kfd_um", "/w/t")


def test_readers_count_unreadable_files(tmp_path):
    from tests.e2e.profiler.fidelity.drivers import fidelity_check as fc

    (tmp_path / "1").mkdir()
    (tmp_path / "1" / "run_kernel_trace.csv").write_text("Process_Id,Dispatch_Id\n1,2\n")  # no Kernel_Name column
    assert fc.by_pid(str(tmp_path), ["k_"])["unreadable"] == [str(tmp_path / "1" / "run_kernel_trace.csv")]
    bad_db = tmp_path / "run_results.db"
    bad_db.write_bytes(b"not a database" * 100)
    assert fc.kfd_um(str(tmp_path))["unreadable"] == 1
    assert fc.kfd_regions(str(tmp_path), ["KFD%"])["unreadable"] == 1
    j = tmp_path / "j"
    j.mkdir()
    (j / "run_results.json").write_text('{"rocprofiler-sdk-tool": [{"buffer_records": {"pc_sample_host_trap": [')
    assert fc.pcs_json(str(j)) == {"json_samples": 0, "json_xccs_seen": 0, "unreadable": [str(j / "run_results.json")]}
    r = tmp_path / "r" / "0"
    r.mkdir(parents=True)
    (r / "run_results.json").write_text('{"x": 1}')
    assert fc.rocshmem(str(tmp_path / "r")) == ([], [str(r / "run_results.json")])


# ---------------------------------------------------------------- B1: profiled runs that crash after complete records

FEAT_EXPECT = "EXPECT k_compute=1100 k_scratch=20 k_graph=40 k_managed=10 copies=400\n"


def _feat_readers(per_pid=None, unread=()):
    tot = {"k_compute": 1100, "k_scratch": 20, "k_graph": 40, "k_managed": 10, "__amd_rocclr_copyBuffer": 100}

    def readers(sub, args):
        if sub == "by_pid":
            return {"per_pid": per_pid or {"1": {k: tot.get(k, 0) for k in args[1:]}}, "unreadable": list(unread)}
        if sub == "records":
            return {"csv": {"kernel": 1170, "copy": 300, "pc_sample": 50}}
        return {}

    return readers


def test_10_unreadable_kernel_trace_is_a_failure():
    m = _mod("_case_kernel_trace_completeness")
    assert m.run(Ctx(default=FEAT_EXPECT, readers=_feat_readers())).status == PASS
    v = m.run(Ctx(default=FEAT_EXPECT, readers=_feat_readers(unread=["/w/sys/1/run_kernel_trace.csv"])))
    assert v.status == FAIL
    assert {f.check for f in v.findings} == {"output_unreadable"}


def test_11_crashed_pc_sampling_run_fails_instead_of_inconclusive():
    m = _mod("_case_output_format_domains")

    def readers(sub, args):
        if sub == "by_pid":
            return {"per_pid": {"1": {"k_": 1170}}, "unreadable": []}
        d = args[0].rsplit("/", 1)[-1]
        if d.startswith("pcs_"):
            return {d[4:]: {"pc_sample": 0}}
        rec = {"kernel": 2160, "copy": 400}
        return {
            "csv": {"csv": rec},
            "json": {"json": rec},
            "rocpd": {"rocpd": rec},
            "pftrace": {"pftrace": {"bytes": 9, "kernel": 1170}},
            "otf2": {"otf2": {"files": 3}},
        }[d]

    hw = {"pcs_methods": ["host_trap"]}
    v = m.run(Ctx(default=FEAT_EXPECT, readers=readers, hw=hw))
    assert v.status == INCONCLUSIVE  # no samples, the runs exited 0: the PC-sample domain is not checked
    v = m.run(Ctx(runs={"pcs_csv": (SEGV, "")}, default=FEAT_EXPECT, readers=readers, hw=hw))
    assert v.status == FAIL
    assert [(f.where, f.check) for f in v.findings] == [("pcs_csv", "run_failed")]


def test_15_parent_crash_after_both_children_were_traced_fails():
    m = _mod("_case_child_processes")
    kids = "PARENT reaped pid=11 status=0\nPARENT reaped pid=12 status=0\n"

    def readers(sub, args):
        return {"per_pid": {"11": {"child_kernel": 100}, "12": {"child_kernel": 100}}, "unreadable": []}

    assert m.run(Ctx(default=kids, readers=readers)).status == PASS
    v = m.run(Ctx(runs={"exec-sys": (SEGV, kids)}, default=kids, readers=readers))
    assert v.status == FAIL
    assert [(f.where, f.check, f.known) for f in v.findings] == [("exec-sys", "parent_run_failed", None)]
    assert m.classify({"exec-kernel": {"hung": False, "ok": 2, "reaped": 2, "exit0": 2, "unreadable": ["/f"]}})[0][
        0
    ].check == ("output_unreadable")


def test_16_crashed_profiled_run_fails():
    m = _mod("_case_perfetto_fill_policy")

    def readers(sub, args):
        return {"first": {"path": "/w/x/run_config.json"}, "find_key": {"value": "ring_buffer"}}.get(sub, {"path": ""})

    assert m.run(Ctx(readers=readers)).status == PASS
    v = m.run(Ctx(runs={"opt": (SEGV, "")}, readers=readers))
    assert v.status == FAIL
    assert [f.check for f in v.findings] == ["run_failed"]


def test_17_known_tag_needs_a_perfetto_file_with_kernels():
    b = _mod("_case_perfetto_buffer_loss")
    # no file at all, or a file without a kernel slice: not the documented-cap signature
    f = b.judge("buffer_2mb", 40000, 0, 0, 0, pf_file=False)
    assert (f.check, f.known) == ("no_perfetto_file", None)
    assert b.judge("buffer_2mb", 40000, 0, 0, 0).known is None
    assert b.judge("shmem_4kb", 40000, 15, 0, 0).known == "perfetto_silent_loss"

    def readers(sub, args):
        if sub == "trace_processor":
            return {"path": "/tp"}
        if sub == "records":
            return {"csv": {"kernel": 40000}}
        if sub == "first":
            return {"path": "/w/x/run.pftrace"}
        return {"count": 40000, "data_loss": {}}

    assert b.run(Ctx(readers=readers)).status == PASS
    v = b.run(Ctx(runs={"default": (SEGV, "")}, readers=readers))
    assert v.status == FAIL
    assert [(f.where, f.check) for f in v.findings] == [("default", "run_failed")]


def test_18_inline_oracle_and_crashed_run():
    m = _mod("_case_selected_regions_nested")
    assert m.judge({"plain": (20, 0), "refcount": (30, 0)}) == []
    assert [f.where for f in m.judge({"plain": (30, 0), "refcount": (30, 1)})] == ["plain", "refcount"]
    assert [f.where for f in m.judge({"plain": (20, 0)})] == ["refcount"]

    def readers(sub, args):
        d = args[0].rsplit("/", 1)[-1]
        return {"per_pid": {"1": {"k_in": 20 if d == "plain" else 30, "k_out": 0}}, "unreadable": []}

    assert m.run(Ctx(readers=readers)).status == PASS
    v = m.run(Ctx(runs={"refcount": (SEGV, "")}, readers=readers))
    assert [f.check for f in v.findings] == ["run_failed"]


def test_22_unprofiled_failure_is_infra_error_and_a_profiled_crash_fails():
    m = _mod("_case_graph_node_types")

    def readers(sub, args):
        if sub == "by_pid":
            return {"per_pid": {"1": {"k_node": 100, "copyBuffer": 100}}, "unreadable": []}
        return {"csv": {"copy": 0}}

    assert m.run(Ctx(readers=readers)).status == PASS
    v = m.run(Ctx(runs={"none": (1, "CHECK bad")}, readers=readers))
    assert v.status == INFRA_ERROR
    assert v.reason.startswith("unprofiled run none: exit 1")
    v = m.run(Ctx(runs={"sys": (SEGV, "")}, readers=readers))
    assert [(f.where, f.check) for f in v.findings] == [("sys", "run_failed")]


def test_25_crashed_profiled_parent_fails():
    m = _mod("_case_child_clean_env")
    kids = "PARENT reaped pid=11 status=0\nPARENT reaped pid=12 status=0\n"

    def readers(sub, args):
        return {"per_pid": {"10": {"child_kernel": 0, "parent_kernel": 10}}, "unreadable": []}

    assert m.run(Ctx(default=kids, readers=readers)).status == PASS
    v = m.run(Ctx(runs={"run": (SEGV, kids)}, default=kids, readers=readers))
    assert [f.check for f in v.findings] == ["run_failed"]


def test_25_needs_the_parents_own_records():
    """The positive control: without the parent's 10 parent_kernel records, untraced children prove nothing."""
    m = _mod("_case_child_clean_env")
    kids = "PARENT reaped pid=11 status=0\nPARENT reaped pid=12 status=0\n"
    nothing = lambda s, a: {"per_pid": {}, "unreadable": []}  # noqa: E731
    v = m.run(Ctx(default=kids, readers=nothing))
    assert v.status == FAIL
    assert [f.check for f in v.findings] == ["parent_not_traced"]

    # a child's records do not count as the parent's
    def child_only(s, a):
        return {
            "per_pid": {"11": {"child_kernel": 0, "parent_kernel": 10}},
            "unreadable": [],
        }

    assert m.run(Ctx(default=kids, readers=child_only)).status == FAIL


def test_26_pytorch_half_uses_the_area_rule(monkeypatch):
    m = _mod("_case_children_loaded_not_collecting")
    out = "CHILD pid=5 kernels=100 rc=0\nPARENT reaped pid=5 status=0\n"
    monkeypatch.setattr(m, "torch_preconditions", lambda ctx: Verdict(UNSUPPORTED, reason="torch for another HIP"))
    ctx = Ctx(default=out)
    v = m.run(ctx)
    assert v.status == PASS
    assert v.evidence["pytorch_not_run"] == "UNSUPPORTED: torch for another HIP"
    assert "torch_probe" not in ctx.labels  # no own `import torch` probe
    assert "pytorch_kineto" not in ctx.labels
    monkeypatch.setattr(m, "torch_preconditions", lambda ctx: None)
    ctx = Ctx(default=out + "MP10 children=4 ok=4\n")
    assert m.run(ctx).status == PASS
    assert ctx.torch_python == "/usr/bin/python3"
    assert "pytorch_kineto" in ctx.labels


def test_27_inline_oracle_and_crashed_run():
    m = _mod("_case_dispatch_rate_stress")
    assert m.judge("kernel", m.N) == []
    assert m.judge("sys", m.N - 1)[0].detail == f"{m.N - 1} of {m.N} kernels recorded"

    def readers(sub, args):
        return {"per_pid": {"1": {"k_tiny": m.N}}, "unreadable": []}

    assert m.run(Ctx(readers=readers)).status == PASS
    v = m.run(Ctx(runs={"sys": (SEGV, "")}, readers=readers))
    assert [(f.where, f.check) for f in v.findings] == [("sys", "run_failed")]
    v = m.run(Ctx(readers=lambda s, a: {"per_pid": {}, "unreadable": ["/w/kernel/run_kernel_trace.csv"]}))
    assert "output_unreadable" in [f.check for f in v.findings]


def test_27_signal_pool_crash_is_known_only_with_its_frame():
    m = _mod("_case_dispatch_rate_stress")
    pc = "*** SIGSEGV received at time=1 ***\nPC: @ 0x7e (unknown) rocprofiler::common::container::pool<>::release()\n"

    def readers(sub, args):  # the crashed sys run recorded nothing, the kernel run everything
        return {"per_pid": {"1": {"k_tiny": 0 if "/sys" in str(sub) + str(args) else m.N}}, "unreadable": []}

    v = m.run(Ctx(runs={"sys": (SEGV, pc)}, readers=readers))
    assert {(f.where, f.check, f.known) for f in v.findings} >= {("sys", "run_failed", "signal_pool_release_crash")}
    assert all(f.known == "signal_pool_release_crash" for f in v.findings)
    assert "signal_pool_release_crash" in (v.checked or set())
    v = m.run(Ctx(runs={"sys": (SEGV, "*** SIGSEGV received at time=1 ***\n")}, readers=readers))
    assert {f.known for f in v.findings} == {None}
    assert m.judge("sys", 0, True)[0].known == "signal_pool_release_crash"
    assert m.judge("sys", 0, False)[0].known is None


def test_29_crashed_fault_storm_run_fails():
    m = _mod("_case_kfd_fault_storm")
    readers = lambda s, a: {"dbs": 1, "unreadable": 0, "KFD_PAGE_FAULT%": 100, "%DROPPED%": 0}  # noqa: E731
    hw = {"xnack": True}
    ok = {"rc": 0, "ref": 100, "pid": 9, "probe": "attached", "output": ""}
    assert m.run(Ctx(readers=readers, hw=hw, scripts={"fault_storm": ok})).status == PASS
    v = m.run(Ctx(readers=readers, hw=hw, scripts={"fault_storm": {**ok, "rc": SEGV}}))
    assert [f.check for f in v.findings] == ["run_failed"]
    v = m.run(Ctx(readers=lambda s, a: {"dbs": 1, "unreadable": 1}, hw=hw, scripts={"fault_storm": ok}))
    assert {f.check for f in v.findings} == {"no_page_fault_records", "output_unreadable"}


def test_37_crashed_pc_sampling_runs_fail():
    m = _mod("_case_pcs_xcc_and_code")

    def readers(sub, args):
        if sub == "pcs_csv":
            return {"samples": 9, "outside_dispatches": 0, "no_instruction": 0, "xcc_column": "none", "unreadable": []}
        return {"json_samples": 9, "json_xccs_seen": 1, "unreadable": []}

    hw = {"pcs_methods": ["host_trap"], "num_xcc": 1}
    assert m.run(Ctx(readers=readers, hw=hw)).status == PASS
    v = m.run(Ctx(runs={"run_json": (SEGV, "")}, readers=readers, hw=hw))
    assert [(f.where, f.check) for f in v.findings] == [("run_json", "run_failed")]


def test_38_run_without_the_neighbour_is_judged_and_the_neighbour_is_bounded():
    m = _mod("_case_att_preemption")
    clean = m.summary(0, {"att_files": 3, "decoded_json": 12}, "ok")
    assert m.judge({**clean, "decoded_json": 0}, clean) == "fail_plain"
    readers = lambda s, a: {"att_files": 3, "decoded_json": 12}  # noqa: E731
    ok = {"rc": 0, "output": "ok", "neighbour_runs": 0, "neighbour_failed": 0, "neighbour_timeouts": 0}
    churn = {**ok, "neighbour_runs": 40}
    hw = {"att": True, "se_count": 32}
    assert m.run(Ctx(readers=readers, hw=hw, scripts={"plain": ok, "churn": churn})).status == PASS
    v = m.run(Ctx(readers=readers, hw=hw, scripts={"plain": {**ok, "rc": SEGV}, "churn": churn}))
    assert [(f.where, f.check) for f in v.findings] == [("plain", "run_failed")]
    v = m.run(Ctx(readers=readers, hw=hw, scripts={"plain": ok, "churn": {**churn, "neighbour_timeouts": 1}}))
    assert v.status == INFRA_ERROR


LOST = (
    "ok\nW1217 profile_interface.cpp:58] Data Lost: The profiler dropped part of the trace due to bandwidth "
    "limitations.\n"
)


def test_38_gfx950_bandwidth_loss_is_reported_only_when_the_run_alone_shows_it():
    """38 on gfx950: a 'Data Lost' (no buffer-full message) with the neighbour is the documented bandwidth loss when a
    run without the neighbour shows it too (repeated up to ALONE_REPEATS times); else it fails; other GPUs unchanged."""
    m = _mod("_case_att_preemption")
    readers = lambda s, a: {"att_files": 32, "decoded_json": 2020}  # noqa: E731
    ok = {"rc": 0, "output": "ok", "neighbour_runs": 0, "neighbour_failed": 0, "neighbour_timeouts": 0}
    churn = {**ok, "output": LOST, "neighbour_runs": 670}
    gfx950 = {"att": True, "se_count": 32, "gfx": "gfx950"}
    # the second run alone loses data too: reported, PASS
    scripts = {"plain": ok, "churn": churn, "plain_1": ok, "plain_2": {**ok, "output": LOST}}
    v = m.run(Ctx(readers=readers, hw=gfx950, scripts=scripts))
    assert v.status == PASS
    assert v.reported
    assert "documented bandwidth loss" in v.reported[0]
    assert len(v.evidence["alone_runs"]) == 3
    # no run alone loses data: the loss across preemption fails
    v = m.run(Ctx(readers=readers, hw=gfx950, scripts={"plain": ok, "churn": churn}))
    assert [(f.where, f.check) for f in v.findings] == [("churn", "thread_trace_across_preemption")]
    assert len(v.evidence["alone_runs"]) == 1 + m.ALONE_REPEATS
    # a buffer-full message is not the bandwidth loss: judged as before
    full = {**churn, "output": LOST + "W SQTT data buffer full, SE(3)\n"}
    v = m.run(Ctx(readers=readers, hw=gfx950, scripts={"plain": ok, "churn": full, "plain_1": {**ok, "output": LOST}}))
    assert v.status == FAIL
    # another GPU: the same loss fails without repeats
    v = m.run(Ctx(readers=readers, hw={**gfx950, "gfx": "gfx942"}, scripts={"plain": ok, "churn": churn}))
    assert v.status == FAIL
    assert "alone_runs" not in v.evidence


def test_38_churn_driver_kills_a_hanging_neighbour(tmp_path, monkeypatch):
    from tests.e2e.profiler.fidelity.drivers import fidelity_driver as fd

    monkeypatch.setattr(fd, "NEIGHBOUR_LIMIT_S", 0.5)
    a = SimpleNamespace(
        cmd=[sys.executable, "-c", "import time; time.sleep(1.5); print('main')"],
        neighbour_cmd=["sleep", "30"],
        log=str(tmp_path / "m.log"),
        neighbour_log=str(tmp_path / "n.log"),
        neighbour=True,
    )
    r = fd.cmd_churn(a)
    assert r["rc"] == 0
    assert r["neighbour_timeouts"] >= 1
    assert r["neighbour_failed"] >= 1


def test_41_crashed_rocprof_sys_run_fails():
    m = _mod("_case_rocprof_sys_kfd_events")
    readers = lambda s, a: {"dbs": 1, "unreadable": 0, "rocm_kfd_%page_fault%": 5}  # noqa: E731
    hw = {"xnack": True}
    assert m.run(Ctx(readers=readers, hw=hw)).status == PASS
    v = m.run(Ctx(runs={"run": (SEGV, "")}, readers=readers, hw=hw))
    assert [f.check for f in v.findings] == ["run_failed"]


def test_50_rocprof_sys_crash_and_the_alone_run(monkeypatch):
    k = _mod("_case_kineto_with_rocprof_sys")
    # the benchmark alone failing is not the clock-gap defect
    assert k.judge(0, 0, 900, 0, "", 5.0, alone_rc=SEGV)[0] == INFRA_ERROR
    assert k.judge(0, 0, 900, 0, "", 5.0, alone_rc=0)[2] == "kineto_clock_gap"
    monkeypatch.setattr(k, "torch_preconditions", lambda ctx: None)
    tprof = 'TPROF {"gpu_events": 4200}\n'
    readers = lambda s, a: {"rocpd": {"kernel": 900}}  # noqa: E731
    assert k.run(Ctx(default=tprof, readers=readers)).status == PASS
    v = k.run(Ctx(runs={"run": (SEGV, tprof)}, default=tprof, readers=readers))
    assert [f.check for f in v.findings] == ["run_failed"]
    v = k.run(Ctx(runs={"alone": (SEGV, "")}, default=tprof, readers=readers))
    assert v.status == INFRA_ERROR


def test_58_container_local_budget_is_in_the_evidence():
    hm = _mod("_case_host_memory_per_mode")
    ctx = Ctx(hw={"spm": True}, scripts={})
    ctx.budget = {"ok": True, "count": 3, "max": 12, "container_local": True}
    ctx.node.python_script = lambda _d, _a, **kw: ("", {"rc": 0, "maxrss_kb": 4096})
    v = hm.run(ctx)
    assert v.status == PASS
    assert v.evidence["spm_budget"] == "3/12 container_local=True"


def test_60_run_that_printed_its_result_and_then_crashed_fails():
    r = _mod("_case_rss_growth")
    ok = {"rc": 0, "maxrss_kb": 478 * 1024, "killed": None, "output": "BENCH launch ns_per_op=900.0"}
    v = r.judge({1000000: ok, 2000000: ok, 4000000: {**ok, "rc": SEGV}}, "gfx942")
    assert v.status == FAIL
    assert [(f.where, f.check) for f in v.findings] == [("calls_4000000", "run_failed")]


def test_62_inline_step_oracle():
    m = _mod("_case_profiled_processes_per_node")
    assert m.step_problems(2, ["0", "1"], {"wall_s": 3.0, "rcs": {"0": 0, "1": 0}}) == []
    p = m.step_problems(2, ["0", "1"], {"wall_s": 3.0, "rcs": {"0": 0, "1": 139}, "outputs": {"1": "boom"}})
    assert [(x.where, x.check) for x in p] == [("n2_gpu1", "run_failed")]
    p = m.step_problems(2, ["0", "1"], {"wall_s": 3.0, "rcs": {"0": 124}})
    assert [(x.where, x.check) for x in p] == [("n2_gpu0", "hung"), ("n2_gpu1", "no_exit_status")]
    p = m.step_problems(1, ["0"], {"rcs": {"0": 0}})
    assert [(x.where, x.check) for x in p] == [("n1", "profiled_run_not_measured")]


def test_71_rank_without_kernels_fails_and_unreadable_rank_files_are_reported():
    r = _mod("_case_rocshmem_trace")
    good = {"rank": "0", "kernels": 3, "rocshmem_records": 20, "functions": 11, "table": 11}
    ctx = Ctx(readers=lambda s, a: {"ranks": [good, {**good, "kernels": 0}], "unreadable": []})
    ctx.optional_program = lambda p: "/b/rocshmem-demo"
    ctx.missing_optional = lambda p: None
    v = r.run(ctx)
    assert v.status == FAIL
    assert v.findings[0].check == "a_traced_rank_has_no_kernel_records"
    ctx = Ctx(runs={"traced": (SEGV, "")}, readers=lambda s, a: {"ranks": [good, good], "unreadable": []})
    ctx.optional_program = lambda p: "/b/rocshmem-demo"
    ctx.missing_optional = lambda p: None
    assert [f.check for f in r.run(ctx).findings] == ["run_failed"]
    ctx = Ctx(readers=lambda s, a: {"ranks": [good], "unreadable": ["/w/t/1/run_results.json"]})
    ctx.optional_program = lambda p: "/b/rocshmem-demo"
    ctx.missing_optional = lambda p: None
    assert "output_unreadable" in [f.check for f in r.run(ctx).findings]


def test_95_discrete_gpu_needs_fault_records_and_a_database():
    m = _mod("_case_apu_unified_memory")
    c = {"dbs": 1, "faults_rec": 2059, "unmaps_rec": 2060, "bad_time": 0}
    assert m.judge_records("x1_managed", "kfd", 1, "managed", False, c, 2048) == []
    assert m.judge_records("x1_managed", "kfd", 1, "managed", False, {**c, "faults_rec": 0}, 2048) == [
        "x1_managed_kfd_no_fault_records_with_xnack"
    ]
    assert m.judge_records("x1_managed", "sys", 1, "managed", False, {}, 2048) == ["x1_managed_sys_no_rocpd_database"]
    assert m.judge_records("x0_managed", "kfd", 0, "managed", False, {**c, "faults_rec": 0}, 2048) == []

    line = "UM mode=managed mib=512 ok=1 wall_ms=12.5 kfd_readable=1 kfd_faults=2048"
    readers = lambda s, a: {**c, "unreadable": 0, **({"faults_rec": 0} if "/t_0_" in a[0] else {})}  # noqa: E731
    ctx = Ctx(default=line, readers=readers, hw={"xnack": True})
    assert m.run(ctx).status == PASS
    v = m.run(Ctx(runs={"x1_malloc_sys": (SEGV, line)}, default=line, readers=readers, hw={"xnack": True}))
    assert [(f.where, f.check) for f in v.findings] == [("x1_malloc_sys", "run_failed")]
    v = m.run(Ctx(runs={"x1_malloc_none2": (1, line)}, default=line, readers=readers, hw={"xnack": True}))
    assert v.status == INFRA_ERROR
    v = m.run(Ctx(default=line, readers=lambda s, a: {}, hw={"xnack": True}))
    assert "x1_managed_kfd_no_rocpd_database" in [f.detail for f in v.findings]


# ---------------------------------------------------------------- 20: interrupts, measured only inside the window


def test_20_mode_outside_the_window_or_without_interrupts_is_not_measured():
    m = _mod("_case_interrupts_per_kernel")
    r = {"cmd_end_s": 3.0, "window_s": 25, "counts": {"20,181": 20000}, "rc": 0}
    assert m.not_measured("kernel", r, True) == ""
    assert "longer than the 25 s" in m.not_measured("pmc", {**r, "cmd_end_s": 40.0}, True)
    assert m.not_measured("kernel", {**r, "counts": {}}, True) == "kernel: no end-of-pipe interrupt counted"
    assert m.not_measured("none", {**r, "counts": {}}, False) == ""
    assert "no command time" in m.not_measured("sys", {"counts": {}}, True)

    iv = {"ready": True, "rc": 0, "output": "", "cmd_end_s": 3.0, "window_s": 25, "counts": {"20,181": 20000}}
    scripts = {k: dict(iv) for k in m.MODES}
    assert m.run(Ctx(scripts=scripts)).status == PASS
    v = m.run(Ctx(scripts={**scripts, "pmc": {**iv, "cmd_end_s": 60.0}}))
    assert v.status == INCONCLUSIVE
    assert "pmc: the command ran 60.0 s" in v.reason
    assert "interrupts_eop_per_kernel_pmc" not in v.metrics
    v = m.run(Ctx(scripts={**scripts, "sys": {**iv, "rc": SEGV}}))
    assert [(f.where, f.check) for f in v.findings] == [("sys", "run_failed")]
    v = m.run(Ctx(scripts={**scripts, "none": {**iv, "rc": 1}}))
    assert v.status == INFRA_ERROR


def _fake_bpftrace(lines: list[str]):
    """A bpftrace stand-in: prints READY, then its map lines after 0.3 s."""
    prog = "import time; print('READY', flush=True); time.sleep(0.3); print(" + repr("\n".join(lines)) + ")"

    def start(_script, _args, out):
        fh = open(out, "w")  # noqa: SIM115 - the child's stdout
        return subprocess.Popen([sys.executable, "-c", prog], stdout=fh, stderr=subprocess.STDOUT), ""

    return start


def test_iv_and_fault_driver_steps(tmp_path, monkeypatch):
    from tests.e2e.profiler.fidelity.drivers import fidelity_driver as fd

    monkeypatch.setattr(fd, "bpftrace_start", _fake_bpftrace(["@iv[20, 181]: 12", "@iv[1, 2]: 3"]))
    a = SimpleNamespace(seconds=25, log=str(tmp_path / "iv.log"), cmd=[sys.executable, "-c", "print('ran')"])
    r = fd.cmd_iv(a)
    assert r["ready"] is True
    assert r["rc"] == 0
    assert r["counts"] == {"20,181": 12, "1,2": 3}
    assert r["window_s"] == 25
    assert 0 <= r["cmd_end_s"] < 25
    assert "ran" in r["output"]
    monkeypatch.setattr(fd, "bpftrace_start", lambda *_a: (None, "no root access (sudo -n failed)"))
    assert fd.cmd_iv(a) == {"ready": False, "why": "no root access (sudo -n failed)"}

    monkeypatch.setattr(fd, "bpftrace_start", _fake_bpftrace(["@f: 7"]))
    a = SimpleNamespace(
        seconds=1, go=str(tmp_path / "go"), log=str(tmp_path / "f.log"), cmd=[sys.executable, "-c", "exit(3)"]
    )
    r = fd.cmd_fault(a)
    assert (r["probe"], r["ref"], r["rc"]) == ("attached", 7, 3)
    monkeypatch.setattr(fd, "bpftrace_start", lambda *_a: (None, "bpftrace not found"))
    r = fd.cmd_fault(SimpleNamespace(**{**a.__dict__, "cmd": ["true"]}))
    assert (r["probe"], r["ref"], r["rc"]) == ("bpftrace not found", None, 0)


# ---------------------------------------------------------------- 28: kill and huge-interval steps


def test_28_kill_step_without_start_up_results_is_infra_error():
    m = _mod("_case_pc_sample_loss")
    full = {"start_before_s": 0.4, "start_before_rc": 0, "start_after_s": 0.5, "start_after_rc": 0}
    assert m.kill_outcome(full) == ("", None)
    # the driver ran into the controller's backstop: no KeyError, INFRA_ERROR
    assert m.kill_outcome({"rc": 124, "timed_out": True})[0].startswith("kill10s: the driver gave no start-up result")
    assert m.kill_outcome({**full, "start_before_rc": 1})[0] == "unprofiled run kill10s_start_before: exit 1"
    infra, f = m.kill_outcome({**full, "start_after_rc": SEGV, "start_after_out": "boom"})
    assert infra == ""
    assert (f.where, f.check, f.known) == ("kill10s_start_after", "run_failed", None)


def test_28_huge_interval_known_tag_needs_its_signature():
    m = _mod("_case_pc_sample_loss")
    two32, plus = 4294967296, 4294968296
    _, f = m.huge_outcome("2pow32", two32, {"rc": 124}, 0)
    assert (f.check, f.known) == ("hung", None)
    # no exit status (backstopped driver): not judged, never the known tag
    infra, f = m.huge_outcome("2pow32", two32, {"stuck": False}, 0)
    assert infra.startswith("iv_2pow32: the driver gave no exit status")
    assert f is None
    # refused before the workload with an error line that does not name the limit: the known generic message
    _, f = m.huge_outcome("2pow32", two32, {"rc": 1, "log": "E1213 00:00:00 1 x.cpp:1] invalid argument"}, 0)
    assert (f.check, f.known) == ("interval_truncated_to_32_bits", "pcs_long_interval")
    # refused naming the limit: fine; refused with nothing printed: new
    assert m.huge_outcome("2pow32", two32, {"rc": 1, "log": "interval exceeds the maximum"}, 0) == ("", None)
    _, f = m.huge_outcome("2pow32", two32, {"rc": 1, "log": ""}, 0)
    assert (f.check, f.known) == ("refused_without_a_message", None)
    # a crash before the workload is new, also at 2^32
    _, f = m.huge_outcome("2pow32", two32, {"rc": SEGV, "log": "E1213 x"}, 0)
    assert (f.check, f.known) == ("run_failed", None)
    # sampled like a short interval / finished but had to be killed: known
    _, f = m.huge_outcome("2pow32_plus_1000", plus, {"rc": 0, "log": "EXPECT k_long=8\n"}, 5000)
    assert f.known == "pcs_long_interval"
    _, f = m.huge_outcome("2pow32_plus_1000", plus, {"rc": -9, "killed": True, "log": "EXPECT k_long=8\n"}, 3)
    assert (f.check, f.known) == ("process_exit_waits_for_the_sampling_interval", "pcs_long_interval")
    assert m.huge_outcome("2pow32_plus_1000", plus, {"rc": 0, "log": "EXPECT k_long=8\n"}, 3) == ("", None)
    # hung before the workload, or exit 0 without it: new
    _, f = m.huge_outcome("2pow32", two32, {"rc": -9, "killed": True, "log": ""}, 0)
    assert (f.check, f.known) == ("hung", None)
    _, f = m.huge_outcome("2pow32", two32, {"rc": 0, "log": ""}, 0)
    assert f.check == "exit_0_without_the_workload"


def test_pcs_kill_driver_steps_are_bounded(tmp_path, monkeypatch):
    drv = importlib.import_module(f"{PKG}.drivers.pcs_kill_driver")
    assert drv.START_LIMIT_S * 4 + 2.5 + 60 < 1500  # below the controller's limit of the kill step
    fake = tmp_path / "rocprofv3"
    fake.write_text("#!/bin/sh\nsleep 30\n")
    fake.chmod(0o755)
    a = SimpleNamespace(app="true", rocprofv3=str(fake), dir=str(tmp_path / "k"), interval=0)
    monkeypatch.setattr(drv.time, "sleep", lambda s: None)
    r = drv.cmd_kill(a)
    assert r["stuck"] is False
    assert {k: r[k] for k in ("start_before_rc", "start_after_rc")} == {"start_before_rc": 0, "start_after_rc": 0}
    assert r["killed_rc"] == -9
    t, rc, _ = drv.timed(["sleep", "5"], tmp_path / "t.log", timeout=0.3)
    assert rc == 124
    assert t < 3
    fake.write_text("#!/bin/sh\necho EXPECT k_long=8\nexit 3\n")
    r = drv.cmd_huge(a)
    assert (r["rc"], r["killed"]) == (3, False)
    assert "EXPECT k_long=8" in r["log"]


# ---------------------------------------------------------------- 43: the area's paired interval

# MI325X, 2026-12-11 (10 pairs, order BAABBABAABABABABBAAB): ns per launch of each run in order
MI325X_ORDER = "BAABBABAABABABABBAAB"
MI325X_NS = [
    1413.5, 1407.9, 1432.7, 1694.0, 1410.1, 1427.6, 1425.2, 1411.4, 1423.2, 1425.6,
    1422.7, 1430.9, 1426.9, 1429.8, 1408.9, 1427.2, 1422.3, 1427.9, 1424.4, 1428.3,
]  # fmt: skip


def test_43_uses_the_paired_rounds_interval_with_the_mi325x_values():
    b = _mod("_case_baseline_vs_baseline")
    labels = [0 if c == "A" else 1 for c in MI325X_ORDER]
    assert labels == b.order(20)
    d, lo, hi = b.paired(labels, MI325X_NS)
    # one pair holds a 1,694 ns outlier (round 2's B): the paired interval is wide, so 1% cannot be shown
    assert (d, lo, hi) == (1.919, -1.848, 5.831)
    assert b.judge(d, lo, hi) == INCONCLUSIVE
    # without that outlier the same pairs show equivalence within 1%
    calm = list(MI325X_NS)
    calm[3] = 1432.0
    d, lo, hi = b.paired(labels, calm)
    assert (d, lo, hi) == (0.221, -0.281, 0.725)
    assert b.judge(d, lo, hi) == PASS
    # the interval is _rounds.interval's (paired per-round log ratios), not an independent resampling
    from tests.e2e.profiler import _rounds

    jobs = [
        {"mode": "AB"[x], "round": i // 2, "rc": 0, "value": v}
        for i, (x, v) in enumerate(zip(labels, calm, strict=True))
    ]
    ci = _rounds.interval(jobs, "A", "B", "value", kind="time", looks=1)
    assert (ci["point"], ci["lo"], ci["hi"], ci["rounds"]) == (0.221, -0.281, 0.725, 10)
    assert "bootstrap" not in pathlib.Path(b.__file__).read_text()


# ---------------------------------------------------------------- 72 / 93: SPM budget


def test_72_and_93_take_the_spm_budget_before_spm_ok():
    fmx = _mod("_feat_matrix")
    ctx = Ctx(hw={"spm": True})
    assert fmx.with_spm_budget(ctx, fmx.CFGS, "x") == (list(fmx.CFGS), "")
    ctx.budget = {"ok": False, "count": 12, "max": 12, "container_local": True}
    names, why = fmx.with_spm_budget(ctx, fmx.CFGS, "x")
    assert "spm_ok" not in names
    assert why == "spm_ok not run: the SPM session budget of this boot is used (12/12) (container_local=True)"
    ctx.budget = {"ok": False, "error": "budget file not writable"}
    assert fmx.with_spm_budget(ctx, fmx.CFGS, "x")[1].startswith("spm_ok not run: budget file not writable")
    # no SPM on the GPU: the matrix skips spm_ok itself, no session is taken
    taken = []
    ctx = Ctx(hw={"spm": False})
    ctx.node.spm_budget = lambda *a: taken.append(a) or {"ok": True}
    assert fmx.with_spm_budget(ctx, fmx.CFGS, "x") == (list(fmx.CFGS), "")
    assert taken == []

    sv = _mod("_case_sriov_guest_features")
    assert "with_spm_budget(ctx, CFGS" in pathlib.Path(sv.__file__).read_text()
    cx = _mod("_case_cpx_feature_set")
    assert pathlib.Path(cx.__file__).read_text().count("with_spm_budget(ctx,") == 2


# ---------------------------------------------------------------- 80: vLLM load client and analysis


def _analyze(tmp_path, rounds: dict, starts: dict[str, list[int]]):
    drv = importlib.import_module(f"{PKG}.drivers.vllm_decode_driver")
    for pid, ts in starts.items():
        d = tmp_path / "kt_kernel" / pid
        d.mkdir(parents=True, exist_ok=True)
        (d / "run_kernel_trace.csv").write_text("Start_Timestamp\n" + "".join(f"{t}\n" for t in ts))
    rf = tmp_path / "rounds.json"
    rf.write_text(json.dumps(rounds))
    return drv.cmd_analyze(SimpleNamespace(out=str(tmp_path), tp=2, mode="kernel", prefix="", rounds_file=str(rf)))


def _rounds_of(itl: float, base: int) -> list:
    """One server's rounds: per shape a LOAD line with its boot-time window (1,000 ns per shape) and ITL."""
    out = []
    for i, (b, n) in enumerate(((64, 64), (64, 192), (256, 64), (256, 192))):
        lo = base + i * 1000
        out.append([b, n, f"LOAD requests={b} errors=0 itl_p50_ms={itl} boot_start_ns={lo} boot_end_ns={lo + 999}"])
    return out


def test_80_cmd_analyze_counts_kernels_per_step_and_latency(tmp_path):
    rounds = {"none": _rounds_of(10.0, 0), "none2": _rounds_of(10.2, 0), "kernel": _rounds_of(10.5, 0)}
    # per worker: 128 kernels in each 64-token window, 256 + 128 * 2 in each 192-token window -> 2 kernels per step
    starts = {
        p: [*range(0, 128), *range(1000, 1000 + 384), *range(2000, 2128), *range(3000, 3000 + 384)] for p in ("1", "2")
    }
    r = _analyze(tmp_path, rounds, starts)
    assert r["workers_with_kernels"] == 2
    assert r["B64_kernels_per_step"] == 2.0
    assert r["worst_worker_dev_pct"] == 0.0
    assert r["B64_itl_none_ms"] == 10.1
    assert r["B64_itl_kernel_ms"] == 10.5
    assert r["B64_spread_pct"] == 1.98
    assert "analysis_missing" not in r


def test_80_load_line_without_keys_is_reported_not_raised(tmp_path):
    v = _mod("_case_vllm_graph_decode")
    kern = _rounds_of(10.5, 0)
    kern[3][2] = "LOAD requests=256 errors=4"  # a round with request errors: no window, no latency
    rounds = {"none": _rounds_of(10.0, 0), "none2": _rounds_of(10.2, 0), "kernel": kern}
    r = _analyze(tmp_path, rounds, {"1": [5, 1005]})
    assert "workers_with_kernels" not in r
    assert r["analysis_missing"] == [
        "kernel_B256_N192:boot_start_ns",
        "kernel_B256_N192:boot_end_ns",
        "kernel_B256_N192:itl_p50_ms",
    ]
    assert "B64_itl_kernel_ms" in r
    assert "B256_itl_kernel_ms" not in r
    # the latency and record checks of what is missing are not judged: INCONCLUSIVE, never a silent PASS
    gaps = v.analysis_gaps({"kernel": r}, {"kernel": 0.8})
    assert gaps[0].startswith("kernel records not judged (missing kernel_B256_N192:boot_start_ns")
    assert any(g.startswith("kernel B256 latency not judged") for g in gaps)
    assert v.judge_paths({"kernel": r}, 2) == []
    out = v.conclude([], {"kernel": r}, None, {}, {"kernel": 0.8})
    assert out.status == INCONCLUSIVE
    assert "latency not judged" in out.reason
    # the round's request errors stay the failure
    out = v.conclude(v.errors({"kernel": kern}, "kernel"), {"kernel": r}, None, {}, {"kernel": 0.8})
    assert out.status == FAIL
    assert [f.detail for f in out.findings] == ["kernel_B256_N192_errors=4"]


def test_80_load_client_is_bounded(monkeypatch):
    drv = importlib.import_module(f"{PKG}.drivers.vllm_decode_driver")

    def slow(*_a, **kw):
        assert kw["timeout"] == drv.LOAD_LIMIT_S
        raise subprocess.TimeoutExpired("load", kw["timeout"])

    monkeypatch.setattr(drv.subprocess, "run", slow)
    line = drv.load(SimpleNamespace(model="m", port=1), 64, 192)
    assert line == f"LOAD requests=64 errors=timeout limit_s={drv.LOAD_LIMIT_S:g}"
    v = _mod("_case_vllm_graph_decode")
    assert v.errors({"kernel": [[64, 192, line]]}, "kernel") == ["kernel_B64_N192_errors=timeout"]
