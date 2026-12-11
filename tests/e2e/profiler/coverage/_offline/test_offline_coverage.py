# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the profiler feature-coverage sub-area (tests/e2e/profiler/coverage): case table, public gate,
known-defect keys, oracles on driver lines, the lab judgement and the node-side helpers. No GPU needed."""

from __future__ import annotations

import importlib
import os
import pathlib
import re
import sqlite3
import sys

import pytest

from tests.common.profiler.verdict import BLOCKED, FAIL, INCONCLUSIVE, INFRA_ERROR, PASS, UNSUPPORTED
from tests.e2e.profiler._runner import expected_known, known_key_problems
from tests.e2e.profiler._subarea import SubArea, case_module, shared_programs
from tests.e2e.profiler.coverage import _cases, _oracles as o
from tests.e2e.profiler.coverage._all import CASES, KNOWN_DEFECTS
from tests.e2e.profiler.coverage._lab import gpu_records_lost, judge, not_started, to_verdict

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

SUB = pathlib.Path(__file__).resolve().parents[1]
DRIVERS = SUB / "drivers"
sys.path.insert(0, str(DRIVERS))

import combo_matrix  # noqa: E402
import labcommon  # noqa: E402

KNOWN = SubArea.here(str(SUB / "conftest.py"), known_defects=KNOWN_DEFECTS).known()
CASE = {c.sid: c for c in CASES}


def keys(ev: dict) -> list[str]:
    return [str(x).split(":", 1)[0] for x in ev.get("known", [])]


# ----------------------------------------------------------------------------------------------- table
def test_expected_known_keys_of_the_coverage_cases():
    sub = SubArea.here(
        str(SUB / "conftest.py"), known_defects=KNOWN_DEFECTS, conditional_known=_cases.CONDITIONAL_KNOWN
    )

    def module_of(c):
        return case_module(c, sub)

    assert known_key_problems(CASES, module_of, sub.known(), sub.conditional()) == []
    exp = {c.sid: expected_known(c, module_of(c), sub.known(), sub.conditional()) for c in _cases.CASES}
    assert {s: k for s, k in exp.items() if k} == {
        "fc_05": ("summary_output_path",),
        "opt_01": ("invalid_kernel_regex_abort",),
        "opt_07": ("att_consecutive_reset", "att_no_intercept_all_se", "att_small_buffer_abort"),
        "opt_08": ("ompt_rocpd_only_no_warning",),
        "opt_09": ("rocjpeg_rocpd_missing",),
        "c_08": ("pmc_filter_still_serialized",),
        "cmb_02": ("spm_output_rocpd_only",),
    }
    # every key of this table is some case's, except the one the lab runner tags for any case
    assert set(_cases.KNOWN_DEFECTS) - set(_cases.CONDITIONAL_KNOWN) <= set().union(*exp.values())


def test_case_ids_unique_and_public():
    ids = [c.id for c in CASES]
    assert len(ids) == len(set(ids))
    for c in CASES:
        assert re.fullmatch(rf"rpo_\d{{3}}_{c.sid}", c.id), c.id
        assert re.fullmatch(r"[a-z0-9_]+", c.sid), c.sid


def test_nightly_cases_run_no_pc_sampling_thread_trace_or_spm():
    """PC-sampling sessions depend on other jobs on the node, thread trace can reset every GPU, SPM sessions per boot
    are limited: such cases run weekly on a reserved node."""
    nightly = [c for c in CASES if c.ci == "nightly"]
    assert nightly
    assert not [c.id for c in nightly if {"pcs", "pcs_host_trap", "pcs_stochastic", "att", "spm"} & set(c.features)]
    assert not {"rpo_107_fc_06", "rpo_110_cb_04"} & {c.id for c in nightly}


def test_drivers_and_programs_exist():
    progs = shared_programs()
    for c in CASES:
        for d, _ in ((c.driver, c.args), *c.then):
            assert (DRIVERS / d).is_file(), (c.id, d)
        assert set(c.binaries) <= progs, (c.id, set(c.binaries) - progs)
        assert set(c.optional) <= progs, (c.id, set(c.optional) - progs)


def test_every_known_key_is_defined():
    text = "".join(f.read_text() for f in SUB.glob("_oracles*.py"))
    used = set(re.findall(r'known\(\s*ev,\s*"([a-z_]+)"', text))
    used |= {k for k, _rcs in o.ATT_OPTION_KNOWN.values()} | {"spm_session_stuck", "kineto_clock_gap"}
    assert used, "no known() calls found"
    assert used <= set(KNOWN), sorted(used - set(KNOWN))


def test_public_gate():
    """No tracker ids or finding numbers in the sub-area (public repository)."""
    rx = re.compile(r"[A-Z]{2,}-[0-9]+|\bF[0-9]{2,3}\b")
    for f in SUB.rglob("*.py"):
        bad = rx.findall(f.read_text())
        assert not bad, (f.name, bad[:5])


# ----------------------------------------------------------------------------------------------- oracles
FC05 = (
    "feat stats rc=0 wall_s=0.5 files[summary.txt.txt:4KB results.db:x=1] kernels[k_compute=1100] errors=0 done=True "
    "summary_bytes=-\n"
    "feat summary_groups rc=0 wall_s=0.5 files[summary.txt.txt:4KB] kernels[] errors=0 done=True summary_bytes=-\n"
    "feat summary_doc_name rc=0 wall_s=0.6 files[123_filename.txt:34KB] kernels[] errors=0 done=True summary_bytes=-\n"
    "feat summary_stderr rc=0 wall_s=0.5 files[] kernels[] errors=0 done=True summary_bytes=- summary_rows_stdout=5 "
    "summary_rows_stderr=0\n"
    "feat summary_default rc=0 wall_s=0.5 files[] kernels[] errors=0 done=True summary_bytes=- summary_rows_stdout=5 "
    "summary_rows_stderr=0\n"
)


def test_feat_summary_defect_known_only():
    v, ev = o.feat_oracle("fc_05")(FC05)
    assert v == "FAIL"
    assert keys(ev) == ["summary_output_path"]
    assert "new" not in ev
    vd = to_verdict(CASE["fc_05"], v, ev)
    assert vd.status == FAIL
    assert all(f.known == "summary_output_path" for f in vd.findings)


def test_feat_unfiled_config_is_reported_not_judged():
    text = (
        "feat kfd rc=0 wall_s=1 files[results.db:regions=KFD_PAGE_MIGRATE:7] kernels[] errors=0 done=True "
        "summary_bytes=-\n"
        "feat kfd_pages_xnack rc=0 wall_s=1 files[results.db:regions=KFD_PAGE_FAULT:72] kernels[] errors=0 done=True "
        "summary_bytes=-\n"
        "feat kfd_queue rc=0 wall_s=0.4 files[] kernels[] errors=0 done=True summary_bytes=-\n"
    )
    v, ev = o.feat_oracle("fc_02")(text)
    assert v == "PASS"
    assert ev["reported"]
    assert "kfd_queue" in ev["reported"][0]


def test_feat_exact_count_does_not_match_larger():
    line = "feat event rc=0 wall_s=1 files[] kernels[k_compute=11000] errors=0 done=True summary_bytes=-\n"
    v, ev = o.feat_oracle("fc_01")(line)
    assert v == "FAIL"
    assert "event" in ev["new"]


def test_feat_refusal_and_unsupported():
    text = (
        "feat c_spm_kt rc=0 wall_s=1 files[] kernels[k_compute=1100] errors=0 done=True summary_bytes=-\n"
        "feat c_spm_pmc rc=1 wall_s=1 files[] kernels[] errors=1 "
        "first=Fatal error: SPM and counters cannot be combined "
        "done=False summary_bytes=-\n"
        "feat c_spm_pcs rc=134 wall_s=1 files[] kernels[] errors=1 first=F1206 cannot done=False summary_bytes=-\n"
    )
    v, ev = o.feat_oracle("cb_06")(text)
    assert v == "FAIL"
    assert "c_spm_pcs" in ev["new"]
    assert "c_spm_pmc" not in ev["new"]
    v, ev = o.feat_oracle("cb_06")("".join(f"feat {c} skipped=unsupported(spm)\n" for c in o.FEAT["cb_06"]))
    assert v == "SKIP_UNSUPPORTED"
    v, ev = o.feat_oracle("cb_06")("".join(f"feat {c} skipped=unsupported(spm_budget)\n" for c in o.FEAT["cb_06"]))
    assert v == "SKIP_BLOCKED"
    assert "budget" in ev["reason"]


def test_feat_budget_skipped_configurations_are_not_a_pass():
    ok = "feat c_spm_kt rc=0 wall_s=1 files[] kernels[k_compute=1100] errors=0 done=True summary_bytes=-\n"
    text = ok + "".join(f"feat {c} skipped=unsupported(spm_budget)\n" for c in list(o.FEAT["cb_06"])[1:])
    v, ev = o.feat_oracle("cb_06")(text)
    assert v == "INCONCLUSIVE"
    assert ev["reason"].startswith("configurations_not_run(spm_session_budget")
    assert all(c in ev["reason"] for c in list(o.FEAT["cb_06"])[1:])
    assert to_verdict(CASE["cb_06"], v, ev).status == INCONCLUSIVE


def test_opt07_known_and_new_aborts():
    names = "att_base att_no_intercept att_res_hsa att_res_default att_buf_1mb att_consecutive att_serialize"
    lines = {n: f"opt {n} rc=0 wall_s=1 files=[] kernels=[] agents=[] note=[]" for n in names.split()}
    lines["att_no_intercept"] = "opt att_no_intercept skipped=risky(x)"
    lines["att_consecutive"] = "opt att_consecutive skipped=risky(x)"
    lines["att_buf_1mb"] = "opt att_buf_1mb rc=134 wall_s=1 files=[] kernels=[] agents=[] note=[]"
    v, ev = o.opt07(lines)
    assert v == "FAIL"
    assert keys(ev) == ["att_small_buffer_abort"]
    assert "new" not in ev
    lines["att_base"] = "opt att_base rc=139 wall_s=1 files=[] kernels=[] agents=[] note=[]"
    v, ev = o.opt07(lines)
    assert ev["new"] == "att_base"


def test_opt01_invalid_regex_outcomes():
    assert o.bad_regex_outcome("opt kt_bad_include rc=134 app_done=0 names_regex=0 regex_exception=1") == "abort"
    assert o.bad_regex_outcome("opt kt_bad_include rc=0 app_done=1 names_regex=0 regex_exception=0") == "ignored"
    assert o.bad_regex_outcome("opt kt_bad_include rc=1 app_done=0 names_regex=1 regex_exception=0") == "refused"
    assert o.bad_regex_outcome("opt kt_bad_include rc=1 app_done=0 names_regex=0 regex_exception=0") == "silent_failure"


def test_opt_shipped_samples_missing_is_unsupported():
    names = "rocdecode_csv rocdecode_rocpd rocjpeg_csv rocjpeg_rocpd rocjpeg_sys_rocpd"
    text = "".join(f"opt {n} missing_app=/x/share/rocjpeg/bin/jpegdecode\n" for n in names.split())
    v, _ev = o.opt_oracle(names, o.opt09, shipped_apps=True)(text)
    assert v == "SKIP_UNSUPPORTED"


def test_combo_spm_csv_loss_known():
    text = "FORMATS: {'OK': 22, 'LOST': 1}\n  LOST    spm@csv          rc=0 kernels 0<2160\n"
    v, ev = o.combo_oracle("formats")(text)
    assert v == "FAIL"
    assert keys(ev) == ["spm_output_rocpd_only"]
    assert "new" not in ev
    text = "FORMATS: {'OK': 22, 'LOST': 2}\n  LOST    spm@csv          rc=0 x\n  LOST    kt@csv           rc=0 y\n"
    v, ev = o.combo_oracle("formats")(text)
    assert ev["new"] == "LOST:kt@csv"


# ----------------------------------------------------------------------------------------------- lab judgement
def test_judge_infra_and_spm_and_idle():
    c = CASE["fc_01"]
    v, ev = judge(c, "LAB_INFRA_ERROR missing_binary=x\n", 1)
    assert v == "INFRA_ERROR"
    ok = "".join(
        f"feat {n} rc=0 wall_s=1 files[] kernels[] errors=0 done=True summary_bytes=-\n" for n in o.FEAT["fc_09"]
    )
    v, ev = judge(CASE["fc_09"], ok, 2)
    assert v == "INFRA_ERROR"
    assert "driver_exited_2" in ev["reason"]
    v, ev = judge(CASE["fc_09"], ok + "spm_leftover pids=[123:D]\n", 0)
    assert v == "FAIL"
    assert keys(ev)[-1] == "spm_session_stuck"


def test_to_verdict_mapping():
    c = CASE["opt_02"]
    vd = to_verdict(c, "PASS", {"agent_absolute": "Agent_4:10", "x": 3, "kind": "measurement"})
    assert vd.status == PASS
    assert vd.metrics == {"opt_02_x": 3.0}
    assert to_verdict(c, "SKIP_NO_TOOL", {"reason": "r"}).status == BLOCKED
    assert to_verdict(c, "SKIP_UNSUPPORTED", {"reason": "r"}).status == UNSUPPORTED
    assert to_verdict(c, "INCONCLUSIVE", {"reason": "r"}).status == INCONCLUSIVE
    assert to_verdict(c, "INFRA_ERROR", {"reason": "r"}).status == INFRA_ERROR
    vd = to_verdict(c, "FAIL", {"a": 1})
    assert vd.status == FAIL
    assert vd.findings[0].known is None


LOADER = "note=[python3: error while loading shared libraries: libpython3.12.so.1.0: cannot open shared object file]"


def test_a_run_that_never_started_is_infra_error_not_a_finding():
    lines = "".join(
        f"feat {n} rc=127 wall_s=0.0 files[] kernels[] errors=0 done=False summary_bytes=-\n" for n in o.FEAT["fc_01"]
    )
    v, ev = judge(CASE["fc_01"], lines, 0)
    assert v == "INFRA_ERROR"
    assert ev["reason"] == "a_run_of_the_driver_did_not_start(feat_kt_rc=127)"
    assert ev["oracle_verdict"] == "FAIL"
    assert "new" not in ev
    opt = "".join(f"opt {n} rc=127 wall_s=0.0 files=[] kernels=[] agents=[] {LOADER}\n" for n in ("kt_bad_include",))
    assert judge(CASE["opt_01"], opt, 0)[0] == "INFRA_ERROR"
    ok = "opt x attach_rc=1 target_rc=127 kernels=0\n"  # another program's status, not a run of this driver
    assert not_started(ok) == ""


def test_opt_02_needs_every_agent_index_run():
    names = ("agent_absolute", "agent_relative", "agent_type-relative")
    good = "".join(f"opt {n} rc=0 wall_s=0.3 files=[] kernels=[k:10] agents=[Agent 3:10] note=[]\n" for n in names)
    assert CASE["opt_02"].oracle(good)[0] == "PASS"
    bad = good.replace("opt agent_relative rc=0", "opt agent_relative rc=1")
    v, ev = CASE["opt_02"].oracle(bad)
    assert v == "INFRA_ERROR"
    assert ev["reason"] == "agent_index_runs_without_records:agent_relative"
    empty = good.replace("agents=[Agent 3:10]", "agents=[]")
    assert CASE["opt_02"].oracle(empty)[0] == "INFRA_ERROR"
    broken = "".join(f"opt {n} rc=127 wall_s=0.0 files=[] kernels=[] agents=[] {LOADER}\n" for n in names)
    assert judge(CASE["opt_02"], broken, 0)[0] == "INFRA_ERROR"


def test_base_env_keeps_the_inherited_library_path(monkeypatch):
    monkeypatch.setenv("LD_LIBRARY_PATH", "/py/3.12/lib:/rocm/lib")
    assert labcommon.base_env("/rocm")["LD_LIBRARY_PATH"] == "/rocm/lib:/py/3.12/lib"
    assert labcommon.base_env("/rocm", llvm=True)["LD_LIBRARY_PATH"] == "/rocm/lib:/rocm/lib/llvm/lib:/py/3.12/lib"
    monkeypatch.delenv("LD_LIBRARY_PATH")
    assert labcommon.base_env("/rocm")["LD_LIBRARY_PATH"] == "/rocm/lib"


def test_gpu_records_lost():
    assert gpu_records_lost({"kernels_roctx_sel": 0})
    assert not gpu_records_lost({"kernels_roctx_sel": 80})


# ----------------------------------------------------------------------------------------------- node side
def test_spm_budget_counts_per_boot(tmp_path, monkeypatch):
    f = tmp_path / "count"
    monkeypatch.setenv("ROCM_TEST_PROFILER_SPM_BUDGET_FILE", str(f))
    monkeypatch.setenv("ROCM_TEST_PROFILER_SPM_MAX", "2")
    monkeypatch.setattr(labcommon.spm_budget, "boot_id", lambda: "boot-a")  # the shared node helper's budget
    assert labcommon.spm_take()
    assert labcommon.spm_take()
    assert not labcommon.spm_take()
    assert f.read_text().split()[:2] == ["2", "boot-a"]
    monkeypatch.setattr(labcommon.spm_budget, "boot_id", lambda: "boot-b")
    assert labcommon.spm_take()
    f.write_text("8 boot-b (another layer)\n")
    assert not labcommon.spm_take()


def test_capture_keeps_output_that_is_not_utf8(tmp_path):
    rc, out, err = labcommon.capture(
        [sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'a\\xffb'); sys.stderr.buffer.write(b'\\xfe')"],
        env=dict(os.environ),
        timeout=60,
        cwd=tmp_path,
    )
    assert (rc, out, err) == (0, "a\ufffdb", "\ufffd")


def test_hw_gate(tmp_path):
    hwf = tmp_path / "hw.json"
    hwf.write_text('{"pcs_methods": ["host_trap"], "spm": false, "att": true, "xnack": false}')
    hw = labcommon.Hw(str(hwf))
    assert hw.unsupported("--pc-sampling-beta-enabled --pc-sampling-method stochastic") == "pc_sampling_stochastic"
    assert hw.unsupported("--pc-sampling-beta-enabled --pc-sampling-method host_trap") == ""
    assert hw.unsupported("--spm-beta-enabled --spm SQ_WAVES") == "spm"
    assert hw.unsupported("--kfd-trace HSA_XNACK=1") == "xnack"
    assert hw.modes("none", "pcs", "spm", "att") == ["none", "pcs", "att"]


def test_feat_summary(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "run_kernel_trace.csv").write_text("Kernel_Name,Agent_Id\nk_compute(float*),1\nvoid k_graph(int),1\n")
    db = sqlite3.connect(out / "run_results.db")
    db.execute("create table memory_copies(x)")
    db.execute("insert into memory_copies values (1)")
    db.commit()
    db.close()
    log = tmp_path / "app.log"
    log.write_text("EXPECT x\nDONE\nE1205 12:00:00.0 1 tool.cpp:1] rocprofiler error\n")
    s = labcommon.feat_summary(out, log)
    assert "kernel_trace.csv:2" in s
    assert "k_compute=1 k_graph=1" in s
    assert "results.db:memory_copies=1" in s
    assert "errors=1" in s
    assert s.endswith("done=True")


def test_combo_classifier(capsys):
    rec = "combo {n} fmt={f} rc={rc} wall_s=1.0 irq=0 dmesg_new=0 files[results.db:memory_copies={mc}] kernels[k_compute={k}] errors=0 done={d}"  # noqa: E501
    lines = [
        rec.format(n="kt@rocpd", f="rocpd", rc=0, mc=0, k=1100, d=True),
        rec.format(n="copy@rocpd", f="rocpd", rc=0, mc=400, k=0, d=True),
        rec.format(n="kt+copy", f="-", rc=0, mc=399, k=1100, d=True),
        rec.format(n="kt@csv", f="csv", rc=134, mc=0, k=0, d=True),
    ]
    combo_matrix.classify(lines)
    out = capsys.readouterr().out
    assert "PAIRS: {'LOST': 1}" in out
    assert "copy:memory_copies 399<400" in out
    assert "FORMATS: {'CRASH': 1}" in out


@pytest.mark.parametrize("name", sorted(p.name for p in DRIVERS.glob("*.py")))
def test_drivers_import_standard_library_only(name):
    src = (DRIVERS / name).read_text()
    mods = set(re.findall(r"^(?:import|from) (\w+)", src, re.M))
    allowed = {
        "__future__",
        "argparse",
        "ast",
        "collections",
        "contextlib",
        "csv",
        "ctypes",
        "fcntl",
        "glob",
        "json",
        "labcommon",
        "os",
        "pathlib",
        "random",
        "re",
        "shutil",
        "signal",
        "sqlite3",
        "statistics",
        "subprocess",
        "sys",
        "tempfile",
        "threading",
        "time",
        "torch",
        # the shared node_helper modules (standard library only themselves)
        "_node_helper_path",
        "klog",
        "privileged",
        "procs",
        "refusal",
        "rocprofv3_options",
        "spm_budget",
        "stacks",
        "trace_records",
    }
    assert mods <= allowed, mods - allowed


def _driver_names(driver: str, rx: str) -> set[str]:
    return set(re.findall(rx, (DRIVERS / driver).read_text()))


def test_feature_configs_exist_in_the_driver():
    import feat_matrix

    names = {n for n, _o, _e in feat_matrix.configs(labcommon.Hw(None), "0")}
    for sid, cfgs in o.FEAT.items():
        assert set(cfgs) <= names, (sid, set(cfgs) - names)
        assert set(o.UNFILED.get(sid, {})) <= set(cfgs), sid


def test_tool_and_option_names_exist_in_the_drivers():
    tools = _driver_names("tools_matrix.py", r'm\.run\(\s*"(\w+)"')
    opts = _driver_names("opt_cov.py", r'c\.run\(\s*f?"(\w+)')
    opts |= {f"agent_{x}" for x in ("absolute", "relative", "type-relative")}
    for c in CASES:
        names = [a for a in c.args if not a.startswith(("-", "{"))]
        if c.driver == "tools_matrix.py":
            assert set(names) <= tools, (c.id, set(names) - tools)
        if c.driver == "opt_cov.py":
            assert set(names) <= opts, (c.id, set(names) - opts)


def test_combo_pc_samples_judged_by_plausibility(capsys):
    rec = (
        "combo {n} fmt={f} rc=0 wall_s=1.0 irq=0 dmesg_new=0 files[results.db:memory_copies={mc},pc_samples={ps}] "
        "kernels[k_compute=1100] errors=0 done=True"
    )

    def classify(ps):
        combo_matrix.classify(
            [
                rec.format(n="pcs@rocpd", f="rocpd", mc=0, ps=1864),
                rec.format(n="copy@rocpd", f="rocpd", mc=400, ps=0),
                rec.format(n="copy+pcs", f="-", mc=400, ps=ps),
            ]
        )
        return capsys.readouterr().out

    assert "PAIRS: {'OK': 1}" in classify(1688)
    assert "pcs:pc_samples 900<0.5x1864" in classify(900)
    assert "pc_samples missing" in classify(0)


def test_att_cost_reads_the_grid_columns(tmp_path):
    import att_spm_cost

    def rows(cols, grid):
        head = "Kernel_Name,Dispatch_Id,Start_Timestamp,End_Timestamp," + cols + "\n"
        body = "".join(
            f'"k_compute(float*, int)",{i},{1000 + 100 * i},{1000 + 100 * i + (400 if i == 0 else 90)},{grid}\n'
            for i in range(10)
        )
        return head + body + f'"k_compute(float*, int)",99,1,2,{grid.replace("1048576", "64")}\n'

    for cols, grid in (("Grid_Size_X,Grid_Size_Y,Grid_Size_Z", "1048576,1,1"), ("Grid_Size", "1048576")):
        f = tmp_path / "k.csv"
        f.write_text(rows(cols, grid))
        assert "traced_dispatch_us=0.4 other_median_us=0.1 ratio=4.4" in att_spm_cost.att_line(f, "default", 1, 0)


def test_torch_case_needs_pytorch_for_the_profilers_rocm():
    """The coverage PyTorch case uses the area's one PyTorch rule (_torch_env)."""
    import itertools
    from types import SimpleNamespace

    from tests.e2e.profiler.coverage._lab import torch_precondition

    hosts = itertools.count()

    def ctx(probe_out: str, rc: int = 0):
        host = f"h{next(hosts)}"  # the precondition is cached per node

        def run(argv, **_kw):
            if argv[0].endswith("hipconfig"):
                return SimpleNamespace(rc=0, output="7.18.42\n")
            return SimpleNamespace(rc=rc, output=probe_out)

        return SimpleNamespace(
            run=run,
            work="/w",
            torch_python="/py",
            node=SimpleNamespace(rock_dir="/r"),
            facts=lambda: {"hostname": host},
            log=lambda _m: None,
        )

    assert [c.id for c in CASES if c.torch] == ["rpo_205_t_22"]
    v = torch_precondition(ctx("TORCH_HIP 7.16.1 TORCH 2.9.1+rocm7.16.1\nTORCH_GPU yes\n"))
    assert v.status == UNSUPPORTED
    assert "PyTorch runs HIP 7.16.1, the profiler under test (--rock-dir) belongs to HIP 7.18.42" in v.reason
    assert torch_precondition(ctx("TORCH_HIP 7.18.42 TORCH 2.15.0\nTORCH_GPU yes\n")) is None
    assert torch_precondition(ctx("TORCH_HIP 7.18.42 TORCH 2.15.0\nTORCH_GPU no\n")).status == INFRA_ERROR
    assert torch_precondition(ctx("PROBE_MISSING torch torch\n", rc=3)).status == UNSUPPORTED
    assert torch_precondition(ctx("PROBE_IMPORT_ERROR torch OSError: x\n", rc=4)).status == INFRA_ERROR


# ------------------------------------------------------------------ observations the node cannot make (CI containers)
def test_observation_unavailable_on_the_node_is_not_applicable():
    occ = "occ unavailable why=[needs the host pid namespace: KFD sysfs names processes by their host pid]"
    v, ev = o.obs_oracle("occ ", o.ob12)(occ + "\n")
    assert v == "SKIP_UNSUPPORTED"
    assert (
        ev["reason"] == "occ cannot be observed on this node: needs the host pid namespace: KFD sysfs names "
        "processes by their host pid"
    )
    assert to_verdict(CASE["ob_12"], v, ev).status == UNSUPPORTED
    cg = "cg unavailable why=[systemd-run --user --scope failed (rc 1): Failed to connect to bus: No medium found]"
    v, ev = o.obs_oracle("cg ", o.ob13)(cg + "\n")
    assert (v, ev["reason"].split(": ", 1)[0]) == ("SKIP_UNSUPPORTED", "cg cannot be observed on this node")
    v, ev = o.obs_oracle("cg ", o.ob13)("cg none rc=1 scope=none \ncg kt rc=0 scope=/x usage_usec 5000\n")
    assert (v, ev["reason"]) == ("INFRA_ERROR", "no_cpu.stat_values_without_a_profiler(rc=1)")
    full = "".join(f"occ {m} rc=0 samples=10 busy=9 max={40 + i}\n" for i, m in enumerate(("none", "kt", "sys", "pmc")))
    v, ev = o.obs_oracle("occ ", o.ob12)(full)
    assert v == "PASS"
    assert ev["none"] == 40


def test_obs_check_access_probes(tmp_path, monkeypatch):
    import obs_check

    real_stat = obs_check.os.stat
    monkeypatch.setattr(
        obs_check.os,
        "stat",
        lambda p, *a, **k: type("S", (), {"st_ino": 4026532000})() if p == "/proc/self/ns/pid" else real_stat(p),
    )
    assert obs_check.occ_unavailable().startswith("needs the host pid namespace")
    monkeypatch.setattr(obs_check.os, "stat", real_stat)
    fake = tmp_path / "systemd-run"
    fake.write_text("#!/bin/sh\necho 'Failed to connect to bus: No medium found' >&2\nexit 1\n")
    fake.chmod(0o755)
    env = {"PATH": f"{tmp_path}:/usr/bin:/bin"}
    assert obs_check.cg_unavailable(env) == (
        "systemd-run --user --scope failed (rc 1): Failed to connect to bus: No medium found"
    )
    fake.write_text("#!/bin/sh\nexit 0\n")
    monkeypatch.setattr(obs_check, "scope_dir", lambda unit: None)
    assert obs_check.cg_unavailable(env).endswith("its scope is not under /sys/fs/cgroup/user.slice here")
    monkeypatch.setattr(obs_check, "scope_dir", lambda unit: tmp_path)
    assert obs_check.cg_unavailable(env) == ""
    assert obs_check.cg_unavailable({"PATH": str(tmp_path / "none")}).startswith("systemd-run cannot start")


def test_gdb_ptrace_refusal_line_and_dc_session_caps(tmp_path, monkeypatch, capsys):
    import batch_d
    import batch_g

    gdb = (
        "warning: the /proc/sys/kernel/yama/ptrace_scope setting of 1 might prevent attaching\n"
        "ptrace: Operation not permitted.\nNo agents are currently active.\n"
    )
    assert labcommon.count_lines(gdb, batch_g.PTRACE_DENIED) == 1
    assert labcommon.count_lines("Attaching to process 12\nAMDGPU Agent 1\n", batch_g.PTRACE_DENIED) == 0
    b = batch_d.Batch.__new__(batch_d.Batch)
    b.env = {}
    for capeff, line in (
        ("000001ffffffffff", "perfmon=1 sys_admin=1"),
        ("00000000a82425fb", "perfmon=0 sys_admin=1"),
        ("00000000a80425fb", "perfmon=0 sys_admin=0"),
    ):
        monkeypatch.setattr(batch_d.lc, "capture", lambda *a, c=capeff, **k: (0, f"Name:\tcat\nCapEff:\t{c}\n", ""))
        b.session_caps()
        assert capsys.readouterr().out.strip().endswith(f"session_caps {line}")
    monkeypatch.setattr(batch_d.lc, "capture", lambda *a, **k: (1, "", "sudo: a password is required"))
    b.session_caps()
    assert capsys.readouterr().out.strip().endswith("session_caps unknown")
    (tmp_path / "dc_plain_r1").mkdir()
    log = tmp_path / "dc_plain_r1" / "daemon.log"
    log.write_text(
        "READY\nW1208 09:34:41 ioctl.cpp:102] Device 6421 could not be locked for profiling due to lack of "
        "permissions (capability SYS_PERFMON)\n"
    )
    b.perm_warning([log])
    out = capsys.readouterr().out
    assert "perm_warning src=dc_plain_r1/daemon.log:2 text=[W1208 09:34:41 ioctl.cpp:102 Device 6421 could not" in out


GRAPH_TEXT = """bare chain 64 256 | mode=chain launched=16512 host_us_per_node=1.469 |
kernel chain 64 256 | mode=chain launched=16512 host_us_per_node=4.138 | records=16512 missing=0 end<=start=0
pmc chain 256 64 |  | NO_TRACE rc=139
bare eager 256 64 | mode=eager launched=16896 host_us_per_node=1.457 |
pmc eager 256 64 | mode=eager launched=16896 host_us_per_node=81.811 | records=16896 missing=0 end<=start=0
bare ooo 50 | mode=ooo launched=3328 host_us_per_node=313.891 |
kernel ooo 50 | mode=ooo launched=3328 host_us_per_node=316.595 | records=3328 missing=0 end<=start=0
pmc ooo 50 | mode=ooo launched=3328 host_us_per_node=362.014 | records=3328 missing=0 end<=start=0
"""


def test_graph_cases_judge_only_their_own_configurations():
    """A crash in g_01's chain section (2026-12-10 CI run) fails g_01 only; g_04 and g_06 judge the out-of-order
    section, g_06 only its --pmc runs and reports their cost."""
    v, ev = o.graph_oracle("g_01")(GRAPH_TEXT)
    assert v == "FAIL"
    assert ev["new"].startswith("pmc_chain_256_64")
    v, ev = o.graph_oracle("g_04")(GRAPH_TEXT)
    assert (v, ev["traced_cases"]) == ("PASS", 2)
    v, ev = o.graph_oracle("g_06")(GRAPH_TEXT)
    assert (v, ev["traced_cases"]) == ("PASS", 1)
    assert ev["pmc_ooo_50_host_us_per_node_x"] == 1.15
    assert o.graph_oracle("g_06")(GRAPH_TEXT.replace("pmc ooo", "sys ooo"))[0] == "INFRA_ERROR"
    assert {c.sid: c.args for c in _cases.CASES if c.sid in ("g_01", "g_04", "g_06")}.keys() == {"g_01", "g_04", "g_06"}
    assert len({c.args for c in _cases.CASES if c.sid in ("g_01", "g_04", "g_06")}) == 1  # one shared run


L2_HALO = (
    "l2legacy mode={m} run1 user_rc=0 daemon_rc=0 TCC_HIT=NA reason=x TCC_MISS=NA reason=x hit_rate=NA "
    "expected_line_reads=6553600000 seconds=0.95\n"
)
L2_BM = (
    "l2legacy mode={m} run1 user_rc=0 daemon_rc=0 TCC_HIT=6560026311 TCC_MISS=1843847 hit_rate=99.97% "
    "expected_line_reads=6553600000 seconds=0.096\n"
)
L2_CI = (
    "l2legacy mode={m} run1 user_rc=0 daemon_rc=0 TCC_HIT=0 TCC_MISS=2021 hit_rate=0.0% "
    "expected_line_reads=6553600000 seconds=0.095\n"
)
DUR = "dur kernel=a(20000) mode=kt run1 rc=0 median_us=10.5\ndur kernel=a(20000) mode=sys run1 rc=0 median_us=11.0\n"


def test_c11_l2_hit_rates_not_measured_from_a_blind_session():
    modes = ("plain", "kt", "kt_legacy")
    v, ev = o.d_dur(DUR + "".join(L2_BM.format(m=m) for m in modes))
    assert v == "PASS"
    assert ev["l2_hit_plain"] == 99.97
    v, ev = o.d_dur(DUR + "session_caps perfmon=0 sys_admin=0\n" + "".join(L2_CI.format(m=m) for m in modes))
    assert v == "PASS"  # the duration half stays judged
    assert ev["l2_hit_kt"].startswith("not_measured(device_session_without_CAP_PERFMON")
    v, ev = o.d_dur(DUR + "session_caps unknown\n" + "".join(L2_CI.format(m=m) for m in modes))
    assert ev["l2_hit_plain"] == "not_measured(device_session_counted_2021_of_6553600000_line_reads)"
    v, ev = o.d_dur(DUR + "".join(L2_HALO.format(m=m) for m in modes))
    assert ev["l2_hit_kt_legacy"] == "not_measured(TCC_HIT_or_TCC_MISS_not_available_on_this_GPU)"


EVICT = (
    "evict neighbour={n} victim_alive_at_end={a} evicted_ms_no_neighbour_2s=0 evicted_ms_during_10_neighbours={e} "
    "neighbour_runs={r}\n"
)


def test_ob15_needs_a_victim_alive_through_all_neighbour_runs():
    ob = o.obs_oracle("evict ", o.ob15)
    good = "".join(EVICT.format(n=n, a="yes", e=12, r=10) for n in ("plain", "kt", "sys"))
    v, ev = ob(good)
    assert (v, ev["kt"]) == ("PASS", 12)
    v, ev = ob("".join(EVICT.format(n=n, a="no", e=0, r=1) for n in ("plain", "kt", "sys")))
    assert v == "INFRA_ERROR"
    assert "victim_alive_at_end=no,neighbour_runs=1" in ev["reason"]
    v, ev = ob(good + "evict neighbour=sys kfd_entry=missing victim_rc=-9\n")
    assert v == "INFRA_ERROR"
    assert "sys:victim_without_a_KFD_entry" in ev["reason"]
    v, ev = ob("evict unavailable why=[needs the host pid namespace: x]\n")
    assert v == "SKIP_UNSUPPORTED"


def test_pidns_and_dynamic_debug_gates_in_the_drivers():
    src = (DRIVERS / "batch_g.py").read_text()
    assert 'lc.log(f"fp unavailable why=[{why}]")' in src
    assert 'lc.log(f"dyndbg unavailable why=[{why}]")' in src
    assert "lc.kfd_proc_unavailable()" in src
    assert 'lc.log(f"evict unavailable why=[{why}]")' in (DRIVERS / "obs_check.py").read_text()
    bg = importlib.import_module("batch_g")
    off = (
        "/tmp/amd.x/amd/amdgpu/../amdkfd/kfd_events.c:156 [amdgpu]create_signal_event =_ \"Signal event wasn't created "
        'because limit was reached\\n"\n'
        '/tmp/amd.x/amd/amdgpu/../amdkfd/kfd_events.c:531 [amdgpu]kfd_criu_checkpoint_events =_ "Checkpointed '
        'event[%d] id = 0x%08x auto_reset = %x\\n"\n'
    )
    assert not bg.rule_active(off)
    assert bg.rule_active(off.replace("create_signal_event =_", "create_signal_event =p"))
    assert bg.rule_active(off.replace("create_signal_event =_", "create_signal_event =pmf"))
    assert not bg.rule_active("")


TOOL = (
    "tool {n} rc=0 wall_s=1 app_runs=1 files=4 bytes=1KB types=[db:1 ] kernels[k_compute=1100] errors=0 first_error=[] "
    "missing_module=[]\n"
)


def test_fc12_judges_the_instrumented_program_run():
    """fc_12's names reach the driver as its case filter: the instrumented program's run must be one of them, else the
    driver drops it and rs_instrument passes on its exit code alone."""
    assert "rs_run_instrumented" in CASE["fc_12"].args
    ora = CASE["fc_12"].oracle
    rest = ("rs_presets", "rs_trace", "rs_sample", "rs_gpu_metrics", "rs_sample_tool", "rs_instrument", "rs_causal")
    full = "".join(TOOL.format(n=n) for n in rest)
    v, ev = ora(full + TOOL.format(n="rs_run_instrumented"))
    assert v == "PASS"
    skipped = "tool rs_run_instrumented skipped=no_instrumented_binary(/w/feat_app.inst) instrument_last_line=[x]\n"
    v, ev = ora(full + skipped)
    assert v == "FAIL"
    assert ev["new"] == "rs_run_instrumented"
    v, ev = ora(full + TOOL.format(n="rs_run_instrumented").replace("k_compute=1100", "k_compute=0"))
    assert (v, ev["rs_run_instrumented"]) == ("FAIL", "rc0_no_output")
    assert 'lc.log(f"tool rs_run_instrumented skipped={why}")' in (DRIVERS / "tools_matrix.py").read_text()


# ------------------------------------------------------------------ shared node helpers, one option list, root runs

OLD_FEATURES = {
    "kt": "--kernel-trace",
    "hip": "--hip-runtime-trace",
    "hsa": "--hsa-trace",
    "marker": "--marker-trace",
    "copy": "--memory-copy-trace",
    "alloc": "--memory-allocation-trace",
    "scratch": "--scratch-memory-trace",
    "kfd": "--kfd-trace",
    "graph": "--hip-graph-trace",
    "event": "--hip-event-trace",
    "rccl": "--rccl-trace",
    "sys": "--sys-trace",
    "pmc": "--pmc SQ_WAVES",
    "pcs": combo_matrix.PCS,
    "att": "--att --att-shader-engine-mask 0xF --kernel-include-regex k_scratch",
    "spm": "--spm-beta-enabled --spm SQ_WAVES --spm-sample-interval 8192 --spm-sample-interval-unit sclk_cycles",
    "period": "--collection-period 0:2000:0 --collection-period-unit msec",
    "filter": "--kernel-include-regex k_compute",
    "iter": "--kernel-iteration-range [1,[3-5]]",
    "stats": "--stats --summary",
    "rename": "--kernel-rename",
    "minout": "--minimum-output-data 1",
    "gbq": "--group-by-queue",
    "psync": "--process-sync",
}


def test_combo_matrix_options_come_from_the_shared_list():
    assert combo_matrix.features("0xF") == OLD_FEATURES
    assert set(combo_matrix.OPTION) == set(combo_matrix.NAMES)


@pytest.mark.parametrize(
    ("rc", "done", "outcome"),
    [(0, True, None), (1, False, "REFUSED"), (1, True, "CRASH"), (134, False, "CRASH"), (124, False, "CRASH")],
)
def test_combo_matrix_outcome_uses_the_shared_exit_rules(rc, done, outcome):
    assert combo_matrix.outcome({"rc": rc, "done": done}) == outcome


def test_labcommon_uses_the_shared_node_helper():
    helper = SUB.parents[2] / "common" / "profiler" / "node_helper"
    for mod in (labcommon.procs, labcommon.privileged, labcommon.kernel_log, labcommon.stacks):
        assert pathlib.Path(mod.__file__).resolve().parent == helper
    assert labcommon.kill_group is labcommon.procs.kill_group
    assert labcommon.sudo_ok is labcommon.privileged.sudo_n_ok


def test_labcommon_gdb_stacks_says_why_there_are_none(tmp_path, monkeypatch):
    monkeypatch.setattr(labcommon.stacks.shutil, "which", lambda _n: None)
    assert labcommon.gdb_stacks(1, tmp_path / "s.txt") == "gdb not installed"
    assert "stack not captured: gdb not installed" in (tmp_path / "s.txt").read_text()


def test_lab_runs_as_root_drivers_through_the_wrapper(monkeypatch):
    from types import SimpleNamespace

    from tests.e2e.profiler.coverage import _lab

    calls = []

    class Ctx:
        node = SimpleNamespace(python="python3")
        work = "/w"

        def run(self, argv, **kw):
            calls.append((list(argv), kw))
            return SimpleNamespace(rc=0, output="", timed_out=False)

        def facts(self):
            return {"euid": 1000, "gid": 1000}

    import dataclasses

    c = dataclasses.replace(CASES[0], root=True, as_root=True, then=())
    _lab.run_steps(Ctx(), c, {"D": "/d", "R": "/r", "O": "/o", "G": "0", "G2": "1", "HW": "/h", "B": "/b", "S": "/s"})
    driver, chown = calls[0], calls[-1]
    assert driver[1]["as_root"] is True
    assert "sudo" not in driver[0]
    assert driver[1]["env"]["PYTHONPATH"] == "/d"
    assert chown[0][:2] == ["chown", "-R"]
    assert chown[1]["as_root"] is True


def test_shared_known_keys_are_the_areas():
    from tests.e2e.profiler._constants import KNOWN_DEFECTS as AREA

    for k in ("summary_output_path", "att_no_intercept_all_se", "ompt_rocpd_only_no_warning", "rocjpeg_rocpd_missing"):
        assert k in AREA
        assert k not in _cases.KNOWN_DEFECTS
    assert next(c for c in CASES if c.id.endswith("_cb_03")).ci == "weekly"  # S2 is the nightly one


@pytest.mark.parametrize(
    ("rc", "first", "done", "refused"),
    [(1, "Fatal error: SPM cannot be combined", False, True), (1, "cannot", True, False), (124, "cannot", False, False),
     (1, "Traceback", False, False), (0, "cannot", False, False)],
)  # fmt: skip
def test_feat_refusal_uses_the_shared_definition(rc, first, done, refused):
    line = (
        f"feat c_spm_pmc rc={rc} wall_s=1 files[] kernels[] errors=1 first={first} done={done} summary_bytes=-\n"
        "feat c_spm_pcs rc=1 wall_s=1 files[] kernels[] errors=1 first=cannot done=False summary_bytes=-\n"
        "feat c_spm_kt rc=0 wall_s=1 files[] kernels[k_compute=1100] errors=0 done=True summary_bytes=-\n"
    )
    _v, ev = o.feat_oracle("cb_06")(line)
    assert ("c_spm_pmc" in str(ev.get("new", ""))) is (not refused)


# ----------------------------------------------------------------------------------------------- pre-ready fixes
FEAT_LINE = "feat {} rc=0 wall_s=1 files[results.db:{}] kernels[k_compute=1100,k_graph=800] errors=0 done=True\n"


def test_fc01_judges_graph_and_event_records():
    """--hip-graph-trace and --hip-event-trace must write their own records (50 graph launches, 100 events)."""
    ok = {"graph": "graph_launches=50", "event": "hip_events=100"}

    def run(graph, event):
        text = ""
        for cfg in o.FEAT["fc_01"]:
            extra = {"graph": graph, "event": event}.get(cfg, "memory_copies=400,memory_allocations=5,scratch_memory=1")
            regions = "HIP_COMPILER_API:9/HIP_RUNTIME_API:9/HSA_CORE_API:9/HSA_AMD_EXT_API:9/MARKER_CORE_RANGE_API:7"
            text += FEAT_LINE.format(cfg, f"{extra},regions={regions}")
        return o.feat_oracle("fc_01")(text)

    assert run(ok["graph"], ok["event"])[0] == "PASS"
    v, ev = run("graph_launches=0", ok["event"])
    assert v == "FAIL"
    assert ev["new"].startswith("graph")
    v, ev = run(ok["graph"], "hip_events=99")
    assert ev["new"].startswith("event")


def test_db_summary_counts_graph_launches_and_hip_events(tmp_path):
    db = sqlite3.connect(tmp_path / "x.db")
    for view, n in (("graph_launches", 50), ("hip_events", 100), ("memory_copies", 0)):
        db.execute(f"create table {view} (id)")
        db.executemany(f"insert into {view} values (?)", [(i,) for i in range(n)])
    db.commit()
    db.close()
    s = labcommon._db_summary(tmp_path / "x.db", __import__("collections").Counter())
    assert "graph_launches=50" in s
    assert "hip_events=100" in s


@pytest.mark.parametrize(
    ("lines", "verdict", "why"),
    [
        (
            (
                "none rc=0 max=40 samples=5",
                "kt rc=0 max=30 samples=5",
                "sys rc=0 max=30 samples=5",
                "pmc rc=0 max=8 samples=5",
            ),
            "PASS",
            "",
        ),
        (
            (
                "none rc=0 max=40 samples=5",
                "kt rc=0 samples=0",
                "sys rc=0 max=30 samples=5",
                "pmc rc=0 max=8 samples=5",
            ),
            "INFRA_ERROR",
            "no_occupancy_samples_for_modes:kt",
        ),
        (
            ("none rc=0 max=40 samples=5", "kt rc=0 max=30 samples=5"),
            "INFRA_ERROR",
            "no_occupancy_samples_for_modes:sys,pmc",
        ),
        (
            (
                "none rc=0 max=40 samples=5",
                "kt rc=139 max=1 samples=1",
                "sys rc=0 max=30 samples=5",
                "pmc rc=0 max=8 samples=5",
            ),
            "FAIL",
            "",
        ),
        (
            ("none kfd_process_not_found", "kt rc=0 max=30 samples=5"),
            "INFRA_ERROR",
            "no_occupancy_samples_without_a_profiler(rc=None)",
        ),
    ],
)
def test_measurements_need_every_mode(lines, verdict, why):
    v, ev = o.obs_oracle("occ ", o.ob12)("".join(f"occ {x}\n" for x in lines))
    assert v == verdict
    if why:
        assert ev["reason"] == why
    if verdict == "FAIL":
        assert ev["new"] == "profiled_run_failed:kt:rc139"


def test_ob13_needs_cpu_time_of_every_mode():
    text = "".join(
        f"cg {m} rc=0 scope=/x usage_usec {1000 * (i + 1)} psi=total=1\n"
        for i, m in enumerate(("none", "kt", "sys", "pmc"))
    )
    assert o.obs_oracle("cg ", o.ob13)(text) == (
        "PASS",
        {"cpu_ms_none": 1.0, "cpu_ms_kt": 2.0, "cpu_ms_sys": 3.0, "cpu_ms_pmc": 4.0, "kind": "measurement"},
    )
    v, ev = o.obs_oracle("cg ", o.ob13)(text.replace("cg sys rc=0 scope=/x usage_usec 3000", "cg sys rc=0 scope=none"))
    assert (v, ev["reason"]) == ("INFRA_ERROR", "no_cpu.stat_values_for_modes:sys")


I09 = (
    "   bare: timed copy 1.2 ms\n   memory_copy rows: {} (21 issued) rc={}\n"
    "   sys-trace memory_copy rows: {} (21 issued) rc={}\n"
)


def test_i09_copy_records_equal_the_copies_issued():
    f = o.hyp_oracle("copy")
    assert f(I09.format(21, 0, 21, 0))[0] == "PASS"
    v, ev = f(I09.format(20, 0, 21, 0))
    assert (v, ev["new"]) == ("FAIL", "copy_records_memory_copy_trace:20_of_21")
    v, ev = f(I09.format("", 0, 21, 0))
    assert ev["new"] == "copy_records_memory_copy_trace:no_copy_trace_of_21"
    v, ev = f(I09.format(21, 0, "", 134))
    assert ev["new"] == "copy_records_sys_trace:rc134"
    v, ev = f("   bare: timed copy 1.2 ms\n   memory_copy rows: 21 (21 issued) rc=0\n")
    assert (v, ev["reason"]) == ("INFRA_ERROR", "no_copy_record_line_for:sys-trace memory_copy")
    assert f("   memory_copy rows: 21 (21 issued)\n")[0] == "INFRA_ERROR"


C08 = "filter none total_ms=10\nfilter pmc total_ms=50\nfilter pmc_filter total_ms=12\n"
CODEP = (
    "codep none rc=0 waiter_saw_flag=1\ncodep pmc_filter_cli rc=0 waiter_saw_flag=1\n"
    "codep pmc_filter_input rc=0 waiter_saw_flag=1\n"
)


def test_c08_needs_the_co_dependent_part():
    assert o.bm_cumask_filter(C08 + CODEP)[0] == "PASS"
    v, ev = o.bm_cumask_filter(C08)
    assert (v, ev["reason"]) == ("INFRA_ERROR", "no_codep_lines(the_co-dependent_kernel_part_did_not_run)")
    v, ev = o.bm_cumask_filter(C08.replace("filter pmc total_ms=50\n", "") + CODEP)
    assert (v, ev["reason"]) == ("INFRA_ERROR", "no_total_ms_for:pmc")
    assert to_verdict(CASE["c_08"], *o.bm_cumask_filter(C08 + CODEP)).checked == {"pmc_filter_still_serialized"}


def test_known_tags_need_their_exit_signature():
    names = "att_base att_no_intercept att_res_hsa att_res_default att_buf_1mb att_consecutive att_serialize"
    lines = {n: f"opt {n} rc=0 wall_s=1" for n in names.split()}
    lines["att_buf_1mb"] = "opt att_buf_1mb rc=139 wall_s=1"  # a segfault is not the documented abort
    v, ev = o.opt07(lines)
    assert v == "FAIL"
    assert "known" not in ev
    assert ev["new"] == "att_buf_1mb"
    assert set(ev["checked"]) == {"att_small_buffer_abort", "att_no_intercept_all_se", "att_consecutive_reset"}
    assert o.bad_regex_outcome("opt kt_bad_include rc=139 app_done=0 names_regex=0 regex_exception=0") == "crashed"
    assert o.bad_regex_outcome("opt kt_bad_include rc=134 app_done=0 names_regex=0 regex_exception=0") == "crashed"


def test_checked_keys_reach_the_verdict():
    lines = {
        n: f"opt {n} rc=0 wall_s=1" for n in ("units", "mangled", "truncate", "trunc_pmc_regex", "mangled_pmc_regex")
    }
    lines["kt_bad_include"] = "opt kt_bad_include rc=0 app_done=1"
    lines["kt_bad_exclude"] = "opt kt_bad_exclude rc=0 app_done=1"
    v, ev = o.opt01(lines)
    vd = to_verdict(CASE["opt_01"], v, ev)
    assert vd.checked == {"invalid_kernel_regex_abort"}
    assert "checked" not in vd.evidence


def test_cmb01_thread_trace_crash_on_gfx1151_is_explained_and_new():
    text = (
        "lab_gfx=gfx1151\nPAIRS: {'OK': 221, 'CRASH': 1}\n"
        "  CRASH   att+iter         rc=137 wall=300.0 SQTT memory error received, SE(0)\n"
    )
    v, ev = o.combo_oracle("pairs")(text)
    assert (v, ev["new"]) == ("FAIL", "CRASH:att+iter")
    assert "several dispatches in one run on gfx1151" in ev["reported"][0]
    v, ev = o.combo_oracle("pairs")(text.replace("gfx1151", "gfx942"))
    assert "reported" not in ev
    fm = "FORMATS: {'OK': 2}\ncombo spm@csv fmt=csv rc=0 wall_s=1\n"
    assert o.combo_oracle("formats")(fm)[1]["checked"] == ["spm_output_rocpd_only"]
