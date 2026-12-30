# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the area's node setup before the GPU slot (pre-slot fixture, pinned trace processor), the
missing-tool rule and the rocprofv3-avail source rule (tests/common/profiler/node_setup.py, verdict.missing_tool,
node_helper trace_processor.py and profiler_node.rock_tool). No GPU required."""

from __future__ import annotations

import hashlib
import inspect
import io
import os
import pathlib
import re
import types
import zipfile

import pytest

from tests.common.profiler import node_setup
from tests.common.profiler.node_helper import profiler_node, trace_processor as tp
from tests.common.profiler.verdict import BLOCKED, INFRA_ERROR, missing_tool
from tests.e2e.profiler import _case_avail_sq_waves_description as sqw, conftest as area
from tests.e2e.profiler._constants import CASES

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]


# ----------------------------------------------------------------------------- missing-tool rule


def test_missing_rocm_tool_is_infra_error_and_node_tool_blocked():
    v = missing_tool("rocprofv3-avail", rock=True, detail="no /r/bin/rocprofv3-avail")
    assert v.status == INFRA_ERROR
    assert "--rock-dir" in v.reason
    assert "/r/bin/rocprofv3-avail" in v.reason
    v = missing_tool("cmake", rock=False)
    assert v.status == BLOCKED
    assert "cmake" in v.reason


def test_verdict_module_states_the_rule():
    import tests.common.profiler.verdict as verdict

    doc = " ".join((verdict.__doc__ or "").split())
    assert "BLOCKED (missing privilege, missing" in doc
    assert "node tool)" in doc
    assert "--rock-dir" in doc
    assert "gdb) is BLOCKED" in doc


# ------------------------------------------------------------------------ rocprofv3-avail from the build under test


def test_rock_tool_never_comes_from_path(tmp_path, monkeypatch):
    other = tmp_path / "other" / "bin"
    other.mkdir(parents=True)
    (other / "rocprofv3-avail").write_text("#!/bin/sh\n")
    (other / "rocprofv3-avail").chmod(0o700)
    rock = tmp_path / "rock"
    (rock / "bin").mkdir(parents=True)
    monkeypatch.setenv("PATH", f"{other}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("ROCM_PATH", str(rock))
    assert profiler_node.rock_tool("rocprofv3-avail") == ""  # on PATH only: not the build under test
    (rock / "bin" / "rocprofv3-avail").write_text("#!/bin/sh\n")
    (rock / "bin" / "rocprofv3-avail").chmod(0o700)
    assert profiler_node.rock_tool("rocprofv3-avail") == str(rock / "bin" / "rocprofv3-avail")
    monkeypatch.delenv("ROCM_PATH")
    assert profiler_node.rock_tool("rocprofv3-avail") == ""


def test_facts_and_hw_profile_take_avail_from_the_build_only():
    src = inspect.getsource(profiler_node)
    assert 'shutil.which("rocprofv3-avail")' not in src
    assert src.count('rock_tool("rocprofv3-avail")') == 3


def test_avail_case_without_the_build_tool_is_infra_error():
    ctx = types.SimpleNamespace(facts=lambda: {"rocprofv3_avail": ""}, node=types.SimpleNamespace(rock_dir="/r"))
    v = sqw.run(ctx)
    assert v.status == INFRA_ERROR
    assert "/r/bin/rocprofv3-avail" in v.reason
    assert "PATH" not in v.reason


# ----------------------------------------------------------------------------- pinned trace processor


def _zip(binary: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(tp.MEMBER, binary)
    return buf.getvalue()


def test_trace_processor_env_wins(tmp_path, monkeypatch):
    exe = tmp_path / "tps"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o700)
    monkeypatch.setenv(tp.TP_ENV, str(exe))
    assert tp.provision(dest=tmp_path / "c")["source"] == "env"
    monkeypatch.setenv(tp.TP_ENV, str(tmp_path / "missing"))
    r = tp.provision(dest=tmp_path / "c")
    assert r["path"] == ""
    assert "not an executable" in r["reason"]


def test_trace_processor_no_download_says_why(tmp_path, monkeypatch):
    monkeypatch.delenv(tp.TP_ENV, raising=False)
    r = tp.provision(download=False, dest=tmp_path / "c" / "trace_processor_shell")
    assert r["path"] == ""
    assert "download not allowed" in r["reason"]


def test_trace_processor_download_failure_is_a_reason(tmp_path, monkeypatch):
    monkeypatch.delenv(tp.TP_ENV, raising=False)

    def boom(url, timeout):
        raise OSError("network unreachable")

    r = tp.provision(fetch=boom, dest=tmp_path / "c" / "trace_processor_shell")
    assert r["path"] == ""
    assert r["reason"].startswith("download failed: OSError")


def test_trace_processor_archive_checksum_is_checked(tmp_path, monkeypatch):
    monkeypatch.delenv(tp.TP_ENV, raising=False)
    r = tp.provision(fetch=lambda u, t: _zip(b"not the pinned binary"), dest=tmp_path / "t")
    assert r["path"] == ""
    assert "checksum mismatch" in r["reason"]


def test_trace_processor_binary_checksum_and_install(tmp_path, monkeypatch):
    monkeypatch.delenv(tp.TP_ENV, raising=False)
    data = b"\x7fELF fake trace processor"
    archive = _zip(data)
    monkeypatch.setattr(tp, "ZIP_SHA256", hashlib.sha256(archive).hexdigest())
    r = tp.provision(fetch=lambda u, t: archive, dest=tmp_path / "t" / "trace_processor_shell")
    assert r["path"] == ""
    assert "checksum mismatch in the archive" in r["reason"]
    monkeypatch.setattr(tp, "BIN_SHA256", hashlib.sha256(data).hexdigest())
    dest = tmp_path / "t" / "trace_processor_shell"
    r = tp.provision(fetch=lambda u, t: archive, dest=dest)
    assert r["source"] == "download"
    assert dest.read_bytes() == data
    assert (dest.stat().st_mode & 0o777) == 0o700
    r = tp.provision(fetch=lambda u, t: pytest.fail("the cached copy must be used"), dest=dest)
    assert r["source"] == "cache"


def test_trace_processor_pin_is_a_release_with_both_checksums():
    assert tp.URL.startswith("https://github.com/google/perfetto/releases/download/v")
    assert len(tp.ZIP_SHA256) == 64
    assert len(tp.BIN_SHA256) == 64


def test_trace_processor_property_and_policy():
    assert node_setup.tp_property({"path": "/c/tps", "source": "cache", "version": "v1"}) == "yes: /c/tps (cache, v1)"
    assert node_setup.tp_property({"path": "", "reason": "download failed: x"}) == "no: download failed: x"
    assert node_setup.tp_download_allowed("install")
    assert not node_setup.tp_download_allowed("probe")


class _Request:
    def __init__(self, store):
        self.store, self.props = store, []
        self.config = types.SimpleNamespace(stash=pytest.Stash())

    def getfixturevalue(self, name):
        if name == "_profiler_trace_processor":
            return self.store
        if name == "record_testsuite_property":
            return lambda k, v: self.props.append((k, v))
        raise KeyError(name)


class _Node:
    def __init__(self, res=None, exc=None):
        self.base_env, self.res, self.exc, self.calls = {}, res, exc, 0

    def trace_processor(self, download=True):
        self.calls += 1
        if self.exc:
            raise self.exc
        return self.res


def test_area_trace_processor_check_runs_once_and_forwards_the_path(monkeypatch):
    monkeypatch.setenv(node_setup.TP_ENV, "")  # the check sets it: undone after the test
    monkeypatch.delenv(node_setup.TP_ENV)
    req, node = _Request({}), _Node({"path": "/c/tps", "source": "download", "version": "v57.2", "reason": ""})
    area.trace_processor_check(req, node)
    other = _Node()
    area.trace_processor_check(req, other)
    assert node.calls == 1
    assert other.calls == 0
    assert req.props == [("profiler_trace_processor", "yes: /c/tps (download, v57.2)")]
    assert other.base_env[node_setup.TP_ENV] == "/c/tps"
    assert os.environ[node_setup.TP_ENV] == "/c/tps"


def test_area_trace_processor_check_never_fails_the_case():
    req = _Request({})
    area.trace_processor_check(req, _Node(exc=pytest.fail.Exception("helper gave no result")))
    assert req.props[0][1].startswith("no: provisioning did not run")


# ----------------------------------------------------------------------------- before the GPU slot


def test_pre_slot_fixture_is_first_and_never_takes_a_gpu_slot():
    names = ["_os_deps_autouse", "case", "risky_gate", "profiler_ctx"]
    item = types.SimpleNamespace(fixturenames=names)
    area.pytest_collection_modifyitems([item, types.SimpleNamespace(fixturenames=["x"])])
    assert names[0] == "_profiler_pre_slot"
    area.pytest_collection_modifyitems([item])
    assert names.count("_profiler_pre_slot") == 1
    params = inspect.signature(area._profiler_pre_slot.__wrapped__).parameters
    assert "target_executor" not in params
    assert "cmake_executor" in params


def test_pre_slot_executor_choice():
    cfg = types.SimpleNamespace(getoption=lambda name, default=None: {"--no-gpu": False}.get(name, default))
    remote = object()
    assert node_setup.setup_executor(cfg, remote) is remote
    local = node_setup.setup_executor(cfg, None)
    assert type(local).__name__ == "CpuExecutor"
    assert local.run("true", timeout=30).ok  # usable without a GPU slot or ROCR_VISIBLE_DEVICES
    nogpu = types.SimpleNamespace(getoption=lambda name, default=None: name == "--no-gpu")
    assert node_setup.setup_executor(nogpu, remote) is None
    cont = types.SimpleNamespace(getoption=lambda name, default=None: name == "--container-mode")
    assert node_setup.setup_executor(cont, remote) is None


def test_pre_slot_builds_only_cases_with_programs_and_forwards_the_trace_processor():
    src = pathlib.Path(area.__file__).read_text()
    pre = src[src.index("def _profiler_pre_slot(") : src.index("def pytest_collection_modifyitems")]
    assert re.search(r"if case\.binaries( or case\.optional)?:", pre)
    assert '"_profiler_build_dir"' in pre
    assert "require_risky_allowed" in pre
    assert "node_setup.TP_ENV" in pre
    ctx = src[src.index("def profiler_ctx(") :]
    assert "node_setup.TP_ENV" in ctx[: ctx.index("node = ProfilerNode")]


# ----------------------------------------------------------------------------- tiering


@pytest.mark.parametrize("cid", ["rpo_373_proton_late_import_trace", "rpo_374_proton_late_import_exit"])
def test_pytorch_cases_that_skip_in_every_ci_cell_are_weekly(cid):
    assert next(c for c in CASES if c.id == cid).ci == "weekly"


def test_pre_slot_fixture_runs_with_a_real_case(monkeypatch):
    """The fixture body with the area's real case objects: the setup and, only for a case with programs, the build."""
    calls = []

    class _Node:
        def __init__(self, *a, **kw):
            calls.append("node")

    monkeypatch.setattr(area, "ProfilerNode", _Node)
    monkeypatch.setattr(area, "node_setup_check", lambda request, node, ex: calls.append("setup"))
    monkeypatch.setattr(area.node_setup, "setup_executor", lambda config, cmake_executor: object())
    if hasattr(area, "require_build_tools"):
        monkeypatch.setattr(area, "require_build_tools", lambda node: calls.append("tools"))
    store = {"_profiler_pre_slot_nodes": {}}

    def getfixturevalue(name):
        if name in store:
            return store[name]
        calls.append(name)
        return lambda sub: calls.append("subarea_build")

    request = types.SimpleNamespace(config=types.SimpleNamespace(getoption=lambda *a, **k: False))
    request.getfixturevalue = getfixturevalue
    fw = types.SimpleNamespace(framework=types.SimpleNamespace(artifact_dir="/tmp/a"))
    fn = area._profiler_pre_slot.__wrapped__
    kw_all = {
        "request": request,
        "profiler_subarea": None,
        "rock_dir": "/r",
        "ld_path": {"LD_LIBRARY_PATH": ""},
        "framework_config": fw,
        "cmake_executor": None,
    }
    with_programs = next(c for c in CASES if c.binaries and not c.risky)
    without = next(c for c in CASES if not c.binaries and not getattr(c, "optional", ()) and not c.risky)
    params = inspect.signature(fn).parameters
    fn(**{k: v for k, v in {**kw_all, "case": with_programs}.items() if k in params})
    assert "_profiler_build_dir" in calls
    calls.clear()
    fn(**{k: v for k, v in {**kw_all, "case": without}.items() if k in params})
    assert calls == ["setup"]
