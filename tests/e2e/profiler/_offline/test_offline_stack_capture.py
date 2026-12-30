# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline tests: gdb provisioning through OS_DEPS (never fails or skips a test), the stack self-test's reasons, and
the area's once-per-session check (tests/common/profiler/stack_capture.py, node_helper/stacks.py, conftest)."""

from __future__ import annotations

import pathlib
import subprocess
import types

import pytest

from framework.common.helpers import ExecutionResult
from tests.common.profiler import stack_capture
from tests.common.profiler.node_helper import stacks
from tests.e2e.profiler import conftest as area

pytestmark = [pytest.mark.hw.cpu_only]


class _Exec:
    """Executor stub: answers `command -v gdb`."""

    def __init__(self, gdb: bool):
        self.gdb, self.commands = gdb, []

    def run(self, command, timeout=None, **_):
        self.commands.append(command)
        out = "/usr/bin/gdb\n" if self.gdb else ""
        return ExecutionResult(exit_code=0 if self.gdb else 1, stdout=out, stderr="")


def _os_deps(result=None, exc=None, calls=None):
    class _Deps:
        def __init__(self, *pkgs, **_kw):
            assert not pkgs, "OS_DEPS(...).install() ignores the constructor's packages"

        def install(self, *pkgs, on_missing="install", executor=None):
            if calls is not None:
                calls.append((pkgs, on_missing))
            if exc is not None:
                raise exc
            return result

    return _Deps


@pytest.mark.parametrize(
    ("env", "policy"),
    [("install", "install"), ("INSTALL", "install"), ("skip", "probe"), ("fail", "probe"), ("probe", "probe")],
)
def test_install_policy_never_skips_or_fails(env, policy):
    assert stack_capture.install_policy(env) == policy


def test_gdb_already_present():
    calls = []
    r = stack_capture.ensure_gdb(_Exec(True), _os_deps(types.SimpleNamespace(installed=[]), calls=calls), "install")
    assert r == {"present": True, "installed": False, "policy": "install", "reason": ""}
    assert calls == [(("gdb",), "install")]


def test_gdb_installed_by_os_deps():
    r = stack_capture.ensure_gdb(_Exec(True), _os_deps(types.SimpleNamespace(installed=["gdb"])), "install")
    assert (r["present"], r["installed"], r["reason"]) == (True, True, "")


def test_failed_apt_is_a_reason_not_a_failure():
    err = RuntimeError("os_deps: failed to install ['gdb'] via 'apt'.\nexit_code: 100\nstdout: E: Unable to locate")
    r = stack_capture.ensure_gdb(_Exec(False), _os_deps(exc=err), "install")
    assert r["present"] is False
    assert r["reason"] == "apt failed: os_deps: failed to install ['gdb'] via 'apt'."


def test_a_skip_or_fail_from_os_deps_is_recorded_not_raised():
    for exc in (pytest.skip.Exception("Required OS packages not installed: [gdb]"), pytest.fail.Exception("x")):
        r = stack_capture.ensure_gdb(_Exec(False), _os_deps(exc=exc), "install")
        assert r["present"] is False
        assert r["reason"].startswith("package install failed: ")


def test_probe_policy_only_probes_and_says_why():
    calls = []
    r = stack_capture.ensure_gdb(_Exec(False), _os_deps(types.SimpleNamespace(installed=[]), calls=calls), "skip")
    assert calls == [(("gdb",), "probe")]
    assert r["reason"] == "not installed (install not allowed: ROCM_TEST_PKG_ON_MISSING)"


def test_package_known_but_not_installed_is_named():
    deps = _os_deps(types.SimpleNamespace(installed=[], already_present=["gdb"]))
    r = stack_capture.ensure_gdb(_Exec(False), deps, "install")
    assert r["reason"] == "OS_DEPS took gdb as already installed, but no gdb is on PATH: nothing was installed"


def test_dry_run_is_named():
    r = stack_capture.ensure_gdb(_Exec(False), _os_deps(types.SimpleNamespace(installed=[], dry_run=True)), "install")
    assert r["reason"] == "dry run: nothing installed"


@pytest.mark.parametrize(
    ("note", "reason"),
    [
        ("", ""),
        ("gdb not installed", "no gdb"),
        ("ptrace refused: ptrace: Operation not permitted.", "ptrace refused (ptrace_scope=1, CAP_SYS_PTRACE missing)"),
        ("gdb: no result within 30 s", "timeout"),
        ("gdb printed no frames", "gdb printed no frames"),
        ("gdb not installed (session self-test: no gdb)", "no gdb"),
    ],
)
def test_selftest_reason_mapping(note, reason):
    assert stacks.selftest_reason(note, "ptrace_scope=1, CAP_SYS_PTRACE missing") == reason


@pytest.mark.parametrize(
    ("prov", "selftest", "want"),
    [
        ({"present": True}, {"available": True, "reason": ""}, ("yes", "")),
        (
            {"present": False, "reason": "apt failed: E: x"},
            {"available": False, "reason": "no gdb"},
            ("no", "no gdb (apt failed: E: x)"),
        ),
        ({"present": False, "reason": ""}, {"available": False, "reason": "no gdb"}, ("no", "no gdb")),
        (
            {"present": True},
            {"available": False, "reason": "ptrace refused (ptrace_scope=1, CAP_SYS_PTRACE missing)"},
            ("no", "ptrace refused (ptrace_scope=1, CAP_SYS_PTRACE missing)"),
        ),
        ({"present": True}, {"available": False, "reason": "timeout"}, ("no", "timeout")),
        ({"present": True}, None, ("no", "self-test did not run")),
    ],
)
def test_stacks_status(prov, selftest, want):
    assert stack_capture.stacks_status(prov, selftest) == want


def test_capture_note_carries_the_session_reason(monkeypatch):
    monkeypatch.setattr(stacks.shutil, "which", lambda _x: None)
    monkeypatch.delenv(stacks.STACKS_REASON_ENV, raising=False)
    assert stacks.capture(1)[1] == "gdb not installed"
    monkeypatch.setenv(stacks.STACKS_REASON_ENV, "no gdb (apt failed: E: Unable to locate package gdb)")
    assert (
        stacks.capture(1)[1]
        == "gdb not installed (session self-test: no gdb (apt failed: E: Unable to locate package gdb))"
    )


def test_selftest_attaches_to_its_own_child_and_kills_it(monkeypatch):
    seen = {}

    def fake_capture(pid, timeout=60.0):
        seen["pid"] = pid
        with open(f"/proc/{pid}/comm") as f:
            seen["comm"] = f.read().strip()
        return "==== pid ====\n#0  0x1 in clock_nanosleep ()\n", ""

    monkeypatch.setattr(stacks, "capture", fake_capture)
    r = stacks.selftest()
    assert (r["available"], r["reason"], r["frames"], seen["comm"]) == (True, "", 1, "sleep")
    assert subprocess.run(["kill", "-0", str(seen["pid"])], capture_output=True).returncode != 0


@pytest.mark.parametrize(
    ("text", "note", "reason"),
    [
        ("gdb: no result within 30 s\n", "gdb printed no frames", "timeout"),
        ("", "ptrace refused: ptrace: Operation not permitted.", "ptrace refused ("),
        ("", "gdb not installed", "no gdb"),
    ],
)
def test_selftest_reasons_from_capture(monkeypatch, text, note, reason):
    monkeypatch.setattr(stacks, "capture", lambda pid, timeout=60.0: (text, note))
    r = stacks.selftest()
    assert r["available"] is False
    assert r["reason"].startswith(reason)
    assert r["context"].startswith("ptrace_scope=")


class _Request:
    def __init__(self, store):
        self.store, self.props = store, []
        self.config = types.SimpleNamespace(stash=pytest.Stash())

    def getfixturevalue(self, name):
        if name == "_profiler_stacks":
            return self.store
        if name == "record_testsuite_property":
            return lambda k, v: self.props.append((k, v))
        raise KeyError(name)


class _Node:
    def __init__(self, selftest=None, exc=None):
        self.base_env, self._s, self._e, self.calls = {}, selftest, exc, 0

    def stacks_selftest(self):
        self.calls += 1
        if self._e:
            raise self._e
        return self._s


def test_area_check_runs_once_and_records_the_property(monkeypatch):
    monkeypatch.setenv(stack_capture.STACKS_REASON_ENV, "")  # the check sets it: undone after the test
    monkeypatch.delenv(stack_capture.STACKS_REASON_ENV)
    monkeypatch.setattr(
        stack_capture, "ensure_gdb", lambda ex: {"present": True, "installed": True, "policy": "install", "reason": ""}
    )
    store = {}
    req = _Request(store)
    node = _Node({"available": False, "reason": "ptrace refused (ptrace_scope=1, CAP_SYS_PTRACE missing)"})
    area.stack_capture_check(req, node, object())
    area.stack_capture_check(req, _Node(), object())
    assert node.calls == 1
    assert req.props == [("profiler_stacks_available", "no: ptrace refused (ptrace_scope=1, CAP_SYS_PTRACE missing)")]
    assert node.base_env[stack_capture.STACKS_REASON_ENV] == "ptrace refused (ptrace_scope=1, CAP_SYS_PTRACE missing)"
    assert req.config.stash[area.STACKS_KEY]["available"] == "no"


def test_area_check_never_fails_the_case(monkeypatch):
    monkeypatch.setenv(stack_capture.STACKS_REASON_ENV, "")  # the check sets it: undone after the test
    monkeypatch.delenv(stack_capture.STACKS_REASON_ENV)
    monkeypatch.setattr(
        stack_capture,
        "ensure_gdb",
        lambda ex: {"present": False, "installed": False, "policy": "install", "reason": "apt failed: E: x"},
    )
    req = _Request({})
    area.stack_capture_check(req, _Node(exc=pytest.fail.Exception("helper gave no result")), object())
    assert req.props == [("profiler_stacks_available", "no: no gdb (apt failed: E: x)")]
    ok = _Request({})
    monkeypatch.setattr(stack_capture, "ensure_gdb", lambda ex: {"present": True, "reason": ""})
    area.stack_capture_check(ok, _Node({"available": True, "reason": ""}), object())
    assert ok.props == [("profiler_stacks_available", "yes")]


def test_reason_is_forwarded_to_case_nodes():
    src = pathlib.Path(area.__file__).read_text()
    line = next(x for x in src.splitlines() if x.strip().startswith("forwarded = (*FORWARDED_ENV"))
    assert "stack_capture.STACKS_REASON_ENV" in line
