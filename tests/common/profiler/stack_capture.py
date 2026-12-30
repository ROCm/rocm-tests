# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gdb for the profiler tests' stack capture, and the session's answer to "can stacks be taken on this node?".

ensure_gdb(executor): makes gdb present on the execution node through the framework's OS_DEPS (its package manager
and sudo handling, on the test's executor, so remote and container nodes work too). Never fails or skips a test: with
ROCM_TEST_PKG_ON_MISSING other than "install" it only probes, and a failed install is recorded as the reason.
stacks_status(provision, selftest): ("yes", "") or ("no", reason): no gdb (and why the install did not give it), ptrace
refused (ptrace_scope, CAP_SYS_PTRACE), timeout, gdb printed no frames. The area runs both once per session, records
``profiler_stacks_available`` and passes the reason to the node (node_helper stacks.STACKS_REASON_ENV), where every
"stack not captured" note carries it.
"""

from __future__ import annotations

import os
import shlex

import pytest

from tests.common.profiler.node_helper.stacks import STACKS_REASON_ENV

__all__ = ["STACKS_REASON_ENV", "ensure_gdb", "install_policy", "stacks_status"]


def install_policy(env_policy: str | None = None) -> str:
    """OS_DEPS on_missing for gdb: "install" when the framework's policy is install, else "probe" (skip or fail would
    stop a test that only might need a stack)."""
    pol = (env_policy if env_policy is not None else os.environ.get("ROCM_TEST_PKG_ON_MISSING", "install")).lower()
    return "install" if pol == "install" else "probe"


def _first_line(e: BaseException) -> str:
    text = str(e).strip()
    return (text.splitlines()[0] if text else type(e).__name__)[:200]


def ensure_gdb(executor, os_deps=None, env_policy: str | None = None) -> dict:
    """{present, installed, policy, reason}: gdb on the node after OS_DEPS (reason says why it is not, else '')."""
    if os_deps is None:
        from framework.plugins.os_deps_plugin import OS_DEPS as os_deps  # noqa: N811 - the framework's class name
    policy = install_policy(env_policy)
    res = {"present": False, "installed": False, "policy": policy, "reason": ""}
    try:
        # install() takes its own package list (the constructor's is for the decorator forms)
        r = os_deps().install("gdb", on_missing=policy, executor=executor)
    except (Exception, pytest.skip.Exception, pytest.fail.Exception) as e:  # never stop the test
        res["reason"] = f"{'apt' if 'apt' in str(e) else 'package install'} failed: {_first_line(e)}"
        r = None
    if r is not None:
        res["installed"] = "gdb" in getattr(r, "installed", [])
        if getattr(r, "dry_run", False):
            res["reason"] = "dry run: nothing installed"
    probe = executor.run("sh -c " + shlex.quote("command -v gdb"), timeout=60)
    res["present"] = bool(probe.ok and probe.stdout.strip())
    if not res["present"] and not res["reason"]:
        if policy != "install":
            res["reason"] = "not installed (install not allowed: ROCM_TEST_PKG_ON_MISSING)"
        elif "gdb" in getattr(r, "already_present", []):
            # OS_DEPS's apt probe (dpkg-query -W) also succeeds for a package dpkg knows but has not installed
            res["reason"] = "OS_DEPS took gdb as already installed, but no gdb is on PATH: nothing was installed"
        else:
            res["reason"] = "not on PATH after the install"
    return res


def stacks_status(provision: dict, selftest: dict | None) -> tuple[str, str]:
    """("yes", "") when the self-test took a backtrace, else ("no", reason)."""
    st = selftest or {}
    if st.get("available"):
        return "yes", ""
    why = str(st.get("reason") or "")
    if not provision.get("present") or why == "no gdb":
        extra = provision.get("reason") or ""
        return "no", f"no gdb ({extra})" if extra else "no gdb"
    if not st:
        return "no", "self-test did not run"
    return "no", why or "self-test gave no reason"
