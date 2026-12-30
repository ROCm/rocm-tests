# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Generic run steps shared by the KFD / MES tests: privilege, log directory, artifacts."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import shlex

import pytest

from framework.reporting.allure_reporter import attach_text
from tests.common.kfd_mes.constants import EXIT_SKIP


@dataclass(frozen=True)
class KfdMesSpec:
    """What differs between KFD / MES tests: binary name, partition, source tree and expected rows."""

    name: str
    partition_mode: str
    src_dir: str
    required_checks: tuple[str, ...] = ()
    cmake_args: tuple[str, ...] = ()


@dataclass
class LoggedRun:
    """Outcome of one binary run: the command result and the artifacts read from its log directory."""

    result: object
    artifacts: dict[str, str] = field(default_factory=dict)


def privilege_prefix(target_executor) -> str:
    """Return ``""`` for root, ``"sudo -n "`` when passwordless sudo works; skip otherwise."""
    uid = target_executor.run("id -u", timeout=30.0)
    if uid.ok and uid.stdout.strip() == "0":
        return ""
    if target_executor.run("sudo -n true", timeout=30.0).ok:
        return "sudo -n "
    pytest.skip("root or passwordless sudo is required to read dmesg and the KFD debugfs")


def read_artifact(target_executor, sudo: str, log_dir: str, name: str) -> str:
    """Return one artifact from the run's log directory ('' when missing)."""
    result = target_executor.run(f"{sudo}cat {shlex.quote(log_dir)}/{shlex.quote(name)}", timeout=60.0)
    return result.stdout if result.ok else ""


def run_logged_binary(
    target_executor,
    ld_path: dict,
    binary: str,
    args: str,
    *,
    sudo: str,
    artifacts: Sequence[str],
    timeout: float,
    label: str,
    env_prefix: str = "",
    allow_skip: bool = False,
) -> LoggedRun:
    """Run ``binary`` with ``--log-dir`` on a fresh directory; attach and return its artifacts.

    Skips when ``allow_skip`` is set and the binary exits with the skip code. Fails on any other
    non-zero exit. The log directory is removed before returning.
    """
    mk = target_executor.run("mktemp -d", timeout=30.0)
    assert mk.ok, f"could not create log dir (exit={mk.exit_code}): {mk.stderr[:500]}"
    log_dir = mk.stdout.strip()
    assert log_dir, "mktemp -d returned no directory"

    ld = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    command = (
        f"{sudo}env {env_prefix}LD_LIBRARY_PATH={ld} {shlex.quote(binary)} {args} " f"--log-dir {shlex.quote(log_dir)}"
    )
    result = target_executor.run(command, timeout=timeout)
    contents: dict[str, str] = {}
    for name in artifacts:
        contents[name] = read_artifact(target_executor, sudo, log_dir, name)
        attach_text(contents[name], name)
    target_executor.run(f"{sudo}rm -rf {shlex.quote(log_dir)}", timeout=60.0)

    if allow_skip and result.exit_code == EXIT_SKIP:
        pytest.skip(f"unsupported topology reported by the binary:\n{result.stdout[-1500:]}")
    assert result.ok, (
        f"{label} run failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[-3000:]}\nstderr: {result.stderr[:500]}"
    )
    return LoggedRun(result=result, artifacts=contents)
