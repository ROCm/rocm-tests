# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A bounded wait on a run the driver started in the background, node side (standard library only).

A profiled run that does not end within its limit is a hang, a product result: the driver kills the run's whole process
tree and prints ``hung=1`` so the oracle reports it, instead of waiting until the case's time limit (which the
controller would report as a broken test run).
"""

from __future__ import annotations

from collections.abc import Iterable
import contextlib
import os
from pathlib import Path
import signal
import subprocess

import labcommon as lc

HUNG_RC = 137  # what `timeout -s KILL` reports for a run it killed


def descendants(pid: int) -> list[int]:
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        try:
            kids = [int(x) for x in Path(f"/proc/{p}/task/{p}/children").read_text().split()]
        except OSError:
            kids = []
        out += kids
        todo += kids
    return out


def kill_tree(p: subprocess.Popen, extra: Iterable[int] = ()) -> None:
    """SIGKILL the run's process group (when it leads one), every descendant and *extra* pids (through root access for
    processes of another user, such as targets started through sudo)."""
    pids = [x for x in dict.fromkeys([*extra, *descendants(p.pid), p.pid]) if x > 1]
    try:
        if os.getpgid(p.pid) == p.pid:
            lc.kill_group(p.pid)
    except OSError:
        pass
    denied = []
    for x in pids:
        try:
            os.kill(x, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            denied.append(x)
    if denied and lc.privileged.root_access():
        lc.privileged.signal_as_root(denied, signal.SIGKILL)


def wait_or_kill(p: subprocess.Popen, limit: float, extra: Iterable[int] = ()) -> tuple[int, int]:
    """(exit status in shell form, hung): the run's status when it ends within *limit* s, else (HUNG_RC, 1) after
    killing its tree (``kill_tree``)."""
    try:
        return lc.shell_rc(p.wait(timeout=limit)), 0
    except subprocess.TimeoutExpired:
        kill_tree(p, extra)
        with contextlib.suppress(subprocess.TimeoutExpired):
            p.wait(timeout=60)
        return HUNG_RC, 1
