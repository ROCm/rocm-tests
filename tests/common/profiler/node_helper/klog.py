# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Kernel log on the GPU node: read it, mark a point, take the lines after the mark, keep the test's own lines.

The log is read with dmesg through root access when there is any (privileged.py), else directly (allowed when
kernel.dmesg_restrict is 0). A mark is the time stamp (seconds since boot) of the last line: line counts do not work
once the ring buffer is full. The kernel log is node-wide, so a test judges only lines that name its GPUs' PCI
addresses or its processes (own_lines).

Standard library only (staged to the GPU node, Python 3.10 or newer).
"""

from __future__ import annotations

from collections.abc import Iterable
import re
import subprocess

try:
    from . import privileged
except ImportError:  # node side
    import privileged  # type: ignore[no-redef]

TS = re.compile(r"^\[ *(\d+\.\d+)\]")
PID = re.compile(r"\bpid[:= ]\s*(\d+)", re.I)


def lines(timeout: float = 120.0) -> tuple[list[str], bool]:
    """(kernel-log lines, readable)."""
    tries = []
    if privileged.root_access():
        tries.append(lambda: privileged.run_as_root(["dmesg"], timeout=timeout))
    tries.append(lambda: subprocess.run(["dmesg"], capture_output=True, text=True, errors="replace", timeout=timeout))
    for t in tries:
        try:
            r = t()
        except (OSError, subprocess.SubprocessError):
            continue
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.splitlines(), True
    return [], False


def stamp(line: str) -> float | None:
    m = TS.match(line)
    return float(m.group(1)) if m else None


def mark() -> float | None:
    """Time stamp of the last kernel-log line; None when the log cannot be read."""
    ls, ok = lines()
    if not ok:
        return None
    stamps = [s for s in (stamp(x) for x in ls) if s is not None]
    return stamps[-1] if stamps else 0.0


def since(t: float | None, limit: int = 5000) -> list[str] | None:
    """Lines logged after mark t (the last *limit*); None without a mark or when the log cannot be read."""
    if t is None:
        return None
    ls, ok = lines()
    if not ok:
        return None
    return [x for x in ls if (s := stamp(x)) is not None and s > t][-limit:]


def own_lines(ls: Iterable[str], bdfs: Iterable[str], pids: Iterable[int] = ()) -> list[str]:
    """Lines that name one of bdfs (PCI addresses of the test's GPUs) or one of pids (the run's processes)."""
    b, own = [x for x in bdfs if x], {int(p) for p in pids}
    return [ln for ln in ls if any(x in ln for x in b) or own & {int(x) for x in PID.findall(ln)}]
