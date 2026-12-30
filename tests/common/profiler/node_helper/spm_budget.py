# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The per-boot SPM session budget, shared by every profiler test that starts an SPM session.

  spm_budget.py take [--note TEXT] | exhaust [--note TEXT] | count

Repeated SPM sessions can leave a process stuck in the driver until a reboot, so the profiler tests count every SPM
session per boot in ROCM_TEST_PROFILER_SPM_BUDGET_FILE (default /tmp/rocm-test-profiler-spm-<boot id>.count; the file
holds "<count> <boot id> [note]"; a bare count is taken as is) under an exclusive lock on
ROCM_TEST_PROFILER_SPM_BUDGET_LOCK (default <file>.lock), up to ROCM_TEST_PROFILER_SPM_MAX sessions (default 12; 0
allows none). ``take`` counts one session when the budget allows it; ``exhaust`` uses the budget up (a stuck SPM session
was seen); ``count`` only reads. Each prints one line: "ok <count>/<max>", "exhausted <count>/<max>" or
"count <count>/<max>" (with " error=<why>" when the budget file cannot be written: the session is then not counted
and not allowed). Importable (node-side drivers) and a script; standard library only.

Scope: the count is per node only when the file is on a host path (bare metal, or ROCM_TEST_PROFILER_SPM_BUDGET_FILE
on a host directory mounted into the container). With the default /tmp path inside a container the count is per
container: a fresh CI container starts at 0 on a node that was not rebooted, so earlier jobs' sessions are not
counted. ``container_local()`` says which case applies; the node helper's ``spm-budget`` result carries it.
"""

from __future__ import annotations

import fcntl
import os
from pathlib import Path
import sys

DEFAULT_MAX = 12
EXHAUSTED = 1000000


def boot_id() -> str:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return "unknown"


def paths() -> tuple[Path, Path]:
    f = (
        os.environ.get("ROCM_TEST_PROFILER_SPM_BUDGET_FILE") or f"/tmp/rocm-test-profiler-spm-{boot_id()}.count"
    )  # nosec B108 - one per boot
    lock = os.environ.get("ROCM_TEST_PROFILER_SPM_BUDGET_LOCK") or f + ".lock"
    return Path(os.path.expanduser(f)), Path(os.path.expanduser(lock))


INIT_PIDNS_INO = 0xEFFFFFFC  # the host's pid namespace inode (same constant as procs.py)


def container_local() -> bool:
    """True when the count covers only this container: a child pid namespace and no explicit budget file."""
    if os.environ.get("ROCM_TEST_PROFILER_SPM_BUDGET_FILE"):
        return False
    try:
        return os.stat("/proc/self/ns/pid").st_ino != INIT_PIDNS_INO
    except OSError:
        return False


def limit() -> int:
    v = os.environ.get("ROCM_TEST_PROFILER_SPM_MAX", "")
    return int(v) if v.strip().isdigit() else DEFAULT_MAX


def read_count(f: Path) -> int:
    """Sessions counted on this boot (a count written on another boot is 0; a bare count is taken as is)."""
    try:
        words = f.read_text().split()
    except OSError:
        return 0
    if not words or not words[0].isdigit():
        return 0
    if len(words) > 1 and words[1] != boot_id():
        return 0
    return int(words[0])


def _open_lock(lock: Path):
    try:
        return open(lock, "a")
    except PermissionError:  # created by another user (a root guard or a root CI session): flock works read-only too
        return open(lock)


def _locked(update):
    f, lock = paths()
    lock.parent.mkdir(parents=True, exist_ok=True)
    with _open_lock(lock) as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        return update(f, read_count(f))


def _write(f: Path, text: str) -> str:
    """Write the budget file; '' or why it could not be written (created by another user: a root guard or a root CI
    session; sticky /tmp with fs.protected_regular refuses even a mode-666 file of another user)."""
    try:
        f.write_text(text)
    except OSError as e:
        return f"budget file not writable: {f}: {e.strerror or e}"
    return ""


def take(note: str = "profiler tests") -> tuple[bool, int, int, str]:
    """Count one SPM session: (counted, count after, max, error); not counted when the budget is used up or the file
    cannot be written (error says why)."""
    cap = limit()

    def upd(f: Path, n: int) -> tuple[bool, int, int, str]:
        if n >= cap:
            return False, n, cap, ""
        err = _write(f, f"{n + 1} {boot_id()} ({note})\n")
        return (False, n, cap, err) if err else (True, n + 1, cap, "")

    try:
        return _locked(upd)
    except OSError as e:  # the lock file cannot be created or opened
        return False, read_count(paths()[0]), cap, f"budget lock not usable: {e}"


def exhaust(note: str = "a stuck SPM session was seen") -> str:
    """Use the budget up for the rest of this boot; '' or why the file could not be written."""

    def upd(f: Path, _n: int) -> str:
        return _write(f, f"{EXHAUSTED} {boot_id()} ({note})\n")

    try:
        return _locked(upd)
    except OSError as e:
        return f"budget lock not usable: {e}"


def count() -> tuple[int, int]:
    return read_count(paths()[0]), limit()


def main(argv: list[str]) -> int:
    args = list(argv)
    note = ""
    if "--note" in args:
        i = args.index("--note")
        note = " ".join(args[i + 1 : i + 2])
        del args[i : i + 2]
    if args == ["take"]:
        ok, n, cap, err = take(note or "profiler tests")
        print(f"{'ok' if ok else 'exhausted'} {n}/{cap}" + (f" error={err}" if err else ""))
    elif args == ["exhaust"]:
        err = exhaust(note or "a stuck SPM session was seen")
        print(f"exhausted {EXHAUSTED}/{limit()}" + (f" error={err}" if err else ""))
    elif args == ["count"]:
        n, cap = count()
        print(f"count {n}/{cap}")
    else:
        print(__doc__, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
