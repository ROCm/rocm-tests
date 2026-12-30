# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Process groups and process trees on the GPU node: start, watch, kill, and the GPU (KFD) holders among them.

- ``ProcessTree(root)``: the processes of one run (the root's session, its descendants and descendants of members),
  each remembered with its start time (field 22 of /proc/<pid>/stat). A pid whose start time changed belongs to another
  process (the pid was reused) and is dropped, so kills never reach an unrelated process.
- ``set_child_subreaper()``: orphans of the run reparent to this process (prctl PR_SET_CHILD_SUBREAPER) instead of to
  init, so a daemon that double-forks between two polls stays in the tree (``ProcessTree(..., adopt=True)``);
  ``reap_orphans()`` collects their exit status (a container's PID 1 often does not).
- ``spawn_group(argv, ...)`` / ``kill_group(pgid)``: a command in its own session, and a group kill that goes through
  root access for a group of another user.
- ``run_bounded(argv, ...)``: a command with its output in a log file, a wall limit, an optional stall limit (no new
  output for N s) and optional thread stacks of the live processes before the kill.
- ``wait_gpu_released(pids, limit)``: wait until none of a run's processes holds the GPU: the KFD process list in the
  initial pid namespace, the run's own processes with /dev/kfd open in a child pid namespace (where KFD's sysfs names
  host pids).

Standard library only (staged to the GPU node, Python 3.10 or newer).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import contextlib
from dataclasses import dataclass
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time

try:
    from . import privileged, stacks
except ImportError:  # node side: this directory is the script's directory or on sys.path
    import privileged  # type: ignore[no-redef]
    import stacks  # type: ignore[no-redef]

INIT_PIDNS_INO = 0xEFFFFFFC
KFD_PROC = Path("/sys/class/kfd/kfd/proc")
PR_SET_CHILD_SUBREAPER = 36


@dataclass(frozen=True)
class Stat:
    state: str
    ppid: int
    pgrp: int
    session: int
    start: int


def stat(pid: int) -> Stat | None:
    """State, parent, process group, session and start time (clock ticks after boot) of pid, or None."""
    try:
        f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return Stat(f[0], int(f[1]), int(f[2]), int(f[3]), int(f[19]))
    except (OSError, IndexError, ValueError):
        return None


def start_time(pid: int) -> int | None:
    st = stat(pid)
    return st.start if st else None


def zombie(pid: int) -> bool:
    st = stat(pid)
    return bool(st) and st.state == "Z"


def alive(pid: int) -> bool:
    """pid exists and is not a zombie."""
    st = stat(pid)
    return bool(st) and st.state != "Z"


def in_child_pidns() -> bool:
    """True in a container's pid namespace: KFD sysfs names processes by host pid, which are not in /proc here."""
    try:
        return os.stat("/proc/self/ns/pid").st_ino != INIT_PIDNS_INO
    except OSError:
        return False


def set_child_subreaper() -> bool:
    """Make orphaned descendants reparent to this process; False where prctl is not available."""
    try:
        import ctypes
        import ctypes.util

        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
        return libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) == 0
    except (OSError, AttributeError):
        return False


def reap_orphans(keep: Iterable[int] = ()) -> list[int]:
    """Collect the exit status of this process's exited children except *keep* (a leader another thread waits for);
    returns the pids reaped."""
    me, skip, done = os.getpid(), set(keep), []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) in skip:
            continue
        st = stat(int(d.name))
        if st and st.ppid == me and st.state == "Z":
            with contextlib.suppress(ChildProcessError, OSError):
                if os.waitpid(int(d.name), os.WNOHANG)[0]:
                    done.append(int(d.name))
    return done


def _table() -> dict[int, Stat]:
    out = {}
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            st = stat(int(d.name))
            if st:
                out[int(d.name)] = st
    return out


class ProcessTree:
    """The processes of one run rooted at *root* (the leader of its own session), with their start times. adopt: this
    process is a child subreaper, so its other children (orphans of the run reparented here) are members too."""

    def __init__(self, root: int, *, adopt: bool = False) -> None:
        self.root = root
        self.adopt = adopt
        self.known: dict[int, int] = {}
        self.ever: set[int] = set()
        st = stat(root)
        if st:
            self.known[root] = st.start
            self.ever.add(root)

    def refresh(self) -> set[int]:
        """Add new members (in the root's session, children of a member, adopted orphans) and drop members whose pid
        now names another process; returns the members that still exist (zombies included)."""
        table = _table()
        me = os.getpid()
        self.known = {p: s for p, s in self.known.items() if p in table and table[p].start == s}
        found = set(self.known)
        changed = True
        while changed:
            changed = False
            for pid, st in table.items():
                if pid in found or pid == me:
                    continue
                if st.ppid in found or st.session == self.root or (self.adopt and st.ppid == me):
                    found.add(pid)
                    self.known[pid] = st.start
                    changed = True
        self.ever |= found
        return found

    def same(self, pid: int) -> bool:
        """pid still names the process this tree recorded."""
        return pid in self.known and start_time(pid) == self.known[pid]

    def live(self) -> set[int]:
        """Members that are still running (not zombies, same process as recorded)."""
        return {p for p in list(self.known) if self.same(p) and alive(p)}

    def _group_in_use(self) -> bool:
        for p in list(self.known):
            st = stat(p)
            if st is not None and st.start == self.known.get(p) and st.pgrp == self.root:
                return True
        return False

    def kill(self, sig: int = signal.SIGKILL, pids: Iterable[int] | None = None) -> list[int]:
        """Signal the root's process group (while a recorded member still belongs to it) and every listed member
        (default: all live ones) whose start time is unchanged; members of another user are signalled through root
        access. Returns the pids that could not be signalled."""
        targets = sorted(self.live() if pids is None else {p for p in pids if self.same(p)})
        if self._group_in_use():
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(self.root, sig)
        denied = []
        for pid in targets:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
            except PermissionError:
                denied.append(pid)
        denied = [p for p in denied if self.same(p)]
        if denied and privileged.root_access() and privileged.signal_as_root(denied, sig) == 0:
            return []
        return denied


def kfd_sysfs_pids() -> set[int]:
    return {int(p.name) for p in KFD_PROC.glob("*") if p.name.isdigit()} if KFD_PROC.exists() else set()


def holds_kfd(pid: int) -> bool | None:
    """pid has /dev/kfd open; None when its file descriptors cannot be read."""
    try:
        return any(os.readlink(f"/proc/{pid}/fd/{fd}") == "/dev/kfd" for fd in os.listdir(f"/proc/{pid}/fd"))
    except PermissionError:
        return None
    except OSError:
        return False


def kfd_holders(pids: Iterable[int]) -> tuple[list[int], list[int]]:
    """(live pids that have /dev/kfd open, live pids whose file descriptors could not be read)."""
    held, unread = [], []
    for p in sorted(set(pids)):
        if not alive(p):
            continue
        h = holds_kfd(p)
        if h is None:
            unread.append(p)
        elif h:
            held.append(p)
    return held, unread


def wait_gpu_released(pids: Iterable[int], limit: float, tree: ProcessTree | None = None) -> tuple[list[int], str]:
    """Wait up to limit s until none of a run's processes holds the GPU; returns (pids still holding it, how the check
    was made). Initial pid namespace: the KFD process list ('kfd_sysfs'). Child pid namespace, where KFD lists host
    pids: the run's own processes alive here with /dev/kfd open ('own_pids_with_dev_kfd(child_pid_namespace)'; with
    'fd_tables_unreadable' when some could not be read)."""
    ids = set(pids)
    end = time.monotonic() + max(0.0, limit)
    child = in_child_pidns()
    while True:
        how = "kfd_sysfs"
        if child:
            mine = {p for p in ids if tree is None or tree.same(p)}
            left, unread = kfd_holders(mine)
            how = "own_pids_with_dev_kfd(child_pid_namespace" + (
                f",fd_tables_unreadable:{len(unread)})" if unread else ")"
            )
        else:
            left = sorted(kfd_sysfs_pids() & ids)
        if not left or time.monotonic() >= end:
            return left, how
        time.sleep(0.5)


def spawn_group(
    argv: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    cwd: str | os.PathLike | None = None,
    stdout=None,
    stderr=None,
    stdin=subprocess.DEVNULL,
    preexec_fn=None,
    text: bool = False,
    errors: str | None = None,
) -> subprocess.Popen:
    """argv in its own session (its pid is the process group to kill); *errors* is the text decoding's error handler
    (``"replace"`` for tool output that may hold bytes that are not UTF-8)."""
    return subprocess.Popen(  # nosec B603 - argv lists built by the tests, no shell
        [str(a) for a in argv],
        env=dict(env) if env is not None else None,
        cwd=cwd,
        stdout=stdout,
        stderr=stderr,
        stdin=stdin,
        start_new_session=True,
        preexec_fn=preexec_fn,
        text=text,
        errors=errors,
    )


def kill_group(pgid: int, sig: int = signal.SIGKILL) -> None:
    """Signal a process group; a group of another user (started through sudo) is signalled through root access."""
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass
    except PermissionError:
        if privileged.root_access():
            privileged.signal_as_root([pgid], sig, group=True)


def no_core() -> None:
    """preexec_fn: no core files (a GPU fault core is several GB)."""
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def thread_stacks(leader: int, tree: ProcessTree, prefix: str, limit: int = 3) -> list[dict]:
    """Thread stacks of the run's live processes (fork children first: a child named like its parent inside the run),
    at most *limit*, written to <prefix>.<child|pid><pid>.stack.txt (stacks.record)."""
    seen = set(tree.known)
    pids = sorted(p for p in seen if tree.same(p) and stacks.live(p))

    def is_child(x: int) -> bool:
        parent = stacks.ppid(x)
        return x != leader and parent in seen and stacks.comm(x) == stacks.comm(parent)

    order = sorted(pids, key=lambda x: (not is_child(x), x))[:limit]
    return [stacks.record(x, prefix, child=is_child(x)) for x in order]


def shell_rc(rc: int) -> int:
    """Exit status as a shell reports it (a process killed by signal N is 128 + N)."""
    return 128 - rc if rc < 0 else rc


def run_bounded(  # noqa: C901 - start, watch, stop, reap, report
    argv: Sequence[str],
    *,
    env: Mapping[str, str] | None,
    log_path: str | os.PathLike,
    timeout: float,
    stall: float | None = None,
    cwd: str | os.PathLike | None = None,
    stacks_on_timeout: bool = False,
    header: bool = True,
    poll: float = 1.0,
    reap_limit: float | None = None,
) -> dict:
    """Run argv in its own session with stdout and stderr in log_path; stop it after *timeout* s, or after *stall* s
    without new output, as a time-out: thread stacks of the live processes first (stacks_on_timeout), then the whole
    tree is killed. Processes the command leaves behind are killed when it exits. Returns rc (shell form; 124 after a
    time-out or stall, 127 when it could not start), wall_s, cpu_s (user_s + sys_s) and maxrss_mb / maxrss_kb (the
    leader and the children it waited for), hung (1 after a stall), timed_out, stalled (why, '' otherwise), stacks
    (records), pids and unreaped. After the kill the leader is waited for without limit, or with *reap_limit* for that
    many seconds only: a process stuck in the driver (state D) does not die from SIGKILL until the driver lets it go,
    and the caller should not hang with it; unreaped is then its pid (cpu_s and maxrss_mb 0), else 0."""
    t0 = time.monotonic()
    log_path = Path(log_path)
    with open(log_path, "w") as lf:
        if header:
            lf.write("+ " + " ".join(shlex.quote(str(c)) for c in argv) + "\n")
            lf.flush()
        try:
            p = spawn_group(argv, env=env, cwd=cwd, stdout=lf, stderr=subprocess.STDOUT)
        except OSError as e:
            lf.write(f"cannot start {argv[0]}: {e}\n")
            return dict(
                rc=127,
                wall_s=0.0,
                cpu_s=0.0,
                user_s=0.0,
                sys_s=0.0,
                maxrss_mb=0,
                maxrss_kb=0,
                hung=0,
                timed_out=False,
                stalled="",
                stacks=[],
                pids=[],
                unreaped=0,
            )
    tree = ProcessTree(p.pid)
    last_size, last_change, stalled, timed_out, recs, tick, unreaped = -1, t0, "", False, [], 0.0, 0
    while True:
        pid, status, ru = os.wait4(p.pid, os.WNOHANG)
        if pid:
            rc = shell_rc(os.waitstatus_to_exitcode(status))
            break
        time.sleep(0.05)  # the exit is seen within 50 ms (wall_s is a cost baseline); the rest runs every poll s
        now = time.monotonic()
        if now - tick < poll:
            continue
        tick = now
        tree.refresh()
        with contextlib.suppress(OSError):
            size = log_path.stat().st_size
            if size != last_size:
                last_size, last_change = size, now
        if stall and now - last_change > stall:
            stalled = f"no output for {stall:.0f} s"
        elif now - t0 > timeout:
            timed_out = True
        if stalled or timed_out:
            if stacks_on_timeout:
                prefix = str(log_path)[:-4] if str(log_path).endswith(".log") else str(log_path)
                recs = thread_stacks(p.pid, tree, prefix)
            tree.refresh()
            tree.kill()
            ru = _reap(p.pid, reap_limit)
            if ru is None:
                unreaped, ru = p.pid, _NO_USAGE
            rc = 124
            break
    if not unreaped:
        p.returncode = rc  # reaped here; keeps Popen from waiting again
    tree.refresh()
    tree.kill()  # processes the command left behind (mpirun ranks, profiler helpers)
    return dict(
        rc=rc,
        wall_s=round(time.monotonic() - t0, 2),
        cpu_s=round(ru.ru_utime + ru.ru_stime, 2),
        user_s=round(ru.ru_utime, 3),
        sys_s=round(ru.ru_stime, 3),
        maxrss_mb=ru.ru_maxrss >> 10,
        maxrss_kb=ru.ru_maxrss,
        hung=int(bool(stalled)),
        timed_out=bool(stalled or timed_out),
        stalled=stalled,
        stacks=recs,
        pids=sorted(tree.ever),
        unreaped=unreaped,
    )


class _Usage:
    ru_utime = ru_stime = 0.0
    ru_maxrss = 0


_NO_USAGE = _Usage()


def _reap(pid: int, limit: float | None):
    """Resource usage of the exited leader; None when *limit* s passed and it has not exited."""
    if limit is None:
        return os.wait4(pid, 0)[2]
    end = time.monotonic() + limit
    while True:
        done, _status, ru = os.wait4(pid, os.WNOHANG)
        if done:
            return ru
        if time.monotonic() >= end:
            return None
        time.sleep(0.2)
