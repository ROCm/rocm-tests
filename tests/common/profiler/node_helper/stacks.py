# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Thread stacks of running processes (gdb) and the stack signature fork-child hangs are classified by.

capture(pid) -> (text, note): /proc state and gdb's "thread apply all bt" of pid; note says why there are no frames
(gdb not installed, ptrace refused, gdb printed none) and is "" when frames were captured.
in_fork_handler(text): one thread of the process is inside rocprofiler-sdk's fork child handler
(create_forked_callback_threads, or a PTL::ThreadPool lock under fork()): the known deadlock where a child never returns
from fork() because the handler waits for a lock a parent thread held at the moment of the fork.
record(pid, prefix): capture, write <prefix>.child<pid>.stack.txt, classify; its frames list starts with the main thread
(gdb prints that thread last, so a plain first-N cut of a process with many threads misses it). ForkChildWatcher: a
background thread that records the stacks of fork children (processes named like their parent) still alive some seconds
after they appeared, for programs that end a stuck child themselves. summary(records): the text a finding carries.
selftest(): the session's check that stacks can be taken here (a sleeping child of this process, one backtrace);
capture() adds the session's reason (STACKS_REASON_ENV, set by the area from that check) to every "no frames" note.
Standard library only (runs on the GPU node, Python 3.10 or newer).
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import threading
import time

FRAME = re.compile(r"^#\d+\s", re.M)
THREAD = re.compile(r"^Thread \d+ ", re.M)
PTRACE_REFUSED = re.compile(r"^(ptrace: Operation not permitted\.?|Could not attach to process.*)$", re.M)
SDK_FORK_HANDLER = re.compile(r"\bcreate_forked_callback_threads\b")
PTL_POOL = re.compile(r"\bPTL::ThreadPool::")
LOCK = re.compile(r"\b(pthread_mutex_lock|__pthread_mutex_lock|__lll_lock_wait)\b")
FORK = re.compile(r" in (fork|__libc_fork|_Fork) \(")
NOT_CAPTURED = "stack not captured"
STACKS_REASON_ENV = "ROCM_TEST_PROFILER_STACKS_REASON"  # the session self-test's reason when stacks are not available
CAP_SYS_PTRACE = 19


def _stat(pid: int) -> list[str] | None:
    """Fields of /proc/<pid>/stat after the command name (state, ppid, ...), or None."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return None


def comm(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/comm").read_text().strip()
    except OSError:
        return ""


def ppid(pid: int) -> int:
    st = _stat(pid)
    return int(st[1]) if st else -1


def live(pid: int) -> bool:
    st = _stat(pid)
    return bool(st) and st[0] != "Z"


def proc_state(pid: int) -> str:
    """State, Threads and PPid lines of /proc/<pid>/status and the kernel wait channel."""
    lines = []
    with contextlib.suppress(OSError):
        status = Path(f"/proc/{pid}/status").read_text()
        lines += [x for x in status.splitlines() if x.startswith(("Name:", "State:", "PPid:", "Threads:"))]
    with contextlib.suppress(OSError):
        lines.append("wchan: " + Path(f"/proc/{pid}/wchan").read_text().strip())
    return "".join(f"{x}\n" for x in lines)


def capture(pid: int, timeout: float = 60.0) -> tuple[str, str]:
    """(text, note) for pid: its /proc state and every thread's backtrace. gdb runs as this user when it is root, else
    through sudo -n first, then as this user."""
    head = f"==== pid {pid} ====\n" + proc_state(pid)
    gdb = shutil.which("gdb")
    if not gdb:
        return head, _with_session("gdb not installed")
    bt = [gdb, "-p", str(pid), "-batch", "-nx", "-ex", "set pagination off", "-ex", "thread apply all bt"]
    tries = [bt] if os.geteuid() == 0 else [["sudo", "-n", *bt], bt]
    text, refused = "", ""
    for cmd in tries:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired:
            text += f"{cmd[0]}: no result within {timeout:.0f} s\n"
            continue
        except OSError as e:
            text += f"{cmd[0]}: {e}\n"
            continue
        out = r.stdout + r.stderr
        if FRAME.search(out):
            return head + out, ""
        m = PTRACE_REFUSED.search(out)
        refused = refused or (m.group(1).strip() if m else "")
        text += out
    return head + text, _with_session(f"ptrace refused: {refused}" if refused else "gdb printed no frames")


def _with_session(note: str) -> str:
    why = os.environ.get(STACKS_REASON_ENV, "").strip()
    return f"{note} (session self-test: {why})" if why and why not in note else note


def ptrace_context() -> str:
    """'ptrace_scope=<n>, CAP_SYS_PTRACE <present|missing>' of this process (what decides whether gdb may attach)."""
    try:
        scope = Path("/proc/sys/kernel/yama/ptrace_scope").read_text().strip()
    except OSError:
        scope = "none"
    cap = "unknown"
    with contextlib.suppress(OSError, ValueError, IndexError):
        eff = next(x for x in Path("/proc/self/status").read_text().splitlines() if x.startswith("CapEff:"))
        cap = "present" if int(eff.split()[1], 16) >> CAP_SYS_PTRACE & 1 else "missing"
    return f"ptrace_scope={scope}, CAP_SYS_PTRACE {cap}"


def selftest_reason(note: str, context: str = "") -> str:
    """The reason stacks are not available, from capture()'s note of the self-test: no gdb, ptrace refused (with the
    ptrace context), timeout, or gdb printed no frames; '' when frames were captured."""
    if not note:
        return ""
    if note.startswith("gdb not installed"):
        return "no gdb"
    if note.startswith("ptrace refused"):
        return f"ptrace refused ({context})" if context else "ptrace refused"
    if "no result within" in note:
        return "timeout"
    return "gdb printed no frames"


def selftest(timeout: float = 30.0) -> dict:
    """Start a sleeping child of this process, take its backtrace as capture() does, kill it. {available, reason,
    context, note, frames}."""
    child = subprocess.Popen(["sleep", "120"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    try:
        time.sleep(0.2)
        text, note = capture(child.pid, timeout=timeout)
        if not note and not FRAME.search(text):
            note = "gdb printed no frames"
        if "no result within" in text and note.startswith("gdb printed no frames"):
            note = f"gdb: no result within {timeout:.0f} s"
    finally:
        child.kill()
        child.wait()
    ctx = ptrace_context()
    reason = selftest_reason(note, ctx)
    return {
        "available": not reason,
        "reason": reason,
        "context": ctx,
        "note": note,
        "frames": len(FRAME.findall(text)),
    }


def in_fork_handler(text: str) -> bool:
    """True when one thread's backtrace is inside rocprofiler-sdk's fork child handler."""
    starts = [m.start() for m in THREAD.finditer(text)] or [0]
    for i, s in enumerate(starts):
        block = text[s : starts[i + 1] if i + 1 < len(starts) else len(text)]
        if SDK_FORK_HANDLER.search(block):
            return True
        if PTL_POOL.search(block) and LOCK.search(block) and FORK.search(block):
            return True
    return False


def thread_blocks(text: str) -> list[tuple[str, list[str]]]:
    """(header line, frame lines) per thread of a "thread apply all bt" text, in gdb's order."""
    starts = [m.start() for m in THREAD.finditer(text)]
    out = []
    for i, s in enumerate(starts):
        block = text[s : starts[i + 1] if i + 1 < len(starts) else len(text)].splitlines()
        out.append((block[0].strip(), [x.strip() for x in block[1:] if FRAME.match(x)]))
    return out


def main_thread_frames(text: str, pid: int) -> list[str]:
    """Frames of the process's main thread (LWP == pid, else gdb's thread 1; gdb prints it last)."""
    blocks = thread_blocks(text)
    hit = next((f for h, f in blocks if f"(LWP {pid})" in h), None)
    if hit is None:
        hit = next((f for h, f in blocks if h.startswith("Thread 1 ")), [])
    return hit


def ordered_frames(text: str, pid: int, limit: int = 40) -> list[str]:
    """Up to *limit* frames, the main thread's first (whole, even past the limit), then the other threads' in gdb's
    order; text without thread headers keeps its frame order."""
    if not THREAD.search(text):
        return [x.strip() for x in text.splitlines() if FRAME.match(x)][:limit]
    main = main_thread_frames(text, pid)
    rest = [x.strip() for x in text.splitlines() if FRAME.match(x)]
    for f in main:
        if f in rest:
            rest.remove(f)
    return main + rest[: max(0, limit - len(main))]


def record(
    pid: int, prefix: str | Path, *, child: bool = True, age_s: float | None = None, timeout: float = 40.0
) -> dict:
    """Capture pid's stacks into <prefix>.child<pid>.stack.txt (.pid<pid>. for a process that is not a fork child).
    ``frames``: up to 40 frames with the main thread's first (ordered_frames); ``main_frames``: the main thread's."""
    parent = ppid(pid)
    text, note = capture(pid, timeout)
    path = Path(f"{prefix}.{'child' if child else 'pid'}{pid}.stack.txt")
    with contextlib.suppress(OSError):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + (f"{NOT_CAPTURED}: {note}\n" if note else ""))
    return {
        "pid": pid,
        "ppid": parent,
        "comm": comm(pid),
        "child": child,
        "age_s": None if age_s is None else round(age_s, 1),
        "note": note,
        "fork_handler": not note and in_fork_handler(text),
        "file": str(path),
        "frames": ordered_frames(text, pid),
        "main_frames": main_thread_frames(text, pid),
    }


def fork_handler(records) -> dict | None:
    """The first record of a fork child whose stack is in the SDK fork handler, or None."""
    return next((r for r in records or () if r.get("child") and r.get("fork_handler")), None)


def summary(records, watched: bool = True) -> str:
    """What the stacks of a hang show, for the finding's detail."""
    kids = [r for r in records or () if r.get("child")]
    hit = fork_handler(kids)
    if hit:
        return f"child {hit['pid']} is in rocprofiler-sdk's fork handler: {hit['file']}"
    if not kids:
        why = "no fork child of the program was alive long enough" if watched else "fork children not watched here"
        return f"{NOT_CAPTURED}: {why}"
    got = [r for r in kids if not r.get("note")]
    if got:
        return "child stack not in rocprofiler-sdk's fork handler: " + ", ".join(r["file"] for r in got)
    return f"{NOT_CAPTURED}: " + "; ".join(sorted({r["note"] for r in kids}))


def _send(pid: int, sig: int) -> None:
    if pid <= 1 or pid == os.getpid():
        return
    try:
        os.kill(pid, sig)
    except PermissionError:
        subprocess.run(["sudo", "-n", "kill", f"-{int(sig)}", str(pid)], capture_output=True)
    except ProcessLookupError:
        pass


def _below(pid: int, root: int) -> bool:
    for _ in range(64):
        if pid == root:
            return True
        if pid <= 1:
            return False
        pid = ppid(pid)
    return False


class ForkChildWatcher:
    """Records the stacks of fork children of programs named *name* (a process whose parent has the same command name)
    below this process that are still alive *after* seconds after they appeared, at most *limit* of them. The parent is
    stopped (SIGSTOP) while gdb reads the child, so a program that kills a stuck child after a time limit cannot do so
    during the capture; it is continued afterwards. capture_now() records every watched child still alive (call it
    before killing the run at a time-out)."""

    def __init__(self, name: str, prefix: str | Path, *, after: float = 2.0, limit: int = 3, poll: float = 0.25):
        self.name, self.prefix, self.after, self.limit, self.poll = name[:15], prefix, after, limit, poll
        self.records: list[dict] = []
        self._born: dict[int, float] = {}
        self._done: set[int] = set()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._th = threading.Thread(target=self._loop, daemon=True)

    def __enter__(self) -> ForkChildWatcher:
        self._th.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        self._th.join(300)

    def children(self) -> list[int]:
        me, out = os.getpid(), []
        for d in Path("/proc").iterdir():
            if not d.name.isdigit() or comm(int(d.name)) != self.name:
                continue
            pid = int(d.name)
            parent = ppid(pid)
            if live(pid) and parent > 1 and comm(parent) == self.name and _below(parent, me):
                out.append(pid)
        return out

    def _take(self, pid: int, now: float) -> None:
        if pid in self._done or len(self.records) >= self.limit or not live(pid):
            return
        self._done.add(pid)
        parent = ppid(pid)
        _send(parent, signal.SIGSTOP)
        try:
            self.records.append(record(pid, self.prefix, age_s=now - self._born.get(pid, now)))
        finally:
            _send(parent, signal.SIGCONT)

    def _scan(self, force: bool) -> None:
        with self._lock:
            now = time.monotonic()
            for pid in self.children():
                self._born.setdefault(pid, now)
                if force or now - self._born[pid] >= self.after:
                    self._take(pid, now)

    def _loop(self) -> None:
        while not self._stop.wait(self.poll):
            with contextlib.suppress(OSError, ValueError):
                self._scan(False)

    def capture_now(self) -> None:
        with contextlib.suppress(OSError, ValueError):
            self._scan(True)
