# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The vLLM server lifecycle of the serving drivers, on the GPU node (standard library only, Python 3.10 or newer).

``Server(argv, log=..., port=...)``: ``start()`` runs argv (``[prefix] vllm serve ... --port P``) in its own session
with the node's environment minus *unset* plus *env*, its output in *log*; with ``short_tmp`` TMPDIR points to a
short link (a private directory under /tmp holding a link to that directory: vLLM's IPC socket paths may not exceed 107
characters). The server's processes are followed as a ``procs.ProcessTree`` (its session, descendants that start their
own session, and with ``adopt`` orphans reparented to this child-subreaper driver), so workers that leave the session
are stopped too. ``wait_up(servers, limit)``: until every server answers /health with 200 (False with the indices of
servers that exited). ``stop(limit)``: SIGINT to the server's group (profilers write their output), SIGKILL of every
live process of its tree and session after *limit* s; returns the seconds it took. ``stop_all(servers, limit)``: the
same for several servers, returns the pids still running.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import contextlib
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

try:
    from . import procs
except ImportError:  # node side: this directory is on sys.path
    import procs  # type: ignore[no-redef]


def http(url: str, method: str = "GET", timeout: float = 600.0) -> int:
    """HTTP status of one request to a local server; 0 when it could not connect."""
    req = urllib.request.Request(url, method=method, data=b"" if method == "POST" else None)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # nosec B310 - a local test server URL
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except (urllib.error.URLError, OSError):
        return 0


def healthy(port: int, timeout: float = 10.0) -> bool:
    return http(f"http://127.0.0.1:{port}/health", timeout=timeout) == 200


def session_pids(sid: int) -> list[int]:
    """Live (not zombie) processes of session *sid*."""
    out = []
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            st = procs.stat(int(d.name))
            if st and st.session == sid and st.state != "Z":
                out.append(int(d.name))
    return out


def short_tmpdir(target: str | os.PathLike) -> str:
    """A short TMPDIR path: <private dir under /tmp>/t, a link to *target* (created); remove_short_tmpdir removes it."""
    Path(target).mkdir(parents=True, exist_ok=True)
    link = Path(tempfile.mkdtemp(prefix="rtv")) / "t"  # mkdtemp: mode 0700, a fresh name
    link.symlink_to(Path(target).resolve())
    return str(link)


def remove_short_tmpdir(link: str) -> None:
    if link:
        with contextlib.suppress(OSError):
            os.unlink(link)
        shutil.rmtree(os.path.dirname(link), ignore_errors=True)


class Server:
    def __init__(
        self,
        argv: Sequence[str],
        *,
        log: str | os.PathLike,
        port: int,
        env: Mapping[str, str] | None = None,
        unset: Iterable[str] = (),
        short_tmp: str | os.PathLike | None = None,
        adopt: bool = False,
        cwd: str | os.PathLike | None = None,
    ) -> None:
        self.argv, self.log, self.port = [str(a) for a in argv], str(log), int(port)
        self.env, self.unset, self.short_tmp, self.adopt, self.cwd = dict(env or {}), set(unset), short_tmp, adopt, cwd
        self.proc: subprocess.Popen | None = None
        self.tree: procs.ProcessTree | None = None
        self.link = ""

    def start(self) -> None:
        env = {k: v for k, v in os.environ.items() if k not in self.unset}
        env.update(self.env)
        if self.short_tmp:
            self.link = short_tmpdir(self.short_tmp)
            env["TMPDIR"] = self.link
        with open(self.log, "w") as fh:
            self.proc = procs.spawn_group(self.argv, env=env, cwd=self.cwd, stdout=fh, stderr=subprocess.STDOUT)
        self.tree = procs.ProcessTree(self.proc.pid, adopt=self.adopt)

    def healthy(self, timeout: float = 10.0) -> bool:
        return healthy(self.port, timeout)

    def exited(self) -> bool:
        return self.proc is None or self.proc.poll() is not None

    def alive(self) -> bool:
        return not self.exited()

    def live(self) -> set[int]:
        """Running processes of the server: its tree's live members and anything left in its session."""
        if self.proc is None or self.tree is None:
            return set()
        self.tree.refresh()
        return self.tree.live() | set(session_pids(self.proc.pid))

    def pids(self) -> list[int]:
        return sorted(self.live())

    def rss_mb(self) -> int:
        tot = 0
        for p in self.pids():
            with contextlib.suppress(OSError, ValueError, IndexError):
                for line in Path(f"/proc/{p}/status").read_text().splitlines():
                    if line.startswith("VmRSS:"):
                        tot += int(line.split()[1])
        return tot // 1024

    def gpu_pids(self) -> list[int]:
        return procs.kfd_holders(self.pids())[0]

    def wait(self, limit: float = 1800.0, poll: float = 10.0, log: Callable[[str], None] | None = None) -> bool:
        """Until /health answers 200 (True) or the server exits or *limit* s pass (False)."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < limit:
            self.live()  # follow workers while the server starts
            if self.healthy():
                if log:
                    log(f"server on port {self.port}: up after {round(time.monotonic() - t0)} s")
                return True
            if self.exited():
                if log:
                    log(f"server on port {self.port}: exited during start-up")
                return False
            time.sleep(poll)
        return False

    def interrupt(self) -> None:
        if self.proc is not None:
            procs.kill_group(self.proc.pid, signal.SIGINT)

    def kill(self) -> None:
        """SIGKILL of every live process of the tree and the session; reaps the leader."""
        if self.proc is None or self.tree is None:
            return
        self.tree.refresh()
        self.tree.kill()
        for pid in session_pids(self.proc.pid):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.proc.wait(timeout=60)

    def close(self) -> None:
        remove_short_tmpdir(self.link)
        self.link = ""

    def stop(self, limit: float = 300.0) -> float:
        """SIGINT, then SIGKILL after *limit* s; returns the seconds the stop took (the server's processes gone or
        killed). The short TMPDIR link is removed."""
        t0 = time.monotonic()
        if self.proc is not None:
            self.interrupt()
            while time.monotonic() - t0 < limit and self.live():
                time.sleep(1)
            self.kill()
            for _ in range(30):
                if not self.live():
                    break
                time.sleep(1)
        self.close()
        return round(time.monotonic() - t0, 1)


def wait_up(
    servers: Sequence[Server], limit: float, poll: float = 10.0, log: Callable[[str], None] | None = None
) -> tuple[bool, list[int]]:
    """(every server answered /health with 200, indices of servers that exited during start-up)."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < limit:
        for s in servers:
            s.live()
        exited = [i for i, s in enumerate(servers) if s.exited()]
        if exited:
            return False, exited
        up = sum(1 for s in servers if s.healthy())
        if up == len(servers):
            return True, []
        if log:
            log(f"{up} of {len(servers)} servers up after {time.monotonic() - t0:.0f} s")
        time.sleep(poll)
    return False, []


def stop_all(servers: Sequence[Server], limit: float) -> list[int]:
    """SIGINT to every server, SIGKILL of what still runs after *limit* s; returns the pids still running after."""
    for s in servers:
        s.interrupt()
    t0 = time.monotonic()
    while time.monotonic() - t0 < limit and any(s.live() for s in servers):
        time.sleep(1)
    for s in servers:
        s.kill()
        s.close()
    time.sleep(2)
    procs.reap_orphans()
    return sorted(set().union(*(s.live() for s in servers))) if servers else []
