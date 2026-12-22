# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Node-side helper of the profiler tests: bounded runs, output scans, GPU process checks, hardware facts.

Runs on the GPU node with the system Python (3.10 or newer, standard library only). The controller stages this
directory and calls one subcommand per step; every subcommand prints ``PROFILER_NODE_RESULT <json>`` as its last line.

  profiler_node.py [--path-prepend DIR] run --timeout S [--stall S] [--no-core] [--kfd-wait S | --no-kfd-check]
                   [--log F] [--scan DIR] [--scan-opts JSON] [--rm PATH ...] [--stacks-on-timeout] [--keep-stragglers]
                   [--as-root [--root-env K,K]] [--inner-result] -- CMD ...
  profiler_node.py scan DIR [--scan-opts JSON]
  profiler_node.py gpu-procs [--exclude PID ...]
  profiler_node.py hw-profile
  profiler_node.py facts
  profiler_node.py attach-session --spec JSON
  profiler_node.py ptrace-probe
  profiler_node.py stacks-selftest
  profiler_node.py trace-processor [--no-download]
  profiler_node.py klog [--since T]
  profiler_node.py spm-budget take|exhaust|count [--note TEXT]
  profiler_node.py exec -- CMD ...

``run`` starts CMD in its own session, echoes its output, and stops it after --timeout s, or after --stall s without
new output on stdout or stderr, as a time-out (rc 124; ``stalled`` says why for a stall): with --stacks-on-timeout it
first records the thread stacks of the run's live processes (stacks.record; the texts are printed after the output, the
classification is the result's ``stacks``), then kills the whole tree. The wrapper is a child subreaper, so orphans of
the run stay in the tree; a pid is killed only while its start time is the recorded one (procs.ProcessTree). When the
wrapper is itself terminated it kills the tree and prints its result line first. After the run it waits until none of
the run's processes holds the GPU (procs.wait_gpu_released). --as-root runs CMD as root (privileged.as_root) with only
the variables named by --root-env; --inner-result puts the last result line CMD printed into ``inner``.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import csv
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time

try:
    from . import klog, privileged, procs, spm_budget, stacks, trace_processor, trace_records
except ImportError:  # run as a script: this directory is sys.path[0]
    import klog  # type: ignore[no-redef]
    import privileged  # type: ignore[no-redef]
    import procs  # type: ignore[no-redef]
    import spm_budget  # type: ignore[no-redef]
    import stacks  # type: ignore[no-redef]
    import trace_processor  # type: ignore[no-redef]
    import trace_records  # type: ignore[no-redef]

MARKER = "PROFILER_NODE_RESULT "
KFD_PROC = Path("/sys/class/kfd/kfd/proc")
KFD_TOPOLOGY = Path("/sys/class/kfd/kfd/topology/nodes")
DEFAULT_IGNORED_PROCS = "gpuagent"  # a site monitoring agent that keeps the driver open
PROFILER_ENV = re.compile(
    r"^(LD_PRELOAD|HSA_TOOLS_LIB|ROCP_TOOL_LIBRARIES|ROCP_TOOL_ATTACH|ROCPROF\w*|ROCPROFILER\w*|"
    r"KINETO\w*|AMD_LOG_LEVEL)$"
)
# variables a command run with --as-root always gets (when set here), besides those named by --root-env
ROOT_ENV = (
    "PATH",
    "LD_LIBRARY_PATH",
    "ROCM_PATH",
    "ROCR_VISIBLE_DEVICES",
    "HSA_DISABLE_COREDUMP_ON_EXCEPTION",
    "ROCM_TEST_PROFILER_NODE_HELPER",
)
INNER_LINE_MAX = 16 << 20


def emit(result: dict) -> None:
    """Print the result line the controller parses (on a line of its own)."""
    sys.stdout.write("\n" + MARKER + json.dumps(result, sort_keys=True) + "\n")
    sys.stdout.flush()


def note(text: str) -> None:
    """A line of the wrapper's own in the run's output (marked, so it cannot be taken for the command's)."""
    sys.stdout.write(f"\n[profiler_node] {text}\n")
    sys.stdout.flush()


no_core = procs.no_core


# ---------------------------------------------------------------- processes


def alive(pid: int) -> bool:
    return procs.alive(pid)


def kfd_sysfs_pids() -> set[int]:
    return {int(p.name) for p in KFD_PROC.glob("*") if p.name.isdigit()} if KFD_PROC.exists() else set()


def in_child_pidns() -> bool:
    return procs.in_child_pidns()


def wait_kfd_clear(pids: set[int], limit: float, tree: procs.ProcessTree | None = None) -> tuple[list[int], str]:
    """(pids of the run still holding the GPU after waiting up to limit s, how that was checked): the KFD process list
    in the initial pid namespace; in a child pid namespace (KFD lists host pids) the run's own live processes with
    /dev/kfd open."""
    if not in_child_pidns():
        end = time.monotonic() + max(0.0, limit)
        while True:
            left = sorted(kfd_sysfs_pids() & pids)
            if not left or time.monotonic() >= end:
                return left, "kfd_sysfs"
            time.sleep(0.5)
    return procs.wait_gpu_released(pids, limit, tree)


# ---------------------------------------------------------------- run


class _Inner:
    """The last result line (MARKER ...) of the command's own output, found across output chunks."""

    def __init__(self) -> None:
        self.tail = b""
        self.line = b""
        self.mark = MARKER.encode()

    def feed(self, chunk: bytes) -> None:
        data = self.tail + chunk
        *done, self.tail = data.split(b"\n")
        for ln in done:
            if ln.startswith(self.mark):
                self.line = ln
        if len(self.tail) > INNER_LINE_MAX:
            self.tail = self.tail[-(1 << 20) :]

    def result(self) -> dict | None:
        ln = self.tail if self.tail.startswith(self.mark) else self.line
        if not ln:
            return None
        try:
            return json.loads(ln[len(self.mark) :].decode(errors="replace"))
        except ValueError:
            return None


def root_command(cmd: list[str], keys: str) -> list[str]:
    """cmd as root with the ROOT_ENV variables and those named in keys (comma list) that are set here."""
    names = list(dict.fromkeys([*ROOT_ENV, *[k for k in (keys or "").split(",") if k]]))
    return privileged.as_root(cmd, {k: os.environ[k] for k in names if k in os.environ})


def cmd_run(a: argparse.Namespace) -> int:  # noqa: C901 - start, watch, kill, report
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        emit({"error": "no command"})
        return 2
    if a.as_root:
        try:
            cmd = root_command(cmd, a.root_env)
        except privileged.NoRootAccessError as e:
            msg = f"cannot run {cmd[0]} as root: Permission denied ({e})"
            print(msg, flush=True)
            emit({"rc": 126, "error": msg, "timed_out": False, "duration": 0.0, "as_root_refused": str(e)})
            return 0
    log = open(a.log, "wb") if a.log else None  # noqa: SIM115 - closed below, also on the signal path
    t0 = time.monotonic()
    subreaper = procs.set_child_subreaper()
    state: dict = {"terminated": False, "exit": None, "last_out": time.monotonic(), "p": None, "finished": False}
    err_chunks: list[bytes] = []
    inner = _Inner() if a.inner_result else None
    stack_records: list[dict] = []
    tree: procs.ProcessTree | None = None
    threads: list[threading.Thread] = []

    def finish(rc: int, timed_out: bool, kfd_wait: float, stalled: str = "") -> None:  # noqa: C901 - one result
        if state["finished"]:
            return
        state["finished"] = True
        for th in threads:
            th.join(5)
        if a.stderr_after:
            err = b"".join(err_chunks)  # the command's stdout, then its stderr (as stdout + stderr of capture_output)
            sys.stdout.buffer.write(err)
            sys.stdout.buffer.flush()
            if log:
                log.write(err)
        for rec in stack_records:
            with contextlib.suppress(OSError):
                text = ("\n" + Path(rec["file"]).read_text(errors="replace")).encode()
                sys.stdout.buffer.write(text)
                sys.stdout.buffer.flush()
                if log:
                    log.write(text)
        if log:
            log.close()
        end_t = state["exit"] if state["exit"] is not None and not timed_out else time.monotonic()
        duration = round(end_t - t0, 3)
        pids = tree.ever if tree else set()
        if a.no_kfd_check:
            left, how = [], "not_requested"
        else:
            left, how = wait_kfd_clear(set(pids), kfd_wait, tree)
        res = {
            "rc": rc,
            "timed_out": timed_out,
            "terminated": state["terminated"],
            "duration": duration,
            "pids": sorted(pids),
            "kfd_leftover": left,
            "kfd_leftover_check": how,
            "subreaper": subreaper,
        }
        if stalled:
            res["stalled"] = stalled
        if a.stacks_on_timeout:
            res["stacks"] = stack_records
        if inner is not None:
            res["inner"] = inner.result()
        if a.scan and not state["terminated"]:
            res["scan"] = scan(Path(a.scan), json.loads(a.scan_opts or "{}"))
        emit(res)
        if os.environ.get("ROCM_TEST_PROFILER_KEEP_OUTPUTS") != "1" and not state["terminated"]:
            for path in a.rm or []:
                rm_tree(Path(path))

    def on_signal(signum, _frame) -> None:
        state["terminated"] = True
        if tree is not None:
            tree.refresh()
            tree.kill()
        elif state["p"] is not None:
            procs.kill_group(state["p"].pid)
        finish(128 + signum, False, 0.0)
        os._exit(128 + signum)

    # installed before the command starts: a stop that arrives while it starts still kills it
    for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(s, on_signal)
    try:
        p = procs.spawn_group(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE if a.stderr_after else subprocess.STDOUT,
            stdin=None,
            preexec_fn=procs.no_core if a.no_core else None,
        )
    except OSError as e:
        emit({"rc": 127, "error": f"{e.__class__.__name__}: {e}", "timed_out": False, "duration": 0.0})
        return 0
    state["p"] = p
    tree = procs.ProcessTree(p.pid, adopt=subreaper)

    def reap() -> None:
        # a blocking wait returns when the leader exits; the poll loop below only samples every 0.2 s
        with contextlib.suppress(OSError):
            p.wait()
            state["exit"] = time.monotonic()

    threading.Thread(target=reap, daemon=True).start()

    def pump(stream, sink) -> None:
        for chunk in iter(lambda: stream.read1(65536), b""):
            state["last_out"] = time.monotonic()
            sink(chunk)

    def to_stdout(chunk: bytes) -> None:
        sys.stdout.buffer.write(chunk)
        sys.stdout.buffer.flush()
        if log:
            log.write(chunk)
        if inner is not None:
            inner.feed(chunk)

    threads.append(threading.Thread(target=pump, args=(p.stdout, to_stdout), daemon=True))
    if a.stderr_after:
        threads.append(threading.Thread(target=pump, args=(p.stderr, err_chunks.append), daemon=True))
    for th in threads:
        th.start()

    timed_out, stalled = False, ""
    end = t0 + a.timeout
    while p.poll() is None:
        tree.refresh()
        if subreaper:
            procs.reap_orphans(keep={p.pid})
        now = time.monotonic()
        if a.stall and now - state["last_out"] > a.stall:
            stalled = f"no output for {a.stall:.0f} s"
            break
        if now > end:
            timed_out = True
            break
        time.sleep(0.2)
    tree.refresh()
    if stalled or timed_out:
        note(f"{stalled or f'no exit within {a.timeout:.0f} s'}: stopping the run")
        if a.stacks_on_timeout:
            note("recording the thread stacks of the run's live processes")
            stack_records.extend(timeout_stacks(p.pid, tree, a.log))
        tree.refresh()
        tree.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            p.wait(timeout=60)
        rc = 124
    else:
        rc = p.returncode
        # the leader exited: processes it left in its group (or below it) are killed as well, unless the test inspects
        # them itself (--keep-stragglers)
        stragglers = {x for x in tree.live() if x != p.pid}
        if stragglers and not a.keep_stragglers:
            tree.kill(pids=stragglers)
    if subreaper:
        procs.reap_orphans(keep={p.pid})
    finish(rc, timed_out or bool(stalled), a.kfd_wait, stalled)
    return 0


def timeout_stacks(leader: int, tree: procs.ProcessTree, log: str | None, limit: int = 3) -> list[dict]:
    """Thread stacks of the run's live processes before the time-out kill (fork children first: a child named like
    its parent inside the run), written next to the log (else in the working directory)."""
    prefix = log[:-4] if log and log.endswith(".log") else (log or str(Path.cwd() / "run"))
    return procs.thread_stacks(leader, tree, prefix, limit)


def rm_tree(path: Path) -> None:
    """Remove path; directories left read-only by a test are made writable first."""
    if not path.exists() and not path.is_symlink():
        return
    if path.is_dir() and not path.is_symlink():
        for d in [path, *path.rglob("*")]:
            if d.is_dir() and not d.is_symlink():
                with contextlib.suppress(OSError):
                    d.chmod(0o755)
        shutil.rmtree(path, ignore_errors=True)
    else:
        with contextlib.suppress(OSError):
            path.unlink()


# ---------------------------------------------------------------- scan


def kernel_names(files: list[Path]) -> tuple[dict, list[str]]:
    """Raw Kernel_Name counts over rocprofv3 kernel-trace CSV files. A file that cannot be read to the end counts up to
    that point and is listed in the second value."""
    c: collections.Counter = collections.Counter()
    bad = []
    for f in files:
        try:
            with open(f, newline="", errors="replace") as fh:
                for r in csv.DictReader(fh):
                    if r.get("Kernel_Name") is None:
                        raise KeyError("Kernel_Name")
                    c[r["Kernel_Name"]] += 1
        except (OSError, KeyError, csv.Error) as e:
            bad.append(f"{f}: {e.__class__.__name__}: {e}")
    return dict(c), bad


def start_timestamps(f: Path) -> list[int]:
    with open(f, newline="", errors="replace") as fh:
        return [int(x["Start_Timestamp"]) for x in csv.DictReader(fh) if x.get("Start_Timestamp", "").isdigit()]


def rocpd_counts(db: Path, tables) -> dict:
    out = {}
    try:
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as c:
            for t in tables:
                try:
                    out[t] = c.execute(f"select count(*) from {t}").fetchone()[0]  # nosec B608 - fixed table names
                except sqlite3.Error as e:
                    out[t] = f"error: {e}"
    except sqlite3.Error as e:
        out = {t: f"error: {e}" for t in tables}
    return out


def att_waves(d: Path, kernel: str) -> tuple[int | None, int | None]:
    """Hit counts of the kernel's first instruction (waves started on the traced CUs) and of its s_endpgm (waves seen to
    the end) in the thread-trace decoder's stats CSVs; None when nothing was decoded."""
    started = ended = None
    for f in d.rglob("stats_ui_output_agent_*_dispatch_*.csv"):
        take = first = False
        with open(f, errors="replace") as fh:
            for r in csv.DictReader(fh):
                ins = r.get("Instruction", "")
                if ins.startswith("; "):
                    take, first = kernel in r.get("Source", ""), True
                    continue
                if not take:
                    continue
                if first:
                    started, first = (started or 0) + int(r.get("Hitcount") or 0), False
                if ins.startswith("s_endpgm"):
                    ended = (ended or 0) + int(r.get("Hitcount") or 0)
    return started, ended


def scan(d: Path, opts: dict) -> dict:
    """What a test needs from a profiler output directory, read on the node. opts: kernel_names (default true),
    csv_lines (lines minus the header of every CSV whose name ends with one of the given suffixes), rocpd_tables
    (count(*) per table of every .db), timestamps (Start_Timestamp lists of CSVs with these suffixes), att_kernel, sizes
    (bytes per file), records (record counts per output format and domain, trace_records.records)."""
    if not d.exists():
        return {"exists": False}
    files = sorted(p for p in d.rglob("*") if p.is_file())
    rel = [str(p.relative_to(d)) for p in files]
    res: dict = {"exists": True, "files": rel[:5000], "subdirs": sorted(p.name for p in d.iterdir() if p.is_dir())}
    if opts.get("sizes"):
        res["sizes"] = {r: p.stat().st_size for r, p in zip(rel, files, strict=True)}
    if opts.get("kernel_names", True):
        ktrace = [p for p in files if p.name.endswith("kernel_trace.csv")]
        res["kernel_names"], res["unreadable"] = kernel_names(ktrace)
    res["csv_lines"] = {}
    for suffix in opts.get("csv_lines", []):
        for p in files:
            if p.name.endswith(suffix):
                with open(p, errors="replace") as fh:
                    res["csv_lines"][str(p.relative_to(d))] = max(0, sum(1 for _ in fh) - 1)
    tables = opts.get("rocpd_tables", [])
    res["rocpd"] = (
        {str(p.relative_to(d)): rocpd_counts(p, tables) for p in files if p.suffix == ".db"} if tables else {}
    )
    res["timestamps"] = {}
    for suffix in opts.get("timestamps", []):
        for p in files:
            if p.name.endswith(suffix):
                res["timestamps"][str(p.relative_to(d))] = start_timestamps(p)
    if opts.get("att_kernel"):
        res["att_sizes"] = [p.stat().st_size for p in files if p.suffix == ".att"]
        res["att_waves"] = list(att_waves(d, opts["att_kernel"]))
    if opts.get("records"):
        res["records"] = trace_records.records(d)
    return res


def cmd_scan(a: argparse.Namespace) -> int:
    emit(scan(Path(a.dir), json.loads(a.scan_opts or "{}")))
    return 0


# ---------------------------------------------------------------- GPU processes and facts


def sudo_n_ok() -> bool:
    return privileged.sudo_n_ok()


def kernel_at_least(major: int, minor: int) -> bool:
    m = re.match(r"(\d+)\.(\d+)", os.uname().release)
    return bool(m) and (int(m.group(1)), int(m.group(2))) >= (major, minor)


def kfd_fd_holders() -> tuple[set[int], str]:
    """(pids, gap): processes of this pid namespace with /dev/kfd open, and '' when every process was looked at, else
    why not."""
    pids, denied = set(), []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        h = procs.holds_kfd(int(d.name))
        if h is None:
            denied.append(d.name)
        elif h:
            pids.add(int(d.name))
    gap = ""
    if denied:
        r = privileged.run_as_root(
            ["find", *[f"/proc/{p}/fd" for p in denied], "-maxdepth", "1", "-lname", "/dev/kfd"], timeout=120
        )
        if r.returncode in (0, 1) and privileged.root_access():  # find exits 1 when a process ended meanwhile
            pids |= {int(m.group(1)) for m in re.finditer(r"/(\d+)/fd/[^/\n]+$", r.stdout, re.M)}
        else:
            gap = "fd_tables_of_other_users_unreadable"
    if in_child_pidns():
        gap = "child_pid_namespace" + (f"+{gap}" if gap else "")
    return pids, gap


def proc_comm(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/comm").read_text().strip()
    except OSError:
        return ""


def gpu_processes(exclude=()) -> dict:
    """Other GPU processes on the node. Linux 6.17 and later can run a GPU process without a KFD sysfs entry, so there
    an empty sysfs list is confirmed from the /dev/kfd holders of every process; idle_check says how far it holds.
    on_gpu: the subset on the GPUs of ROCR_VISIBLE_DEVICES (gpu_ids), which other jobs on the node do not touch."""
    ign_names = set(
        os.environ.get("ROCM_TEST_PROFILER_IGNORE_GPU_PROCS", DEFAULT_IGNORED_PROCS).replace(",", " ").split()
    )
    skip = {int(x) for x in exclude} | {os.getpid(), os.getppid()}

    def keep(pid: int) -> bool:
        c = proc_comm(pid)
        return pid not in skip and not (c and c in ign_names)

    sysfs = kfd_sysfs_pids()
    pids = sorted(p for p in sysfs if keep(p))
    state, fd_only = "verified_by_sysfs(kernel<6.17)", []
    if kernel_at_least(6, 17):
        holders, gap = kfd_fd_holders()
        if not (gap.startswith("child_pid_namespace") and pids):
            fd_only = sorted(p for p in holders - sysfs if keep(p))
        state = "verified" if not gap else f"unverified(kernel>=6.17,{gap})"
    every = sorted(set(pids) | set(fd_only))
    gids = visible_gpu_ids()
    return {
        "pids": every,
        "fd_only": fd_only,
        "idle_check": state,
        "comm": {str(p): proc_comm(p) for p in every},
        "gpu_ids": sorted(gids) if gids is not None else None,
        "on_gpu": every if gids is None else [p for p in every if holds_gpu(p, gids)],
    }


def visible_gpu_ids() -> set[int] | None:
    """KFD gpu_ids of the GPUs named by ROCR_VISIBLE_DEVICES (indices into the GPU nodes this process can read, ROCr's
    numbering); None when unset, not numeric or not resolvable (every GPU of the node then counts)."""
    idx = [x.strip() for x in os.environ.get("ROCR_VISIBLE_DEVICES", "").split(",") if x.strip()]
    if not idx or not all(x.isdigit() for x in idx):
        return None
    nodes = gpu_nodes()
    gids = {_gpu_id(nodes[int(x)][0]) if int(x) < len(nodes) else None for x in idx}
    return None if None in gids else {g for g in gids if g is not None}


def holds_gpu(pid: int, gids: set[int]) -> bool:
    """pid has device memory or a queue on one of gids (KFD proc/<pid>/vram_<gpu_id>, queues/*/gpuid). A process
    without a KFD sysfs entry (Linux 6.17+, found through /dev/kfd only) counts: where it runs cannot be read."""
    d = KFD_PROC / str(pid)
    if not d.exists():
        return True
    if any((_read_int(d / f"vram_{g}") or 0) > 0 for g in gids):
        return True
    return any(_read_int(q) in gids for q in d.glob("queues/*/gpuid"))


def cmd_gpu_procs(a: argparse.Namespace) -> int:
    emit(gpu_processes(a.exclude or ()))
    return 0


def glibc_version() -> tuple[int, int]:
    try:
        m = re.search(r"glibc (\d+)\.(\d+)", os.confstr("CS_GNU_LIBC_VERSION") or "")
    except (ValueError, OSError):
        m = None
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def clock_gap_s() -> float:
    """CLOCK_BOOTTIME minus CLOCK_MONOTONIC: the time this host spent suspended since boot."""
    v = os.environ.get("ROCM_TEST_PROFILER_CLOCK_GAP_S")
    if v:
        return float(v)
    return (time.clock_gettime_ns(time.CLOCK_BOOTTIME) - time.clock_gettime_ns(time.CLOCK_MONOTONIC)) / 1e9


def rock_tool(name: str) -> str:
    """``$ROCM_PATH/bin/<name>`` when it is executable, else '': ROCM_PATH is the --rock-dir under test, and a tool of
    that build is never taken from PATH (another install would be judged in its place)."""
    root = os.environ.get("ROCM_PATH", "")
    if not root:
        return ""
    p = Path(root) / "bin" / name
    return str(p) if os.access(p, os.X_OK) else ""


def cmd_facts(_a: argparse.Namespace) -> int:
    emit(
        {
            "euid": os.geteuid(),
            "uid": os.getuid(),
            "gid": os.getgid(),
            "glibc": list(glibc_version()),
            "clock_gap_s": clock_gap_s(),
            "kernel": os.uname().release,
            "sudo_n": sudo_n_ok(),
            "hostname": os.uname().nodename,
            "rocr_visible_devices": os.environ.get("ROCR_VISIBLE_DEVICES", ""),
            "child_pidns": in_child_pidns(),
            "python": sys.version.split()[0],
            "rocprofv3": shutil.which("rocprofv3") or "",
            "rocprofv3_avail": rock_tool("rocprofv3-avail"),
            "rtcwake": shutil.which("rtcwake") or "",
            # variables of the node's environment that load or configure a profiler (every test inherits them)
            "profiler_env": {k: v for k, v in os.environ.items() if PROFILER_ENV.match(k)},
        }
    )
    return 0


# ---------------------------------------------------------------- hardware profile


def _props(node: Path) -> dict | None:
    """Numeric properties of a KFD topology node; None when its properties file cannot be read."""
    out = {}
    try:
        for line in (node / "properties").read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1].lstrip("-").isdigit():
                out[parts[0]] = int(parts[1])
    except OSError:
        return None
    return out


def gpu_nodes(unreadable: list[int] | None = None) -> list[tuple[Path, dict]]:
    """GPU nodes of the KFD topology this process can read, in node order (the numbering ROCR_VISIBLE_DEVICES uses).
    ROCr skips a node it may not read (a container given only some GPUs: EPERM), so it is skipped here too; the ids of
    such nodes are appended to *unreadable* when given."""
    out = []
    for n in sorted((p for p in KFD_TOPOLOGY.glob("*") if p.name.isdigit()), key=lambda p: int(p.name)):
        props = _props(n)
        if props is None:
            if unreadable is not None:
                unreadable.append(int(n.name))
            continue
        if props.get("simd_count", 0) > 0:
            out.append((n, props))
    return out


def _gfx(v: int) -> str:
    return f"gfx{v // 10000}{(v // 100) % 100:x}{v % 100:x}" if v else ""


def _read_int(path: Path) -> int | None:
    try:
        return int(Path(path).read_text().strip())
    except (OSError, ValueError):
        return None


def _avail_run(args: list[str]) -> tuple[str, str]:
    tool = rock_tool("rocprofv3-avail")
    if not tool:
        return "", "rocprofv3-avail_not_found"
    try:
        r = subprocess.run([tool, *args], capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return "", f"rocprofv3-avail_{args[-1].lstrip('-')}_timeout"
    except OSError as e:
        return "", f"rocprofv3-avail_{e.__class__.__name__}"
    return r.stdout, "" if r.returncode == 0 else f"rocprofv3-avail_{args[-1].lstrip('-')}_rc{r.returncode}"


def _mem(p: dict, family: str) -> tuple[int, int, bool]:
    dev = Path(f"/sys/class/drm/renderD{p.get('drm_render_minor', 0)}/device")
    vram, vram_used = _read_int(dev / "mem_info_vram_total"), _read_int(dev / "mem_info_vram_used")
    gtt, gtt_used = _read_int(dev / "mem_info_gtt_total"), _read_int(dev / "mem_info_gtt_used")
    apu = not vram or (gtt is not None and vram < gtt and family == "rdna" and vram <= 32 << 30)
    if vram and not (apu and gtt and gtt > vram):
        return vram, vram_used or 0, bool(apu)
    return (gtt or vram or 0), (gtt_used or vram_used or 0), bool(apu)


def _gpu_id(node: Path) -> int | None:
    return _read_int(node / "gpu_id")


def _procs_on_gpu(node: Path) -> list[int]:
    """Other processes with device memory or a queue on this GPU (KFD proc/<pid>/vram_<gpu_id>, queues/*/gpuid)."""
    gid = _gpu_id(node)
    out = []
    for pid in gpu_processes()["pids"]:
        d = KFD_PROC / str(pid)
        if gid is None or not d.exists():
            out.append(pid)
            continue
        vram = _read_int(d / f"vram_{gid}") or 0
        queues = [_read_int(q) for q in d.glob("queues/*/gpuid")]
        if vram > 0 or gid in queues:
            out.append(pid)
    return out


def hw_profile() -> dict:
    """GPU under test (first ROCR_VISIBLE_DEVICES index, KFD node order): topology, counters, profiling features."""
    nodes = gpu_nodes()
    first = (os.environ.get("ROCR_VISIBLE_DEVICES") or "0").split(",")[0]
    idx = int(first) if first.isdigit() and int(first) < len(nodes) else 0
    prof: dict = {
        "version": 5,
        "gpu_index": idx,
        "gpu_count": len(nodes),
        "avail_tool": rock_tool("rocprofv3-avail"),
    }
    if first.isdigit() and int(first) >= len(nodes):
        prof["gpu_index_error"] = f"ROCR_VISIBLE_DEVICES={first}_but_{len(nodes)}_gpus(profile_of_gpu_0)"
    if not nodes:
        return dict(prof, gfx="", family="other")
    node, p = nodes[idx]
    gfx = _gfx(p.get("gfx_target_version", 0))
    simd_per_cu = max(1, p.get("simd_per_cu", 4))
    se = max(1, p.get("array_count", 1) // max(1, p.get("simd_arrays_per_engine", 1)))
    xcc = max(1, p.get("num_xcc", 1))
    family = "cdna" if re.match(r"gfx9", gfx) else "rdna" if re.match(r"gfx1[0-9]", gfx) else "other"
    mem, used, apu = _mem(p, family)
    pmc, err = _avail_run(["list", "--pmc"])
    counters = sorted(set(re.findall(r"(?<!\w)([A-Z][A-Za-z0-9_]{2,})(?!\w)", pmc)) - {"GPU", "Name"})
    err = "" if counters else (err or "rocprofv3-avail_listed_no_counters")
    busy = _procs_on_gpu(node)
    pcs, pcs_err = _avail_run(["info", "--pc-sampling"])
    spm, spm_err = _avail_run(["info", "--spm"])
    # a failed query leaves its feature unknown (pcs_query_error / spm_query_error), not absent
    prof.update(avail_ok=not err, avail_error=err, pcs_query_error=pcs_err, spm_query_error=spm_err)
    prof.update(
        gfx=gfx,
        family=family,
        wave_size=p.get("wave_front_size", 64),
        cu_count=p.get("simd_count", 0) // simd_per_cu,
        simd_per_cu=simd_per_cu,
        se_count=se,
        num_xcc=xcc,
        se_per_xcc=max(1, se // xcc),
        max_waves_per_simd=p.get("max_waves_per_simd", 0),
        apu=bool(apu),
        mem_gb=round(mem / 2**30, 1),
        mem_free_gb=round(max(0, mem - used) / 2**30, 1),
        counters=counters,
        pcs_methods=sorted(set(re.findall(r"Method\s*:\s*(\w+)", pcs))),
        pcs_busy=busy,
        spm=bool(re.search(r"Counter_Name", spm)),
        att=family in ("cdna", "rdna") and not re.match(r"gfx10", gfx),
        xnack=bool(re.match(r"gfx9(08|0a|4\d|5\d)", gfx)),
    )
    return prof


def cmd_hw_profile(_a: argparse.Namespace) -> int:
    emit(hw_profile())
    return 0


# ---------------------------------------------------------------- attach session


def _attach_session():
    try:
        from . import attach_session
    except ImportError:
        import attach_session  # type: ignore[no-redef]
    return attach_session


def cmd_attach_session(a: argparse.Namespace) -> int:
    attach_session = _attach_session()

    spec = json.loads(a.spec)
    env = dict(os.environ)
    for k in spec.get("env_unset", []):
        env.pop(k, None)
    env.update(spec.get("env_set", {}))
    r = attach_session.run_with_attach(
        spec["cmd"],
        env,
        spec["dir"],
        spec["rocprofv3"],
        spec.get("opts", ["--kernel-trace"]),
        timeout=spec.get("timeout", 900),
        preexec_fn=no_core if spec.get("no_core") else None,
        settle=spec.get("settle", 0.0),
        expect_records=spec.get("expect_records", False),
    )
    r["kernels"] = dict(r.get("kernels") or {})
    for k in ("txt", "attacher_txt"):
        if isinstance(r.get(k), str):
            r[k] = r[k][-200000:]
    emit(r)
    return 0


def cmd_ptrace_probe(_a: argparse.Namespace) -> int:
    """Whether a rocprofv3 attach could ptrace a process here (attach_session.ptrace_probe), with its reason."""
    attach_session = _attach_session()
    emit(dict(attach_session.ptrace_probe(), reason=attach_session.ptrace_denied()))
    return 0


def cmd_stacks_selftest(_a: argparse.Namespace) -> int:
    """Whether thread stacks can be taken on this node (stacks.selftest: gdb on a sleeping child of this process)."""
    emit(stacks.selftest())
    return 0


def cmd_trace_processor(a: argparse.Namespace) -> int:
    """The pinned Perfetto trace processor on this node (trace_processor.provision): path, or why there is none."""
    emit(trace_processor.provision(download=not a.no_download))
    return 0


def cmd_klog(a: argparse.Namespace) -> int:
    """mark: time stamp (seconds since boot) of the last kernel-log line; with --since, the lines logged after it (line
    counts do not work once the ring buffer is full)."""
    lines, ok = klog.lines()
    stamps = [t for t in (klog.stamp(x) for x in lines) if t is not None]
    res: dict = {"readable": ok, "mark": stamps[-1] if stamps else 0.0}
    if a.since is not None:
        res["lines"] = [x for x in lines if (t := klog.stamp(x)) is not None and t > a.since][-5000:]
    emit(res)
    return 0


def cmd_spm_budget(a: argparse.Namespace) -> int:
    """The per-boot SPM session budget (spm_budget.py): take one session, use it up, or read it."""
    f = str(spm_budget.paths()[0])
    local = spm_budget.container_local()
    if a.action == "take":
        ok, n, cap, err = spm_budget.take(a.note or "profiler tests")
        emit({"ok": ok, "count": n, "max": cap, "file": f, "container_local": local, **({"error": err} if err else {})})
    elif a.action == "exhaust":
        err = spm_budget.exhaust(a.note or "a stuck SPM session was seen")
        emit(
            {
                "ok": False,
                "count": spm_budget.EXHAUSTED,
                "max": spm_budget.limit(),
                "file": f,
                "container_local": local,
                **({"error": err} if err else {}),
            }
        )
    else:
        n, cap = spm_budget.count()
        emit({"ok": n < cap, "count": n, "max": cap, "file": f, "container_local": local})
    return 0


def cmd_exec(a: argparse.Namespace) -> int:
    """Replace this process with the command (after --path-prepend took effect): for node-side driver scripts."""
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    sys.stdout.flush()
    os.execvp(cmd[0], cmd)  # nosec B606 - the driver argv built by the controller
    return 127


def main(argv: list[str]) -> int:
    if sys.version_info < (3, 10):  # noqa: UP036 - the node's system Python can be older than the repository's
        emit({"error": f"profiler_node.py needs Python 3.10 or newer, this is {sys.version.split()[0]}"})
        return 2
    ap = argparse.ArgumentParser(prog="profiler_node.py")
    ap.add_argument("--path-prepend", action="append", default=[], help="directory put first on PATH")
    sub = ap.add_subparsers(dest="sub", required=True)
    r = sub.add_parser("run")
    r.add_argument("--timeout", type=float, required=True)
    r.add_argument("--stall", type=float, help="stop the run after this many seconds without output (a time-out)")
    r.add_argument("--no-core", action="store_true")
    r.add_argument("--stderr-after", action="store_true", help="print the command's stderr after its stdout")
    r.add_argument("--kfd-wait", type=float, default=30.0)
    r.add_argument("--no-kfd-check", action="store_true", help="do not wait for the run's GPU processes to go")
    r.add_argument("--as-root", action="store_true", help="run CMD as root (root or passwordless sudo)")
    r.add_argument("--root-env", default="", help="comma list of variables passed to the root command")
    r.add_argument("--inner-result", action="store_true", help="the last result line CMD printed, as 'inner'")
    r.add_argument("--keep-stragglers", action="store_true", help="leave processes the command left behind running")
    r.add_argument("--log")
    r.add_argument("--scan")
    r.add_argument("--scan-opts")
    r.add_argument("--rm", action="append")
    r.add_argument("--stacks-on-timeout", action="store_true", help="record the live processes' stacks before the kill")
    r.add_argument("cmd", nargs=argparse.REMAINDER)
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser("scan")
    s.add_argument("dir")
    s.add_argument("--scan-opts")
    s.set_defaults(fn=cmd_scan)
    g = sub.add_parser("gpu-procs")
    g.add_argument("--exclude", action="append", type=int)
    g.set_defaults(fn=cmd_gpu_procs)
    sub.add_parser("hw-profile").set_defaults(fn=cmd_hw_profile)
    sub.add_parser("facts").set_defaults(fn=cmd_facts)
    at = sub.add_parser("attach-session")
    at.add_argument("--spec", required=True)
    at.set_defaults(fn=cmd_attach_session)
    sub.add_parser("ptrace-probe").set_defaults(fn=cmd_ptrace_probe)
    sub.add_parser("stacks-selftest").set_defaults(fn=cmd_stacks_selftest)
    tp = sub.add_parser("trace-processor")
    tp.add_argument("--no-download", action="store_true")
    tp.set_defaults(fn=cmd_trace_processor)
    kl = sub.add_parser("klog")
    kl.add_argument("--since", type=float)
    kl.set_defaults(fn=cmd_klog)
    sb = sub.add_parser("spm-budget")
    sb.add_argument("action", choices=["take", "exhaust", "count"])
    sb.add_argument("--note", default="")
    sb.set_defaults(fn=cmd_spm_budget)
    ex = sub.add_parser("exec")
    ex.add_argument("cmd", nargs=argparse.REMAINDER)
    ex.set_defaults(fn=cmd_exec)
    a = ap.parse_args(argv)
    if a.path_prepend:
        os.environ["PATH"] = os.pathsep.join([*a.path_prepend, os.environ.get("PATH", "")])
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
