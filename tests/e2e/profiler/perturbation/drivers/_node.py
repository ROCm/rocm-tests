# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared node-side pieces of the perturbation and stability drivers (standard library only, Python 3.10+).

A driver is started by the case through the area's run wrapper (own session, group kill on timeout, KFD wait) with one
JSON argument (the spec). It starts its own commands in their own sessions, writes their consoles into the work
directory, prints progress lines (so the case's no-output watcher sees it working) and ends with one line
``PERTURBATION_RESULT <json>`` holding the raw measurements; the case module applies the oracle.

Process groups and trees, root access, the kernel log and thread stacks come from the shared node_helper modules
(procs, privileged, klog, stacks); this module keeps the drivers' call names on top of them.
"""

from __future__ import annotations

import atexit
import collections
import contextlib
import csv
import glob
import json
import os
from pathlib import Path
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _node_helper_path  # puts the node_helper directory on sys.path
import klog as kernel_log
import privileged
import procs
import stacks as node_stacks
import trace_records

NODE_HELPER = _node_helper_path.HELPER

csv.field_size_limit(1 << 30)
RESULT_MARK = "PERTURBATION_RESULT "
KFD_PROC = Path("/sys/class/kfd/kfd/proc")
KFD_TOPOLOGY = Path("/sys/class/kfd/kfd/topology/nodes")
KEEP = os.environ.get("ROCM_TEST_PROFILER_KEEP_OUTPUTS") == "1"
_started: list[subprocess.Popen] = []


# ---------------------------------------------------------------- spec, output


def spec() -> dict:
    return json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}


def log(msg: str) -> None:
    sys.stdout.write(f"[driver] {msg}\n")
    sys.stdout.flush()


def emit(result: dict) -> None:
    sys.stdout.write("\n" + RESULT_MARK + json.dumps(result, sort_keys=True, default=str) + "\n")
    sys.stdout.flush()


def median(values):
    v = [float(x) for x in values if x is not None]
    return statistics.median(v) if v else None


stat_median = median


def drop(*paths) -> None:
    """Remove outputs a check has read (kept with ROCM_TEST_PROFILER_KEEP_OUTPUTS=1)."""
    if KEEP:
        return
    for p in paths:
        p = Path(p)
        if p.is_dir() and not p.is_symlink():
            for d in [p, *p.rglob("*")]:
                if d.is_dir():
                    with contextlib.suppress(OSError):
                        d.chmod(0o755)
            shutil.rmtree(p, ignore_errors=True)
        elif p.exists() or p.is_symlink():
            with contextlib.suppress(OSError):
                p.unlink()


def read(path) -> str:
    try:
        return Path(path).read_text(errors="replace")
    except OSError:
        return ""


def first_line(path, pattern: str) -> str:
    rx = re.compile(pattern)
    for line in read(path).splitlines():
        if rx.search(line):
            return line
    return ""


def field(line: str, key: str) -> str:
    m = re.search(rf"(?:^|\s){re.escape(key)}=(\S+)", line or "")
    return m.group(1) if m else ""


def hipfail(path) -> str:
    """The test program's first HIPFAIL line (a HIP call or launch failed: its kernels did not all run)."""
    return first_line(path, r"^HIPFAIL").strip()


def opt_app_check(log_path, label: str, program: str = "", args=()) -> dict:
    """{} when the opt_app console has no HIPFAIL line. Otherwise, for a profiled run (args given) the same opt_app run
    is repeated without a profiler (noprof_rc); for an unprofiled run (no args) only the line is returned."""
    h = hipfail(log_path)
    if not h:
        return {}
    if not args:
        return {"label": label, "hipfail": h, "unprofiled": True}
    rc = run([program, *args], f"{os.path.dirname(str(log_path))}/{label}_noprof.log", 600)
    return {"label": label, "hipfail": h, "noprof_rc": rc}


# ---------------------------------------------------------------- processes


def _kill_group(p: subprocess.Popen, sig=signal.SIGKILL) -> None:
    """Signal the group p leads (through root access for a group of another user, a command started as root)."""
    procs.kill_group(p.pid, sig)


def kill_all() -> None:
    for p in _started:
        if p.poll() is None:
            _kill_group(p)
    for p in _started:
        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
            p.wait(timeout=30)


def _on_signal(signum, _frame) -> None:
    kill_all()
    os._exit(128 + signum)


atexit.register(kill_all)
for _s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
    signal.signal(_s, _on_signal)


def env_with(extra=None, unset=()) -> dict:
    e = dict(os.environ)
    for k in unset:
        e.pop(k, None)
    e.update({k: str(v) for k, v in (extra or {}).items()})
    return e


def start(cmd, log_path, *, env=None, unset=(), cwd=None, append=False) -> subprocess.Popen:
    """cmd in its own session with stdout+stderr into log_path; killed with its group when the driver ends."""
    fh = open(log_path, "ab" if append else "wb")  # noqa: SIM115 - handed to the child
    try:
        p = procs.spawn_group(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env_with(env, unset), cwd=cwd)
    finally:
        fh.close()
    _started.append(p)
    return p


def track(p: subprocess.Popen | None) -> None:
    """Kill p's group too when the driver ends (a process started by another helper, e.g. vllm_server)."""
    if p is not None:
        _started.append(p)


def wait(p: subprocess.Popen, timeout: float) -> int:
    """Exit code (shell style: 128+N for a signal); 124 after killing the group at the deadline."""
    try:
        rc = p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_group(p)
        with contextlib.suppress(subprocess.TimeoutExpired):
            p.wait(timeout=60)
        return 124
    _kill_group(p)  # what the command left behind in its group
    return procs.shell_rc(rc)


def run(cmd, log_path, timeout: float, **kw) -> int:
    return wait(start(cmd, log_path, **kw), timeout)


def run_tail(cmd, log_path, timeout: float, pattern: str, heartbeat: float = 600.0, **kw) -> int:
    """run() that echoes new log lines matching pattern while it waits (and a heartbeat line), so a long command does
    not look stalled to the case's no-output watcher."""
    p = start(cmd, log_path, **kw)
    rx, seen, t0, beat = re.compile(pattern), 0, time.monotonic(), time.monotonic()
    while p.poll() is None and time.monotonic() - t0 < timeout:
        time.sleep(10)
        lines = read(log_path).splitlines()
        for x in lines[seen:]:
            if rx.search(x):
                log(x[:300])
        seen = len(lines)
        if time.monotonic() - beat >= heartbeat:
            beat = time.monotonic()
            log(f"still running after {round(beat - t0)} s")
    return wait(p, max(1.0, timeout - (time.monotonic() - t0)))


def wait_for(path, pattern: str, limit: float, proc=None, count: int = 1) -> bool:
    """True once `pattern` occurs `count` times in the file (False at the limit or when proc ended first)."""
    rx = re.compile(pattern, re.M)
    end = time.monotonic() + limit
    while time.monotonic() < end:
        if len(rx.findall(read(path))) >= count:
            return True
        if proc is not None and proc.poll() is not None:
            return len(rx.findall(read(path))) >= count
        time.sleep(0.1)
    return False


def children(pid: int):
    """Live child processes of pid."""
    out = []
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            st = procs.stat(int(d.name))
            if st and st.ppid == pid and st.state != "Z":
                out.append(int(d.name))
    return sorted(out)


def descendants(pid: int):
    """pid and the processes of its tree (its session, children of members), node_helper procs.ProcessTree."""
    return sorted(procs.ProcessTree(pid).refresh() | {pid})


alive = procs.alive


def signal_pid(pid: int, sig) -> None:
    """Signal one process; one of another user (started as root) through root access."""
    try:
        os.kill(pid, sig)
    except PermissionError:
        privileged.signal_as_root([pid], sig)
    except ProcessLookupError:
        pass


def stack_prefix(log_path) -> str:
    s = str(log_path)
    return s[:-4] if s.endswith(".log") else s


def gdb_stacks(pids, log_path) -> list[dict]:
    """Thread stacks of each pid into <log without .log>.pid<pid>.stack.txt (node_helper stacks.record: gdb as root,
    else through sudo -n, else as this user; a record's note says why it has no frames)."""
    return [node_stacks.record(v, stack_prefix(log_path), child=False) for v in pids if alive(v)]


def run_watch(cmd, log_path, stall: float, limit: float, *, env=None, unset=(), stacks=False):
    """(rc, hung): cmd killed when its log stops growing for `stall` s (hung) or after `limit` s (rc 124); with
    `stacks`, the live processes' thread stacks are recorded first (node_helper procs.run_bounded)."""
    r = procs.run_bounded(
        [str(c) for c in cmd],
        env=env_with(env, unset),
        log_path=log_path,
        timeout=limit,
        stall=stall,
        stacks_on_timeout=stacks,
        header=False,
    )
    return r["rc"], bool(r["hung"])


# ---------------------------------------------------------------- privilege


sudo_ok = privileged.sudo_n_ok

ROOT_KEEP = ("PATH", "LD_LIBRARY_PATH", "ROCM_PATH", "HSA_DISABLE_COREDUMP_ON_EXCEPTION", "ROCR_VISIBLE_DEVICES")


def as_root(cmd, extra_env=None):
    """(argv, None): cmd as root with only the named variables (node_helper privileged.as_root: root, else sudo -n):
    PATH, LD_LIBRARY_PATH (sudo's secure_path drops the ROCm bin directory and sudoers may set another library path),
    ROCM_PATH, the GPU selection and the extra ones. A bare program name is resolved to its absolute path first, so
    root runs the program the test chose. Raises privileged.NoRootAccessError without root access."""
    keep = {k: os.environ[k] for k in (*ROOT_KEEP, "DEBUG_CLR_AQL_DEV_QUEUE") if k in os.environ}
    keep.update({k: str(v) for k, v in (extra_env or {}).items()})
    argv = [str(c) for c in cmd]
    if argv and "/" not in argv[0]:
        argv[0] = shutil.which(argv[0], path=keep.get("PATH")) or argv[0]
    return privileged.as_root(argv, keep), None


def chown_back(*paths) -> None:
    """Give files a root run wrote back to this user."""
    if os.geteuid() != 0:
        for p in paths:
            privileged.run_as_root(["chown", "-R", f"{os.getuid()}:{os.getgid()}", str(p)], timeout=120)


# ---------------------------------------------------------------- GPUs, KFD, kernel log


def visible() -> list:
    return [x for x in os.environ.get("ROCR_VISIBLE_DEVICES", "0").split(",") if x.strip()]


def _props(node: Path) -> dict:
    out = {}
    for line in read(node / "properties").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].lstrip("-").isdigit():
            out[parts[0]] = int(parts[1])
    return out


def gpu_nodes():
    if not KFD_TOPOLOGY.exists():
        return []
    nodes = sorted((p for p in KFD_TOPOLOGY.iterdir() if p.name.isdigit()), key=lambda p: int(p.name))
    return [(n, _props(n)) for n in nodes if _props(n).get("simd_count", 0) > 0]


def gpu_bdf(index) -> str:
    """PCI address dddd:bb:dd.f of the GPU with this ROCr index (KFD nodes with SIMDs, by node number)."""
    nodes = gpu_nodes()
    i = int(index)
    if i >= len(nodes):
        return ""
    p = nodes[i][1]
    loc, dom = p.get("location_id", 0), p.get("domain", 0)
    return f"{dom:04x}:{loc >> 8:02x}:{(loc >> 3) & 31:02x}.{loc & 7:x}"


def kfd_gpu_id(index) -> str:
    nodes = gpu_nodes()
    i = int(index)
    return read(nodes[i][0] / "gpu_id").strip() if i < len(nodes) else ""


def queue_load(index) -> dict:
    """{'queues': user-mode compute queues on this GPU (all KFD processes, /sys/class/kfd/kfd/proc/*/queues/*: gpuid,
    type not SDMA), 'hqds': the GPU's hardware compute queues (num_cp_queues)}; values None when unreadable."""
    nodes = gpu_nodes()
    i = int(index)
    hqds = nodes[i][1].get("num_cp_queues") if i < len(nodes) else None
    gid = kfd_gpu_id(index)
    queues = None
    if gid and KFD_PROC.exists():
        queues = sum(
            1
            for q in KFD_PROC.glob("*/queues/*")
            if read(q / "gpuid").strip() == gid and "sdma" not in read(q / "type").lower()
        )
    return {"queues": queues, "hqds": hqds}


def mqd_priorities(pid: int, save_path) -> str:
    """'queues=N priorities=a:b/... raised=M' of pid's queues in KFD debugfs mqds (read as root; pid's lines saved to
    save_path): cp_hqd_pipe_priority and cp_hqd_queue_priority are dwords 133 and 134 of the gfx9 struct v9_mqd, and a
    pipe priority of 2 (KFD's high) counts as raised. 'unreadable' when mqds cannot be read."""
    r = privileged.run_as_root(["cat", "/sys/kernel/debug/kfd/mqds"], timeout=120)
    text = r.stdout
    if r.returncode != 0 or not text.strip():
        return "unreadable"
    q, words, cur = -1, {}, False
    lines = []
    for line in text.splitlines():
        if line.startswith("Process "):
            cur = line.split()[1:2] == [str(pid)]
        if not cur:
            continue
        lines.append(line)
        if "queue on device" in line:
            q += 1
        m = re.match(r"\s+([0-9a-f]{8}): (.*)", line)
        if m and q >= 0:
            base = int(m.group(1), 16) // 4
            for i, word in enumerate(m.group(2).split()):
                words[(q, base + i)] = int(word, 16)
    with open(save_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    pr = sorted((words.get((k, 133), -1), words.get((k, 134), -1)) for k in range(q + 1))
    return f"queues={q + 1} priorities={'/'.join(f'{a}:{b}' for a, b in pr)} raised={sum(1 for a, _ in pr if a >= 2)}"


def kfd_sysfs_pids():
    return sorted(procs.kfd_sysfs_pids())


in_child_pidns = procs.in_child_pidns


def kfd_fd_holders() -> set:
    """Pids of this pid namespace with /dev/kfd open (other users' processes through sudo -n when possible)."""
    pids, denied = set(), []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            if any(os.readlink(d / "fd" / fd) == "/dev/kfd" for fd in os.listdir(d / "fd")):
                pids.add(int(d.name))
        except PermissionError:
            denied.append(d.name)
        except OSError:
            pass
    if denied and os.geteuid() != 0 and sudo_ok():
        r = privileged.run_as_root(
            ["find", *[f"/proc/{p}/fd" for p in denied], "-maxdepth", "1", "-lname", "/dev/kfd"], timeout=120
        )
        pids |= {int(m.group(1)) for m in re.finditer(r"/(\d+)/fd/[^/\n]+$", r.stdout, re.M)}
    return pids


def gpu_procs_on(index, exclude=()) -> list:
    """KFD processes with device memory or a queue on this GPU (all KFD processes when its gpu_id is unknown)."""
    gid = kfd_gpu_id(index)
    skip = {int(x) for x in exclude} | {os.getpid()}
    out = []
    for pid in kfd_sysfs_pids():
        if pid in skip:
            continue
        d = KFD_PROC / str(pid)
        if not gid:
            out.append(pid)
            continue
        try:
            vram = int(read(d / f"vram_{gid}").strip() or 0)
        except ValueError:
            vram = 0
        queues = {read(q).strip() for q in d.glob("queues/*/gpuid")}
        if vram > 0 or gid in queues:
            out.append(pid)
    return out


def wait_idle_gpu(index, limit: float = 30.0, exclude=()) -> list:
    end = time.monotonic() + limit
    while True:
        left = gpu_procs_on(index, exclude)
        if not left or time.monotonic() >= end:
            return left
        time.sleep(1)


def _klog():
    return kernel_log.lines()[0]


KLOG_TS = kernel_log.TS
GPU_FAULT_WORDS = re.compile(r"\b(faults?|hang|hung|time ?out|timed out|reset(ting)?|hws|wedged)\b", re.I)
BDF_RE = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")


def klog_readable() -> bool:
    return bool(_klog())


def kmark() -> float:
    return kernel_log.mark() or 0.0


def ksince(mark: float):
    return kernel_log.since(mark, limit=1 << 30) or []


def new_gpu_faults(mark: float, bdf: str) -> int:
    """Fault, hang, timeout and reset lines about amdgpu/KFD logged after mark, except lines naming another GPU."""
    n = 0
    for x in ksince(mark):
        if not re.search(r"amdgpu|kfd", x, re.I) or not GPU_FAULT_WORDS.search(x):
            continue
        if bdf and BDF_RE.search(x) and bdf not in x:
            continue
        n += 1
    return n


# ---------------------------------------------------------------- rocprofv3 output


def window_records(d, t0: int, t1: int) -> dict:
    """Kernel and API records (rocpd) under d that start inside [t0, t1] (node helper trace_records.window)."""
    return trace_records.window(d, t0, t1)


def records(d) -> dict:
    """Record counts per output format found under d (csv, rocpd; node helper trace_records): kernel, copy,
    counter_rows, counter_dispatches, pc_sample, marker, api (HIP, HSA and RCCL API calls); 'unreadable' counts files
    (or queries) that could not be read."""
    return trace_records.records(d, formats=("csv", "rocpd"))


def counter(d, name: str, kernel: str) -> dict:
    """Summary of one counter's per-dispatch values in counter_collection.csv files under d."""
    vals, bad = trace_records.counter_values(d, name, kernel)
    if not vals:
        return {"n": 0, "unparsable": bad} if bad else {"n": 0}
    cnt = collections.Counter(vals)
    mode, mode_n = cnt.most_common(1)[0]
    res = {
        "n": len(vals),
        "distinct": len(cnt),
        "mode": mode,
        "mode_n": mode_n,
        "off_mode": len(vals) - mode_n,
        "min": min(vals),
        "max": max(vals),
    }
    if bad:
        res["unparsable"] = bad
    return res


def per_dispatch(d, names, kernel: str = "") -> dict:
    """{(file, dispatch id): {counter: value}} of the named counters in counter_collection.csv files under d."""
    return trace_records.per_dispatch(d, names, kernel)


def by_pid(d, kernels) -> dict:
    """{pid: {kernel substring: count}} from kernel_trace.csv files under d (one per process)."""
    return trace_records.by_pid(d, kernels)


def ranks_with_kernels(d) -> int:
    return sum(1 for v in by_pid(d, [""]).values() if sum(v.values()) > 0)


# ---------------------------------------------------------------- hung-process stacks

LOCK_FRAME = re.compile(r"pthread_mutex_lock|__lll_lock_wait|lll_mutex_lock|Monitor::(lock|finishLock)")
HIP_FRAME = re.compile(r"libamdhip64|\b(amd|hip)::")
WAIT_FRAME = re.compile(r"syscall|futex|poll|ioctl|__GI_|lll_|pthread_|clock_nanosleep|hsaKmtWait|hsakmt_ioctl|Wait")


def _threads(text):
    out = []
    for line in text.splitlines():
        if line.startswith("Thread "):
            out.append((line, []))
        elif out and re.match(r"#\d+\s", line):
            out[-1][1].append(line)
    return out


def hang_stacks(log_path) -> dict:
    """Class of the thread stacks recorded for a hung run (run_watch with stacks, files <log without .log>.*.stack.txt):
    'async_callback_deadlock' (a ROCr AsyncEventsLoop thread blocked on a lock inside HIP while another thread waits in
    hipStreamCreate), 'other_stack', or 'no_stack' (with why the stacks were not captured)."""
    files = sorted(glob.glob(glob.escape(stack_prefix(log_path)) + ".*.stack.txt"))
    threads = []
    for f in files:
        threads += _threads(read(f))
    threads = [t for t in threads if t[1]]
    if not threads:
        notes = sorted(
            {x.split(": ", 1)[1] for f in files for x in read(f).splitlines() if x.startswith(node_stacks.NOT_CAPTURED)}
        )
        why = "; ".join(notes) or "no process of the run was alive"
        return {"class": "no_stack", "threads": 0, "files": len(files), "detail": f"no thread stacks ({why})"}
    callback_blocked = create_waiting = False
    for _, frames in threads:
        loop = next((i for i, f in enumerate(frames) if "AsyncEventsLoop" in f), None)
        if loop is not None:
            lock = next((i for i, f in enumerate(frames[:loop]) if LOCK_FRAME.search(f)), None)
            if lock is not None and any(HIP_FRAME.search(f) for f in frames[lock + 1 : loop]):
                callback_blocked = True
        if any("hipStreamCreate" in f for f in frames):
            create_waiting = True
    if callback_blocked and create_waiting:
        return {
            "class": "async_callback_deadlock",
            "threads": len(threads),
            "files": len(files),
            "detail": "AsyncEventsLoop_blocked_on_a_HIP_lock+hipStreamCreate_waiting",
        }
    top = "?"
    for f in threads[-1][1]:
        m = re.match(r"#\d+\s+(?:0x[0-9a-f]+ in )?(\S+)", f)
        if m and not WAIT_FRAME.search(m.group(1)):
            top = m.group(1)
            break
    return {
        "class": "other_stack",
        "threads": len(threads),
        "files": len(files),
        "detail": f"async_callback_blocked={int(callback_blocked)},hipStreamCreate={int(create_waiting)},"
        f"main_in={top[:60]}",
    }
