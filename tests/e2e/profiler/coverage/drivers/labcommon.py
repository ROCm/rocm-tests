# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared node-side code of the feature-coverage drivers (standard library only).

Every driver prints one summary line per configuration it runs; the controller judges those lines. This module holds
what the drivers share: the hardware facts the controller passes (``--hw`` JSON file), the feature gate that skips
configurations this GPU cannot run, the per-boot SPM session budget, the stuck-SPM-session check, output pruning, a
timed run with a process-group kill, and the summary of one rocprofv3 output directory. Root access, process groups,
the kernel log and thread stacks are the shared node_helper implementations (privileged, procs, klog, stacks), found
through ``_node_helper_path``.

SPM budget: repeated SPM sessions can leave a process stuck in the driver until a reboot, so every SPM session is
counted per boot in ``ROCM_TEST_PROFILER_SPM_BUDGET_FILE`` (default ``/tmp/rocm-test-profiler-spm-<boot id>.count``),
under an exclusive lock on ``ROCM_TEST_PROFILER_SPM_BUDGET_LOCK`` (default ``<file>.lock``); after
``ROCM_TEST_PROFILER_SPM_MAX`` (default 12) sessions a configuration that needs SPM is skipped as ``spm_budget``.
"""

from __future__ import annotations

import collections
import contextlib
import csv
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import time

import _node_helper_path
import exit_status
import klog as kernel_log
import privileged
import procs
import spm_budget
import stacks

crash_lines = exit_status.crash_lines  # where a crashed run died (stack frames, glog lines, pool release)

NODE_HELPER = _node_helper_path.HELPER
klog_lines = kernel_log.lines  # (kernel-log lines, readable); drivers use lc.kernel_log for marks and own lines
KFD_PROC = Path("/sys/class/kfd/kfd/proc")
KFD_TOPOLOGY = Path("/sys/class/kfd/kfd/topology/nodes")
SPM_BUDGET = "spm_budget"
# memory-backed scratch for per-run temporary directories (mkdtemp), when the node has it
SHM = "/dev/shm" if os.path.isdir("/dev/shm") else None  # nosec B108
csv.field_size_limit(1 << 30)


def log(msg: str) -> None:
    print(msg, flush=True)


def keep_outputs() -> bool:
    return os.environ.get("ROCM_TEST_PROFILER_KEEP_OUTPUTS") == "1"


def base_env(rocm: str, gpu: str | None = None, llvm: bool = False) -> dict:
    """The base environment of every driver run: ROCm bin first on PATH, ROCm lib first on LD_LIBRARY_PATH (the
    inherited entries stay after it: a CI's Python may find its libpython only there, and rocprofv3 is a Python
    script), no core files, the GPU under test."""
    env = dict(os.environ)
    paths = [f"{rocm}/bin"] + ([f"{rocm}/lib/llvm/bin"] if llvm else [])
    env["PATH"] = os.pathsep.join([*paths, env.get("PATH", "")])
    libs = [f"{rocm}/lib"] + ([f"{rocm}/lib/llvm/lib"] if llvm else [])
    inherited = [x for x in env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if x and x not in libs]
    env["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys([*libs, *inherited]))
    env["HSA_DISABLE_COREDUMP_ON_EXCEPTION"] = "1"
    env["ROCM_PATH"] = rocm
    if gpu is not None:
        env["ROCR_VISIBLE_DEVICES"] = gpu
    for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        env.pop(k, None)
    return env


def with_env(env: dict, assignments: str | list[str] | None) -> dict:
    """env plus ``K=V`` words (as ``env K=V ... <command>`` sets them)."""
    words = assignments.split() if isinstance(assignments, str) else list(assignments or [])
    out = dict(env)
    for w in words:
        k, sep, v = w.partition("=")
        if sep:
            out[k] = v
    return out


shell_rc = procs.shell_rc  # exit status as a shell reports it (a process killed by signal N is 128 + N)


def at(env: dict, cwd: str | Path | None) -> dict:
    """env with PWD set to cwd: some tools (rocprof-sys) resolve relative output paths from PWD, not the working
    directory."""
    return dict(env, PWD=str(Path(cwd).resolve())) if cwd else env


def run(
    argv: list[str],
    *,
    env: dict,
    timeout: float,
    cwd: str | Path | None = None,
    out: str | Path | None = None,
    err: str | Path | None = None,
) -> int:
    """Run argv in its own process group; after *timeout* s the group is killed (rc 137, like ``timeout -s KILL``).
    stdout goes to *out* (and stderr too unless *err* is given); without *out* both are discarded."""
    fo = open(out, "w") if out else subprocess.DEVNULL  # noqa: SIM115 - closed below
    fe = open(err, "w") if err else (subprocess.STDOUT if out else subprocess.DEVNULL)  # noqa: SIM115
    try:
        try:
            p = procs.spawn_group(argv, env=at(env, cwd), cwd=cwd, stdout=fo, stderr=fe)
        except OSError as e:
            if out:
                Path(out).write_text(f"cannot start {argv[0]}: {e}\n")
            return 127
        try:
            return shell_rc(p.wait(timeout=timeout))
        except subprocess.TimeoutExpired:
            kill_group(p.pid)
            p.wait()
            return 137
    finally:
        for f in (fo, fe):
            if hasattr(f, "close"):
                f.close()


def capture(argv: list[str], *, env: dict, timeout: float, cwd: str | Path | None = None) -> tuple[int, str, str]:
    """(rc, stdout, stderr) of argv, run in its own process group with a group kill after *timeout* s (rc 137)."""
    try:
        p = procs.spawn_group(
            argv, env=at(env, cwd), cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace"
        )
    except OSError as e:
        return 127, "", f"cannot start {argv[0]}: {e}"
    try:
        o, e = p.communicate(timeout=timeout)
        return shell_rc(p.returncode), o, e
    except subprocess.TimeoutExpired:
        kill_group(p.pid)
        o, e = p.communicate()
        return 137, o, e


kill_group = procs.kill_group  # SIGKILL a process group (through root access for a group started as root)


def gdb_stacks(pid: int, path: str | Path) -> str:
    """Thread stacks of a hung process into path (node_helper stacks.capture: gdb as root when there is root access);
    returns why there are no frames ('' when there are)."""
    text, why = stacks.capture(pid, timeout=90)
    Path(path).write_text(text + (f"{stacks.NOT_CAPTURED}: {why}\n" if why else ""))
    return why


def rm(*paths: str | Path) -> None:
    for p in paths:
        p = Path(p)
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p, ignore_errors=True)
        else:
            with contextlib.suppress(OSError):
                p.unlink()


def fresh_dir(d: str | Path) -> Path:
    d = Path(d)
    rm(d)
    d.mkdir(parents=True, exist_ok=True)
    return d


def drop_big(d: str | Path, limit_bytes: int, glob: str = "*") -> None:
    """Delete files over *limit_bytes* under d (kept with ROCM_TEST_PROFILER_KEEP_OUTPUTS=1)."""
    if keep_outputs():
        return
    for f in Path(d).rglob(glob):
        with contextlib.suppress(OSError):
            if f.is_file() and f.stat().st_size > limit_bytes:
                f.unlink()


def drop_out(*paths: str | Path) -> None:
    """Remove scratch output (kept with ROCM_TEST_PROFILER_KEEP_OUTPUTS=1)."""
    if not keep_outputs():
        rm(*paths)


# ----------------------------------------------------------------------------------------------- hardware facts


class Hw:
    """Hardware facts of the GPU under test, from the controller's hardware profile (``--hw`` JSON file)."""

    def __init__(self, path: str | None):
        self.d = json.loads(Path(path).read_text()) if path else {}

    def get(self, k: str, default=None):
        return self.d.get(k, default)

    def counter(self, name: str) -> str:
        """The counter, or its family equivalent, or '' when the GPU has neither (resolved by the controller)."""
        return self.d.get("counters", {}).get(name, name)

    @property
    def se_all(self) -> str:
        return self.d.get("se_all") or "0xFFFFFFFF"

    def unsupported(self, words: str) -> str:
        """The first feature that the options and environment in *words* need and the GPU lacks, or ''; an SPM session
        is counted against the boot's budget here (``spm_budget`` when it is used up)."""
        o = f" {words} "
        if " --pc-sampling-beta-enabled " in o:
            m = "stochastic" if "--pc-sampling-method stochastic" in o else "host_trap"
            if m not in self.d.get("pcs_methods", ["host_trap", "stochastic"]):
                return f"pc_sampling_{m}"
        if " --spm " in o or " --spm-beta-enabled " in o:
            if not self.d.get("spm", True):
                return "spm"
            if " --att " in o and not self.d.get("att", True):
                return "thread_trace"
            if " HSA_XNACK=1 " in o and not self.d.get("xnack", True):
                return "xnack"
            return "" if spm_take() else SPM_BUDGET
        if " --att " in o and not self.d.get("att", True):
            return "thread_trace"
        if " HSA_XNACK=1 " in o and not self.d.get("xnack", True):
            return "xnack"
        return ""

    def modes(self, *modes: str) -> list[str]:
        """The modes this GPU can run (drops pcs, spm, att when missing; spm also past the SPM budget)."""
        out = []
        for m in modes:
            if m == "pcs" and "host_trap" not in self.d.get("pcs_methods", ["host_trap"]):
                continue
            if m == "spm":
                if not self.d.get("spm", True):
                    continue
                if not spm_take():
                    print(f"{SPM_BUDGET}: SPM mode left out (SPM session budget of this boot used)", file=sys.stderr)
                    continue
            if m == "att" and not self.d.get("att", True):
                continue
            out.append(m)
        return out


def spm_mode(opts: str) -> bool:
    o = f" {opts} "
    return " --spm " in o or " --spm-beta-enabled " in o


def gpu_nodes() -> list[Path]:
    """KFD topology nodes that are GPUs, in ROCr order."""
    nodes: list[Path] = []
    if not KFD_TOPOLOGY.is_dir():
        return nodes
    for n in sorted((p for p in KFD_TOPOLOGY.iterdir() if p.name.isdigit()), key=lambda p: int(p.name)):
        props = props_of(n)
        if props.get("simd_count", 0) > 0:
            nodes.append(n)
    return nodes


def props_of(node: Path) -> dict:
    d = {}
    with contextlib.suppress(OSError):
        for line in (node / "properties").read_text().splitlines():
            k, _, v = line.partition(" ")
            with contextlib.suppress(ValueError):
                d[k] = int(v)
    return d


def gpu_node(gpu: str) -> Path | None:
    nodes = gpu_nodes()
    i = int(gpu) if gpu.isdigit() else 0
    return nodes[i] if i < len(nodes) else None


def gpu_id(gpu: str) -> str:
    n = gpu_node(gpu)
    try:
        return (n / "gpu_id").read_text().strip() if n else ""
    except OSError:
        return ""


# ----------------------------------------------------------------------------------------------- idle check
# Numbers that include other processes (device counting counts every process on the GPU; driver-side counts, the kernel
# log and /proc/interrupts are node-wide; a process start or exit preempts other processes' queues) are taken only while
# the driver runs no GPU process of its own: every KFD process present then is someone else's. On Linux 6.17 and later a
# GPU process can be missing from /sys/class/kfd/kfd/proc, so processes holding /dev/kfd open are added from /proc/*/fd
# (other users' processes through sudo -n); when that scan cannot cover every process the line says verified=no.
# ROCM_TEST_PROFILER_IGNORE_GPU_PROCS: process names the check ignores (default gpuagent, a site monitoring agent).


def _ignored(comm: str) -> bool:
    names = (os.environ.get("ROCM_TEST_PROFILER_IGNORE_GPU_PROCS") or "gpuagent").replace(",", " ").split()
    return comm in names


def _comm(pid: str) -> str:
    return read(f"/proc/{pid}/comm").strip()


def _new_kernel() -> bool:
    m = re.match(r"(\d+)\.(\d+)", os.uname().release)
    return bool(m) and (int(m.group(1)), int(m.group(2))) >= (6, 17)


def _fd_mode() -> str:
    if procs.in_child_pidns():
        return "none"
    return {"root": "all", "sudo": "sudo"}.get(privileged.root_access(), "own")


def _kfd_others(gid: str) -> list[str]:
    out = []
    for p in sorted(KFD_PROC.iterdir(), key=lambda x: x.name) if KFD_PROC.is_dir() else []:
        c = _comm(p.name)
        if _ignored(c):
            continue
        if gid and gid not in {read(q).strip() for q in p.glob("queues/*/gpuid")}:
            continue
        out.append(f"{p.name}:{c or '?'}")
    return out


def _fd_only(mode: str) -> list[str]:
    if mode == "none":
        return []
    script = 'for f in /proc/[0-9]*/fd/*; do [ "$(readlink $f)" = /dev/kfd ] && echo $f; done 2>/dev/null'
    argv = ["sh", "-c", script]
    r = privileged.run_as_root(argv) if mode == "sudo" else subprocess.run(argv, capture_output=True, text=True)
    pids = sorted({x.split("/")[2] for x in r.stdout.split() if x.count("/") >= 3})
    out = []
    for p in pids:
        if (KFD_PROC / p).exists() or str(os.getpid()) == p:
            continue
        c = _comm(p)
        if not _ignored(c):
            out.append(f"{p}:{c or '?'}(kfd_fd_no_sysfs_entry)")
    return out


_FD_MODE: list[str] = []


def idle_check(label: str, gpu: str | None = None) -> None:
    """Wait up to 10 s for other KFD processes (on the GPU when given) to go, then print
    'idle_check <label> scope=node|gpuN foreign=[pid:comm ...] fd_scan=<mode> verified=yes|no(..)'."""
    if not _FD_MODE:
        _FD_MODE.append(_fd_mode())
    mode = _FD_MODE[0]
    gid = gpu_id(gpu) if gpu is not None else ""
    left: list[str] = []
    for _ in range(20):
        left = _kfd_others(gid) or _fd_only(mode)
        if not left:
            break
        time.sleep(0.5)
    ver = "yes" if mode in ("all", "sudo") or not _new_kernel() else f"no(kernel>=6.17,fd_scan={mode})"
    scope = f"gpu{gpu}" if gid else "node"
    log(f"idle_check {label} scope={scope} foreign=[{' '.join(left)}] fd_scan={mode} verified={ver}")


sudo_ok = privileged.sudo_n_ok  # root, or passwordless sudo (a missing sudo binary counts as none)


def kfd_proc_unavailable() -> str:
    """Why KFD's per-process sysfs cannot be read for the processes started here ('' when it can)."""
    if procs.in_child_pidns():
        return (
            "needs the host pid namespace: KFD sysfs names processes by their host pid, which this pid namespace "
            "does not see (run on the host or in a container started with --pid host)"
        )
    return "" if KFD_PROC.is_dir() else f"{KFD_PROC} not present"


def sudo_prefix() -> list[str]:
    """Prefix that runs a command as root ([] as root, else sudo -n); use after sudo_ok(). Commands that need variables
    use privileged.as_root(argv, env) instead (only the named variables reach the root process)."""
    return [] if privileged.root_access() == "root" else [privileged.sudo_path() or "sudo", "-n"]


# ----------------------------------------------------------------------------------------------- SPM budget


def spm_take() -> bool:
    """Count one SPM session against the boot's budget (the node helper's spm_budget, shared by every SPM case); False
    when the budget is used up."""
    return spm_budget.take("profiler feature-coverage tests")[0]


def spm_exhaust() -> None:
    spm_budget.exhaust()


def spm_after() -> None:
    """After an SPM run: a KFD process left as a zombie or in D state for 15 s is a stuck SPM session (no more SPM
    sessions on this boot)."""
    if procs.in_child_pidns():
        log("spm_after unverified(child_pid_namespace:states_of_KFD_processes_not_readable)")
        return
    left: list[str] = []
    for _ in range(30):
        left = []
        for p in KFD_PROC.iterdir() if KFD_PROC.is_dir() else []:
            st = proc_state(p.name)
            if st in ("Z", "D"):
                left.append(f"{p.name}:{st}")
        if not left:
            return
        time.sleep(0.5)
    log(f"spm_leftover pids=[{' '.join(left)}] (stuck SPM session: no more SPM sessions on this boot)")
    spm_exhaust()


def proc_state(pid: str) -> str:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("State:"):
                return line.split()[1]
    except OSError:
        pass
    return ""


# ----------------------------------------------------------------------------------------------- output summaries


def feat_summary(out: str | Path, log_path: str | Path) -> str:
    """'files[...] kernels[...] errors=N [first=...] done=True|False' of one rocprofv3 output directory of feat_app.
    kernels[] holds feat_app's k_* kernels and, under --kernel-rename, the phase_* names its ROCTx ranges give them
    (CSV kernel trace, counter dispatches); a database adds renamed=<phase>:<n>/... from the kernels' region."""
    out, log_path = Path(out), Path(log_path)
    parts: list[str] = []
    kern: collections.Counter = collections.Counter()
    files = sorted(out.rglob("*")) if out.is_dir() else []
    for f in files:
        if not f.is_file():
            continue
        name = re.sub(r"^.*?run_", "", f.name)
        if f.suffix == ".csv":
            with open(f, newline="", errors="replace") as fh:
                rows = list(csv.DictReader(fh))
            parts.append(f"{name}:{len(rows)}")
            if name.endswith("kernel_trace.csv"):
                for r in rows:
                    k = r.get("Kernel_Name", "") or ""
                    kern[re.sub(r"\(.*", "", k).replace("void ", "")] += 1
            if name.endswith("counter_collection.csv"):
                ids = {r.get("Dispatch_Id") for r in rows}
                parts[-1] += f"(dispatches={len(ids)})"
                renamed = {(r.get("Dispatch_Id"), r.get("Kernel_Name") or "") for r in rows}
                for _, k in renamed:
                    if k.startswith("phase_"):
                        kern[k] += 1
        elif f.suffix == ".db":
            parts.append(f"{name}:" + _db_summary(f, kern))
        else:
            parts.append(f"{name}:{-(-f.stat().st_size // 1024)}KB")
    text = log_path.read_text(errors="replace") if log_path.exists() else ""
    errs = [
        line
        for line in text.splitlines()
        if (
            re.match(r"^[EF]\d{4} ", line)
            or "Traceback" in line
            or ("error" in line.lower() and "rocprof" in line.lower())
        )
        and "Opened result file" not in line
    ]
    kstr = " ".join(f"{k}={v}" for k, v in sorted(kern.items()) if k.startswith(("k_", "phase_")) or "copyBuffer" in k)
    first = " first=" + errs[0][:160] if errs else ""
    return f"files[{' '.join(parts)}] kernels[{kstr}] errors={len(errs)}{first} done={'DONE' in text}"


def _db_summary(f: Path, kern: collections.Counter) -> str:
    try:
        db = sqlite3.connect(f)
    except sqlite3.Error:
        return "db_error"
    n: dict = {}
    try:
        for view in ("memory_copies", "memory_allocations", "scratch_memory", "graph_launches", "hip_events"):
            with contextlib.suppress(sqlite3.Error):
                n[view] = db.execute(f"select count(*) from {view}").fetchone()[0]  # nosec B608 - fixed names
        try:
            for nm, c in db.execute("select name, count(*) from kernels group by name"):
                kern[re.sub(r"\(.*", "", nm or "").replace("void ", "")] += c
            cats = db.execute("select category, count(*) from regions group by category").fetchall()
            n["regions"] = "/".join(f"{c}:{k}" for c, k in cats)
        except sqlite3.Error:
            pass
        with contextlib.suppress(sqlite3.Error):  # --kernel-rename: the ROCTx range a kernel ran in
            ph = db.execute("select region, count(*) from kernels where region like 'phase_%' group by region")
            got = sorted(ph.fetchall())
            if got:
                n["renamed"] = "/".join(f"{r}:{c}" for r, c in got)
        for tbl in ("rocpd_pmc_event", "rocpd_sample", "pc_samples"):
            with contextlib.suppress(sqlite3.Error):
                n[tbl] = db.execute(f"select count(*) from {tbl}").fetchone()[0]  # nosec B608 - fixed names
    except sqlite3.Error:
        return "db_error"
    finally:
        db.close()
    return ",".join(f"{k}={v}" for k, v in n.items())


def find_first(d: str | Path, pattern: str) -> Path | None:
    hits = sorted(Path(d).rglob(pattern)) if Path(d).is_dir() else []
    return hits[0] if hits else None


def csv_rows(f: Path | None) -> list[dict]:
    if not f or not f.is_file():
        return []
    with open(f, newline="", errors="replace") as fh:
        return list(csv.DictReader(fh))


def count_lines(text: str, pattern: str) -> int:
    rx = re.compile(pattern)
    return sum(1 for line in text.splitlines() if rx.search(line))


def read(path: str | Path) -> str:
    try:
        return Path(path).read_text(errors="replace")
    except OSError:
        return ""


def wall_since(t0: float, nd: int = 2) -> float:
    return round(time.time() - t0, nd)


def which(name: str, env: dict | None = None) -> str:
    return shutil.which(name, path=(env or os.environ).get("PATH")) or ""


def sys_python() -> str:
    return sys.executable or "python3"


def spawn(argv: list[str], env: dict, log_path: str | Path, **kw) -> subprocess.Popen:
    """argv started in the background with stdout and stderr to log_path."""
    with open(log_path, "w") as lf:
        env = at(env, kw.get("cwd"))
        return subprocess.Popen(argv, env=env, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **kw)


def visible_gpu_count() -> int:
    """GPUs this process may use: the ROCR_VISIBLE_DEVICES list the test framework set, else every GPU of the node."""
    v = [x for x in os.environ.get("ROCR_VISIBLE_DEVICES", "").split(",") if x.strip()]
    return len(v) if v else len(gpu_nodes())
