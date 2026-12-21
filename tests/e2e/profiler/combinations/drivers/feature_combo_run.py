#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Node-side runner: one rocprofv3 feature combination of rocprofv3_features.py, every feature's output checked.

  feature_combo_run.py <combo id> <spec json>     MX1..MX18, S1..S8, RF, UC1..UC9
  feature_combo_run.py --list

Per combination:
  1. the workload runs once without the profiler (control: it must pass its own checks; wall time and CPU time are the
     cost baseline), then under rocprofv3 with the combination's options (argument values from ARG below);
  2. every requested output format is read (CSV, JSON, rocpd, Perfetto with the trace processor, OTF2 files) and every
     feature is checked against the workload's known counts: kernel dispatches per kernel, copies, ROCTx ranges, HIP
     graph launches and events, allocations, library API calls (RCCL, hipFILE, rocDecode, rocJPEG, rocSHMEM, OMPT,
     Kokkos), KFD page faults, counters per selected dispatch with exact SQ_WAVES from the grid, thread-trace dispatches
     per kernel filter and iteration range, PC samples, SPM samples, summaries, naming, agent numbering, MPI rank files,
     attach records;
  3. system-side statistics are taken around the profiled run: the KFD per-process sysfs of the workload (queues,
     evicted_ms, page faults and migrations, VRAM), GPU busy percent and VRAM used on the GPUs in use, amdgpu interrupt
     counts, KFD processes left behind, kernel-log GPU faults and resets, CPU time and peak RSS of the process tree.
A check that fails because of a known defect is tagged with the key of that defect (the controller's known-defect
table); the result lists every check. RF runs every refused pair of CONSTRAINTS with a program that never opens the
GPU: each must exit non-zero with a message and without an abort, before the program starts.

The spec (JSON, from the controller-side case): out (work directory), rocprofv3, rocm (ROCm root), programs ({name:
node path} of the built test programs), skipped ({name: why the build left it out}), hw (hardware profile of the GPU
under test: gfx, wave_size, pcs_methods, pcs_busy, spm, att, avail_ok), restored_counter (the GPU's restored-wave
counter or ''), gpus (node-order GPUs the test acquired), test (case id), risky_allowed, keep_outputs, and optional
python (PyTorch interpreter), lammps (Kokkos HIP lmp), mpirun (MX8), rocshmem_mpirun (MX12: an Open MPI with the vader
BTL), traced (Perfetto tracing service), trace_processor, seed (GPU order for combo_mgpu).
ROCR_VISIBLE_DEVICES (first entry) is the GPU under test. The last line printed is ``COMBO_RESULT <json>``: status
(PASS, FAIL, INCONCLUSIVE, UNSUPPORTED, BLOCKED, INFRA_ERROR), reason, evidence, checks [name, ok, detail, known key],
unchecked [name, why], unverified [name, why] (a check that could not be made where the node hides its input, as
the kernel log in a container: shown, not counted), reported (observations that are not judged).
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
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _node_helper_path  # noqa: E402 - puts the node_helper directory on sys.path
from exit_status import crash_lines  # noqa: E402
import gpu_plan  # noqa: E402
import klog as kernel_log  # noqa: E402
import period_check  # noqa: E402
import privileged  # noqa: E402
import procs  # noqa: E402
import profiler_node  # noqa: E402
from refusal import refusal_outcome  # noqa: E402
import rocprofv3_features as cat  # noqa: E402
import trace_query  # noqa: E402

NODE_HELPER = _node_helper_path.HELPER

csv.field_size_limit(1 << 30)
RESULT_MARKER = "COMBO_RESULT "
FAULT_RE = re.compile(r"\b(faults?|hang|hung|time ?out|timed out|reset(ting)?|hws|wedged|ras|poison)\b", re.I)
SPEC: dict = {}
REPORTED: list = []  # observations reported, not judged
OUT = Path("/tmp/profiler_feature_combo")  # nosec B108 - default only; the spec names the work directory
RPV3 = "rocprofv3"
TEST = "feature_combo"
ROCM = Path("/opt/rocm")


def configure(spec):
    """Set the module state from the controller's spec (see the module docstring)."""
    global OUT, RPV3, TEST, ROCM
    SPEC.clear()
    SPEC.update(spec)
    OUT = Path(spec.get("out") or OUT)
    ROCM = Path(spec.get("rocm") or ROCM)
    RPV3 = spec.get("rocprofv3") or str(ROCM / "bin" / "rocprofv3")
    TEST = spec.get("test") or TEST
    if spec.get("trace_processor"):
        trace_query.TRACE_PROCESSOR = spec["trace_processor"]


def csv_rows(path, newline=None):
    """Every row of a CSV file as a dict."""
    with open(path, newline=newline) as fh:
        return list(csv.DictReader(fh))


def hw():
    """Hardware profile of the GPU under test (built by the controller)."""
    return SPEC.get("hw") or {}


def program(name):
    """Node path of a built test program, or None."""
    p = (SPEC.get("programs") or {}).get(name)
    return Path(p) if p and Path(p).exists() else None


def missing_program(name):
    """Why a program is not there: left out by the build for a missing library (UNSUPPORTED) or not built (INFRA)."""
    why = (SPEC.get("skipped") or {}).get(name)
    if why:
        return f"{name}_not_in_this_ROCm_tree({re.sub(r'[^A-Za-z0-9_.+-]+', '_', why)[:120]})"
    return f"{name}_not_built"


class Done(Exception):  # noqa: N818 - not an error: the normal end of a run
    """Raised by verdict(): the result line has been printed."""


def verdict(v, ev, ch=None, reported=()):
    """Print the result line; v is one of PASS, FAIL, INCONCLUSIVE, UNSUPPORTED, BLOCKED, INFRA_ERROR."""
    res = {
        "status": v,
        "reason": str(ev.get("reason", "")),
        "evidence": ev,
        "checks": [list(i) for i in ch.items] if ch else [],
        "unchecked": [list(i) for i in ch.unchecked] if ch else [],
        "unverified": [list(i) for i in ch.unverified] if ch else [],
        "known_checked": sorted(ch.armed) if ch else [],
        "reported": list(reported),
        "test": TEST,
    }
    print(RESULT_MARKER + json.dumps(res, default=str), flush=True)
    raise Done(v)


def log(msg):
    print(f"[{TEST}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ node


UNREADABLE_NODES: list = []  # KFD nodes this process may not read (EPERM: a GPU outside the container's device cgroup)


def node_gpus():
    """GPU KFD nodes this process can read, in node order (profiler_node.gpu_nodes): the numbering ROCR_VISIBLE_DEVICES
    and --att-gpu-index use. ROCr skips a GPU node whose attributes it may not read (a container given only some GPUs),
    so it is skipped here too and recorded in UNREADABLE_NODES."""
    out = []
    UNREADABLE_NODES.clear()
    for path, props in profiler_node.gpu_nodes(UNREADABLE_NODES):
        try:
            gpu_id = int((path / "gpu_id").read_text())
        except (OSError, ValueError):
            UNREADABLE_NODES.append(int(path.name))
            continue
        loc, dom = props.get("location_id", 0), props.get("domain", 0)
        nx = max(1, props.get("num_xcc", 1))
        ses = props.get("array_count", 1) // max(1, props.get("simd_arrays_per_engine", 1))
        gv = props.get("gfx_target_version", 0)
        out.append(
            dict(
                index=len(out),
                node=int(path.name),
                gpu_id=gpu_id,
                bdf=f"{dom:04x}:{loc >> 8:02x}:{(loc >> 3) & 31:02x}.{loc & 7:x}",
                nx=nx,
                ses=ses,
                arch=f"gfx{gv // 10000}{(gv // 100) % 100:x}{gv % 100:x}",
            )
        )
    return out


GPUS = node_gpus()


def acquired_gpus():
    """Node-order GPUs the test acquired (spec gpus, else ROCR_VISIBLE_DEVICES, else every GPU of the node)."""
    v = SPEC.get("gpus")
    if not v:
        v = [x for x in (os.environ.get("ROCR_VISIBLE_DEVICES") or "").split(",") if x.strip()]
    out = [int(x) for x in v if str(x).strip().isdigit() and int(x) < len(GPUS)]
    return out or list(range(len(GPUS)))


def gpu_under_test():
    v = (os.environ.get("ROCR_VISIBLE_DEVICES") or "0").split(",")[0]
    return int(v) if v.isdigit() and int(v) < len(GPUS) else 0


def gpu_not_visible():
    """Why the GPU under test (first ROCR_VISIBLE_DEVICES entry) is not among the readable KFD GPU nodes, else ''."""
    v = (os.environ.get("ROCR_VISIBLE_DEVICES") or "0").split(",")[0].strip()
    if not v.isdigit() or int(v) < len(GPUS) or not (GPUS or UNREADABLE_NODES):
        return ""
    return (
        f"GPU_{v}_not_visible_in_the_KFD_topology_of_this_container({len(GPUS)}_readable_GPU_nodes,"
        f"unreadable_nodes={','.join(str(n) for n in UNREADABLE_NODES) or 'none'})"
    )


def gpu_gate():
    """(status, reason) when no GPU of this node can be tested, else None: the GPU under test cannot be read here
    (INFRA_ERROR) or there is no GPU (UNSUPPORTED)."""
    if gpu_not_visible():
        return "INFRA_ERROR", gpu_not_visible()
    if not GPUS:
        return "UNSUPPORTED", "no_GPU"
    return None


NOT_STARTED_RE = re.compile(
    r"error while loading shared libraries|: command not found|cannot execute|Exec format error|No such file or "
    r"directory|Permission denied"
)


def not_started(res, text):
    """Why a command never ran (exit 126/127: loader, exec or lookup failure), '' when it ran."""
    if res["rc"] not in (126, 127) or res.get("hung"):
        return ""
    msg = next((ln.strip() for ln in text.splitlines() if NOT_STARTED_RE.search(ln)), "no_message")
    return f"profiler_did_not_start(rc{res['rc']}:{re.sub(r'[^A-Za-z0-9_.:/+-]+', '_', msg)[:160]})"


def second_gpu(g):
    """The second acquired GPU for two-GPU workloads, else the next GPU of the node."""
    other = [x for x in acquired_gpus() if x != g]
    return other[0] if other else (g + 1) % max(1, len(GPUS))


# root runs, kernel log, process groups: the shared node_helper implementations (privileged, klog, procs)
sudo_ok = privileged.sudo_n_ok
kmark = kernel_log.mark  # timestamp of the last kernel-log line; None when the log cannot be read
ksince = kernel_log.since  # lines after a mark; None without a mark or when the log cannot be read
# lines that name the test's GPUs (PCI addresses) or the run's processes: the kernel log is node-wide
own_gpu_lines = kernel_log.own_lines


def amdgpu_irqs():
    n = 0
    for line in Path("/proc/interrupts").read_text().splitlines():
        if "amdgpu" in line:
            n += sum(int(x) for x in line.split()[1:] if x.isdigit())
    return n


# in a container's pid namespace KFD's /sys/class/kfd/kfd/proc names host pids, which do not match the pids seen here
in_child_pidns = procs.in_child_pidns
CHILD_PIDNS = in_child_pidns()
kfd_pids = procs.kfd_sysfs_pids


def library_path(*first):
    """LD_LIBRARY_PATH with these directories first and the inherited entries after them (an interpreter such as a
    CI's Python may find its libpython only there, and rocprofv3 is a Python script)."""
    rest = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p and p not in first]
    return ":".join(dict.fromkeys([*first, *rest]))


def _read_int(path):
    try:
        return int(Path(path).read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def gpu_procs_on(idx, exclude=()):
    """Other processes holding device memory or a queue on node-order GPU idx (KFD proc/<pid>/vram_<gpu_id>,
    queues/*/gpuid); every other GPU process when the gpu_id is unknown."""
    gid = GPUS[idx]["gpu_id"] if idx < len(GPUS) else None
    skip = {int(x) for x in exclude} | {os.getpid()}
    ignored = set(os.environ.get("ROCM_TEST_PROFILER_IGNORE_GPU_PROCS", "gpuagent").replace(",", " ").split())
    out = []
    for pid in sorted(kfd_pids() - skip):
        try:
            if Path(f"/proc/{pid}/comm").read_text().strip() in ignored:
                continue
        except OSError:
            pass
        d = Path(f"/sys/class/kfd/kfd/proc/{pid}")
        if gid is None:
            out.append(pid)
            continue
        queues = [_read_int(q) for q in d.glob("queues/*/gpuid")]
        if (_read_int(d / f"vram_{gid}") or 0) > 0 or gid in queues:
            out.append(pid)
    return out


def kfd_left(pids, grace_s=15):
    """pids still holding KFD; process teardown releases KFD asynchronously, so wait up to grace_s for them to go."""
    t0 = time.time()
    while True:
        left = kfd_pids() & pids
        if not left or time.time() - t0 >= grace_s:
            return left
        time.sleep(0.5)


def drm_dev(bdf):
    p = Path(f"/sys/bus/pci/devices/{bdf}")
    return p if p.exists() else None


# ------------------------------------------------------------------------------------------------ statistics


def descends_from(pid, root):
    """True when root is pid or one of its ancestors (walks /proc/<pid>/stat parent links)."""
    for _ in range(64):
        if pid == root:
            return True
        try:
            pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            return False
        if pid <= 1:
            return False
    return False


class Sampler(threading.Thread):
    """Samples, every 0.2 s while the profiled run lasts: KFD per-process sysfs of this run's processes (KFD processes
    that appeared after the start and descend from this runner; other jobs on the node are ignored: queues, evicted_ms,
    faults, page_in, page_out, VRAM on the GPUs in use), GPU busy percent and VRAM used."""

    def __init__(self, gpus):
        super().__init__(daemon=True)
        self.gpus, self.before, self.stop_ev = gpus, kfd_pids(), threading.Event()
        self.peak = collections.Counter()
        self.last = {}
        self.pids, self.foreign = set(), set()

    def _read(self, path):
        try:
            return int(Path(path).read_text().split()[0])
        except (OSError, ValueError, IndexError):
            return None

    def run(self):  # noqa: C901 - one pass over every sampled file
        ids = {GPUS[g]["gpu_id"] for g in self.gpus}
        while not self.stop_ev.is_set():
            for pid in (set() if CHILD_PIDNS else kfd_pids() - self.before - self.foreign):
                if pid not in self.pids:
                    if not descends_from(pid, os.getpid()):
                        self.foreign.add(pid)
                        continue
                    self.pids.add(pid)
                base = Path(f"/sys/class/kfd/kfd/proc/{pid}")
                q = base / "queues"
                if q.exists():
                    self.peak["queues"] = max(self.peak["queues"], len(list(q.iterdir())))
                for gid in ids:
                    for key, path in (
                        ("evicted_ms", f"stats_{gid}/evicted_ms"),
                        ("faults", f"counters_{gid}/faults"),
                        ("page_in", f"counters_{gid}/page_in"),
                        ("page_out", f"counters_{gid}/page_out"),
                        ("vram_mb", f"vram_{gid}"),
                    ):
                        v = self._read(base / path)
                        if v is not None:
                            v = v >> 20 if key == "vram_mb" else v
                            self.last[(pid, gid, key)] = v
                            self.peak[key] = max(self.peak[key], v)
            for g in self.gpus:
                d = drm_dev(GPUS[g]["bdf"])
                if d:
                    b = self._read(d / "gpu_busy_percent")
                    u = self._read(d / "mem_info_vram_used")
                    if b is not None:
                        self.peak["gpu_busy_pct"] = max(self.peak["gpu_busy_pct"], b)
                    if u is not None:
                        self.peak["vram_used_mb"] = max(self.peak["vram_used_mb"], u >> 20)
            self.stop_ev.wait(0.2)

    def summary(self):
        s = dict(self.peak)
        for key in ("evicted_ms", "faults", "page_in", "page_out"):
            s[key] = sum(v for (p, g, k), v in self.last.items() if k == key)
        s["kfd_procs"] = "n/a(container_pid_namespace)" if CHILD_PIDNS else len(self.pids)
        return s


kill_group = procs.kill_group  # SIGKILL a process group (through root access for a group started with sudo)


def run_cmd(cmd, env, log_path, timeout=1800, stall=600, cwd=None):
    """Runs cmd in its own process group (procs.run_bounded); after <timeout> s, or <stall> s without output, the thread
    stacks of its live processes are recorded next to the log and the whole tree is killed. Returns dict(rc, wall_s,
    cpu_s, maxrss_mb, hung, stalled, stacks)."""
    return procs.run_bounded(
        cmd, env=env, log_path=log_path, timeout=timeout, stall=stall, cwd=cwd, stacks_on_timeout=True
    )


# ------------------------------------------------------------------------------------------------ workloads

FEAT_KERNELS = {"k_compute": 1100, "k_scratch": 50, "k_graph": 800, "k_managed": 10, "__amd_rocclr_copyBuffer": 200}
FEAT_RENAMED = {
    "phase_compute": 1000,
    "phase_events": 100,
    "phase_copy": 200,
    "phase_scratch": 50,
    "phase_graph": 800,
    "phase_managed": 10,
}
FEAT_ORIGINAL = {
    "phase_compute": "k_compute",
    "phase_events": "k_compute",
    "phase_copy": "__amd_rocclr_copyBuffer",
    "phase_scratch": "k_scratch",
    "phase_graph": "k_graph",
    "phase_managed": "k_managed",
}


class Workload:
    """runs: list of (name, argv, extra env); expect: known counts; gpus: node-order GPUs in use."""

    def __init__(self, name, runs, expect, gpus, env=None, note=""):
        self.name, self.runs, self.expect, self.gpus, self.env, self.note = name, runs, expect, gpus, env or {}, note


def hipfile_in_rocm(root=None):
    root = Path(root or ROCM)
    return (root / "include" / "hipfile.h").exists() and any((root / "lib").glob("libhipfile.so*"))


def lammps_deck(path, cells=1, steps=200):
    """Input deck of a Lennard-Jones melt in reduced units (fcc lattice at density 0.8442, cut-off 2.5 sigma, NVE),
    written from the commands of the LAMMPS manual: <cells>^3 blocks of 20^3 lattice cells, 100 + <steps> time steps."""
    n = 20 * cells
    lines = [
        "units lj",
        "atom_style atomic",
        "lattice fcc 0.8442",
        f"region domain block 0 {n} 0 {n} 0 {n}",
        "create_box 1 domain",
        "create_atoms 1 box",
        "mass 1 1.0",
        "velocity all create 1.44 4928459 loop geom",
        "pair_style lj/cut 2.5",
        "pair_coeff 1 1 1.0 1.0 2.5",
        "neighbor 0.3 bin",
        "neigh_modify delay 0 every 20 check no",
        "fix integrate all nve",
        "thermo 100",
        "run 100",
        f"run {steps}",
    ]
    Path(path).write_text("\n".join(lines) + "\n")
    return path


def mpirun_path(key="mpirun"):
    """The spec's launcher (mpirun: MX8, rocshmem_mpirun: MX12), else mpirun on PATH."""
    return SPEC.get(key) or shutil.which("mpirun")


def workload(name, g, features):  # noqa: C901 - one branch per workload of the catalog
    g2 = second_gpu(g)
    vis = {"ROCR_VISIBLE_DEVICES": str(g)}
    if name in ("feat_app", "feat_app_xnack"):
        exe = program("feat_app")
        if not exe:
            return None, missing_program("feat_app")
        env = dict(vis, **({"HSA_XNACK": "1"} if name == "feat_app_xnack" else {}))
        exp = dict(
            kernels=FEAT_KERNELS,
            copies=400,
            markers=7,
            graph_launches=50,
            hip_events=100,
            allocs_min=100,
            scratch_min=1,
            renamed=FEAT_RENAMED,
            original=FEAT_ORIGINAL,
            page_faults=name == "feat_app_xnack",
        )
        return Workload(name, [("app", [str(exe)], {})], exp, [g], env), ""
    if name == "combo_mgpu":
        exe = program("combo_mgpu")
        if not exe:
            return None, missing_program("combo_mgpu")
        order, pick = gpu_plan.plan(acquired_gpus(), int(SPEC.get("seed") or 1))
        n = len(order)
        regions = "1" if "selected_regions" in features else "0"
        return (
            Workload(
                name,
                [("app", [str(exe), "2432", "2000", regions], {})],
                dict(order=order, pick=pick, n=n),
                order,
                {"ROCR_VISIBLE_DEVICES": ",".join(map(str, order))},
            ),
            "",
        )
    if name == "attach_target":
        exe = program("attach_target")
        if not exe:
            return None, missing_program("attach_target")
        if not sudo_ok():
            return None, "attach_needs_passwordless_sudo(ptrace_scope)"
        kids = "2" if "attach_children" in features else "0"
        return (
            Workload(
                name,
                [("app", [str(exe), "12", "50", kids], {})],
                dict(children=int(kids)),
                [g],
                dict(vis, ROCP_TOOL_ATTACH="1"),
            ),
            "",
        )
    if name == "mpi_app":
        mpirun = mpirun_path()
        exe = program("feat_app")
        if not mpirun:
            return None, "mpirun_not_found(set_ROCM_TEST_PROFILER_MPIRUN)"
        if not exe:
            return None, missing_program("feat_app")
        return (
            Workload(name, [("app", [str(exe)], {})], dict(kernels=FEAT_KERNELS, ranks=2, mpirun=mpirun), [g], vis),
            "",
        )
    if name == "omp_app":
        exe = program("omp_app")
        if not exe:
            return None, missing_program("omp_app")
        return (
            Workload(
                name,
                [("app", [str(exe)], {})],
                dict(omp_kernels=10),
                [g],
                dict(vis, LD_LIBRARY_PATH=library_path(f"{ROCM}/lib/llvm/lib", f"{ROCM}/lib")),
            ),
            "",
        )
    if name == "rccl_app":
        exe = program("rccl_allreduce")
        if not exe:
            return None, missing_program("rccl_allreduce")
        return (
            Workload(
                name,
                [("app", [str(exe), "20"], {})],
                dict(allreduce=40, group_start=20, fill=40),
                [g, g2],
                {"ROCR_VISIBLE_DEVICES": f"{g},{g2}"},
            ),
            "",
        )
    if name == "kokkos_app":
        lmp = SPEC.get("lammps") or ""
        if not (lmp and os.access(lmp, os.X_OK)):
            return None, "set_ROCM_TEST_PROFILER_LAMMPS_to_a_KOKKOS_HIP_lmp"
        deck = lammps_deck(OUT / "lj_melt.in")
        args = [
            lmp,
            "-k",
            "on",
            "g",
            "1",
            "-sf",
            "kk",
            "-pk",
            "kokkos",
            "neigh",
            "half",
            "newton",
            "on",
            "-in",
            str(deck),
            "-log",
            str(OUT / "lammps.log"),
        ]
        return Workload(name, [("app", args, {})], dict(kokkos=1), [g], vis), ""
    if name == "rocshmem_app":
        mpirun = mpirun_path("rocshmem_mpirun")
        exe = program("rocshmem-demo")
        if not mpirun:
            return None, "mpirun_not_found(set_ROCM_TEST_PROFILER_ROCSHMEM_MPIRUN)"
        if not exe:
            return None, missing_program("rocshmem-demo")
        return (
            Workload(
                name,
                [("app", [str(exe)], {})],
                dict(ranks=2, mpirun=mpirun),
                [g, g2],
                {
                    "ROCR_VISIBLE_DEVICES": f"{g},{g2}",
                    "LD_LIBRARY_PATH": library_path(f"{ROCM}/lib", f"{ROCM}/lib/rocm_sysdeps/lib"),
                    "OMPI_MCA_btl": "self,vader",
                    "OMPI_MCA_pml": "ob1",
                },
            ),
            "",
        )
    if name == "rocdecode_app":
        dec = ROCM / "share/rocdecode/bin/videodecoderaw"
        jpg = ROCM / "share/rocjpeg/bin/jpegdecode"
        video = ROCM / "share/rocdecode/video/AMD_driving_virtual_20-H264.264"
        images = ROCM / "share/rocjpeg/images"
        runs = []
        if dec.exists() and video.exists():
            runs.append(("rocdecode", [str(dec), "-i", str(video)], {}))
        if jpg.exists() and images.exists():
            runs.append(("rocjpeg", [str(jpg), "-i", str(images)], {}))
        missing = [n for n, x in (("rocdecode", dec), ("rocjpeg", jpg)) if n not in {r[0] for r in runs}]
        if missing:  # ROCm installs without the test programs ship neither sample program
            log(f"sample programs not in this ROCm, not checked: {','.join(missing)} ({dec.parent}, {jpg.parent})")
        if not runs:
            return None, "rocDecode_and_rocJPEG_samples_not_in_ROCm"
        return Workload(name, runs, dict(decode=1), [g], vis), ""
    if name == "hipfile_app":
        if not hipfile_in_rocm():
            return None, "hipFILE_not_in_this_ROCm_tree"
        exe = program("hipfile_roundtrip")
        if not exe:
            return None, missing_program("hipfile_roundtrip")
        f = OUT / "hipfile_roundtrip.bin"
        return (
            Workload(
                name,
                [("app", [str(exe), str(f), "8", "16"], {})],
                dict(
                    hipfile={"hipFileWrite": 8, "hipFileRead": 8, "hipFileBufRegister": 2, "hipFileHandleRegister": 1},
                    kernels={"fill": 8, "compare": 8},
                ),
                [g],
                vis,
            ),
            "",
        )
    if name == "torch_app":
        py = SPEC.get("python") or sys.executable
        probe = subprocess.run(
            [py, "-c", "import torch; print(int(torch.cuda.is_available()))"],
            capture_output=True,
            text=True,
            env=dict(os.environ, ROCR_VISIBLE_DEVICES=str(g)),
        )
        if probe.returncode or probe.stdout.strip() != "1":
            return None, "needs_PyTorch_with_a_GPU"
        return (
            Workload(
                name,
                [("app", [py, str(HERE / "torch_steps.py"), "10"], {})],
                dict(steps=10, warmup=2),
                [g],
                dict(vis, PYTHONDONTWRITEBYTECODE="1"),
            ),
            "",
        )
    if name == "none":
        return Workload(name, [], {}, [g], vis), ""
    return None, f"unknown_workload_{name}"


# ------------------------------------------------------------------------------------------------ options


def long_opt(fid):
    opts = [o.split()[0] for o in cat.F[fid]["opt"].split("/")]
    return next((o for o in opts if o.startswith("--")), opts[0])


def se_mask(value, gpu):
    nx, spx = gpu["nx"], max(1, gpu["ses"] // gpu["nx"])
    if value == "0x11111111":
        m = 0
        for x in range(nx):
            m |= 1 << (x * spx)
        return hex(m)
    if value == "0xFFFFFFFF":
        return hex((1 << gpu["ses"]) - 1)
    return value


def pcs_interval(value, unit):
    """Time unit: microseconds. Cycle unit (stochastic sampling): a power of 2 within 256..1,048,576 (rocprofv3-avail
    info --pc-sampling on gfx942), from 2^16 for the shortest catalog value to 2^20 for the longest."""
    v = value or "1 ms"
    if unit == "time":
        return str({"100 us": 100, "1 ms": 1000, "10 ms": 10000}[v])
    return str({"100 us": 1 << 16, "1 ms": 1 << 18, "10 ms": 1 << 20}[v])


def restored_counter():
    """This GPU's counter of waves restored after a queue preemption ('' when it has none). SQ_WAVES counts restored
    waves again, so a dispatch preempted while counting reads more than its waves; collecting this counter with SQ_WAVES
    tells such a dispatch (SQ_WAVES - restored = its waves) from a wrong count."""
    return SPEC.get("restored_counter") or ""


def pmc_groups(value, features):
    """Counter groups (one --pmc each) per catalog value; the exact-count groups add the restored-wave counter."""
    rs = [restored_counter()] if restored_counter() else []
    if value == "multi-pass":
        return [["SQ_WAVES", *rs], ["GRBM_GUI_ACTIVE"]]
    if value == "memory":  # FETCH_SIZE and WRITE_SIZE do not fit one pass on gfx942
        return [["SQ_WAVES", "FETCH_SIZE", *rs], ["WRITE_SIZE"]]
    if value == "too large":
        return [["FETCH_SIZE", "WRITE_SIZE"]]
    return [["SQ_WAVES", "GRBM_GUI_ACTIVE"] + (["TEST_WAVES_X2"] if "extra_counters" in features else [])]


# MX4, MX5 and S2 on gfx1151: now and then one dispatch of a 1,500-2,200-dispatch run reads a wrong SQ_WAVES (0, or
# another value) that the restored waves do not explain; known only at most SQ_WAVES_SPORADIC_MAX wrong dispatches out
# of at least SQ_WAVES_SPORADIC_MIN judged ones (a systematic miscount still fails)
SQ_WAVES_SPORADIC_KEY = "sq_waves_sporadic_miscount"
SQ_WAVES_SPORADIC_COMBOS = {"MX4", "MX5", "S2"}
SQ_WAVES_SPORADIC_MAX = 2
SQ_WAVES_SPORADIC_MIN = 1000


def sq_waves_sporadic(cid, gfx, n_wrong, judged):
    """True for the known sporadic miscount: MX4, MX5 or S2 on gfx1151, 1..SQ_WAVES_SPORADIC_MAX wrong dispatches (not
    preempted) out of at least SQ_WAVES_SPORADIC_MIN judged."""
    return (
        cid in SQ_WAVES_SPORADIC_COMBOS
        and str(gfx).startswith("gfx1151")
        and 1 <= n_wrong <= SQ_WAVES_SPORADIC_MAX
        and judged >= SQ_WAVES_SPORADIC_MIN
    )


def sq_waves_off(by, waves, rname):
    """Dispatches whose SQ_WAVES is not their wave count: (wrong, preempted, detail). A dispatch with restored waves
    whose SQ_WAVES - restored equals its waves was preempted while counting (not wrong); detail lists the first wrong
    values as dispatch:got/expected(restored)."""
    off = {d: v for d, v in by.items() if "SQ_WAVES" in v and waves.get(d) is not None and v["SQ_WAVES"] != waves[d]}
    preempted = sorted(d for d, v in off.items() if v.get(rname, 0) > 0 and v["SQ_WAVES"] - v[rname] == waves[d])
    wrong = sorted(set(off) - set(preempted))
    detail = f" preempted_restored={len(preempted)}" if preempted else ""
    if wrong:
        detail += " values=" + ",".join(
            f"{d}:{off[d]['SQ_WAVES']:g}/{waves[d]}({off[d].get(rname, 0):g})" for d in wrong[:5]
        )
    return wrong, preempted, detail


def period_spec(v, msec):
    """--collection-period arguments, 50 ms on and 50 ms off in the run's unit: "one period repeated" is one
    delay:duration:repeat period repeated 100 times, "one cycle per period" a first window from start plus 39 one-cycle
    periods."""
    on = "50" if msec else "0.05"
    if v == "one period repeated":
        return [f"{on}:{on}:100"]
    return [f"0:{on}:0"] + [f"{on}:{on}:0"] * 39


def summary_file(ctx):
    return str(ctx["run_dir"] / "summary.txt")


ARG = {  # fid -> f(value, ctx) -> argument list; options not listed take no value
    "output_file": lambda v, c: ["-o", "run_%rank%_%pid%" if v and "%" in v else "run"],
    "output_dir": lambda v, c: ["-d", str(c["run_dir"] / ("%hostname%/%pid%" if v and "%" in v else ""))],
    "format": lambda v, c: ["-f"] + (["csv", "json", "pftrace", "otf2", "rocpd"] if v == "all five" else v.split()),
    "log_level": lambda v, c: ["--log-level", "warning" if v in (None, "fatal") else v],
    "extra_counters": lambda v, c: ["-E", str(c["extra_yaml"])],
    "pmc": lambda v, c: [a for g in pmc_groups(v, c["features"]) for a in ["--pmc", *g]],
    "replay_mode": lambda v, c: ["--replay-mode", v],
    # SPM-capable counters (rocprofv3-avail list --spm); GRBM_GUI_ACTIVE is not one on gfx942 and is dropped without
    # a message
    "spm": lambda v, c: ["--spm", "SQ_WAVES"] + (["SQ_BUSY_CYCLES"] if v == "two counters" else []),
    "spm_interval": lambda v, c: ["--spm-sample-interval", "8192"],
    "spm_interval_unit": lambda v, c: ["--spm-sample-interval-unit", v],
    "pcs_unit": lambda v, c: ["--pc-sampling-unit", v],
    "pcs_method": lambda v, c: ["--pc-sampling-method", v],
    "pcs_interval": lambda v, c: ["--pc-sampling-interval", pcs_interval(v, c["features"].get("pcs_unit") or "time")],
    "att_library_path": lambda v, c: ["--att-library-path", str(ROCM / "lib")],
    "att_target_cu": lambda v, c: ["--att-target-cu", v],
    "att_simd_select": lambda v, c: ["--att-simd-select", v],
    "att_buffer_size": lambda v, c: ["--att-buffer-size", str(16 << 20 if v == "16 MB" else 384 << 20)],
    "att_resource_mode": lambda v, c: [] if v == "default" else ["--att-resource-mode", v],
    "att_se_mask": lambda v, c: ["--att-shader-engine-mask", se_mask(v, GPUS[c["gpu"]])],
    "att_gpu_index": lambda v, c: ["--att-gpu-index", ",".join(map(str, c["att_gpus"]))],
    "att_perfcounters": lambda v, c: ["--att-perfcounters", v],
    "att_perfcounter_ctrl": lambda v, c: ["--att-perfcounter-ctrl", v],
    "att_activity": lambda v, c: ["--att-activity", v],
    "att_consecutive": lambda v, c: ["--att-consecutive-kernels", v],
    "summary_groups": lambda v, c: ["--summary-groups", v],
    "summary_output_file": lambda v, c: ["--summary-output-file", summary_file(c) if v in (None, "file") else v],
    "summary_units": lambda v, c: ["--summary-units", v],
    "include_regex": lambda v, c: ["--kernel-include-regex", c["include"]],
    "exclude_regex": lambda v, c: ["--kernel-exclude-regex", c["exclude"]],
    "iteration_range": lambda v, c: ["--kernel-iteration-range", v],
    # windows of 50 ms on, 50 ms off for 4-10 s (in the run's unit; seconds by default): they cut feat_app's work on
    # any GPU; the value names the syntax: one period repeated, or one cycle per period after a first window from start
    "collection_period": lambda v, c: [
        "--collection-period",
        *period_spec(v, "collection_period_unit" in c["features"]),
    ],
    "collection_period_unit": lambda v, c: ["--collection-period-unit", "msec"],
    "profile_mpi_ranks": lambda v, c: ["--profile-mpi-ranks", v],
    "mpi_rank_var": lambda v, c: ["--mpi-world-rank-variable", "TEST_RANK"],
    "mpi_size_var": lambda v, c: ["--mpi-world-size-variable", "TEST_SIZE"],
    "perfetto_backend": lambda v, c: ["--perfetto-backend", v],
    "perfetto_buffer_size": lambda v, c: ["--perfetto-buffer-size", "2048" if v == "2 MB" else str(1 << 20)],
    "perfetto_fill_policy": lambda v, c: ["--perfetto-buffer-fill-policy", v],
    "perfetto_shmem_hint": lambda v, c: ["--perfetto-shmem-size-hint", "4" if v == "4 KB" else "64"],
    "preload": lambda v, c: ["--preload", str(c["preload_lib"])],
    "rocm_root": lambda v, c: ["--rocm-root", str(ROCM)],
    "sdk_soversion": lambda v, c: ["--sdk-soversion", c["sdk"][0]],
    "sdk_version": lambda v, c: ["--sdk-version", c["sdk"][1]],
    "agent_index": lambda v, c: ["--agent-index", v],
    "minimum_output_data": lambda v, c: ["--minimum-output-data", "50"],
    "benchmark_mode": lambda v, c: ["--benchmark-mode", v],
    "input": lambda v, c: ["-i", str(c["input_file"])],
    "attach": lambda v, c: ["--pid", "PID"],
    "attach_duration": lambda v, c: ["--attach-duration-msec", "4000"],
}
NO_CLI = {"help", "version", "list_avail", "doctor"}
IN_INPUT = ("kernel_trace", "memory_copy_trace")  # with an input file these come from the file, not the command line


def sdk_versions():
    libs = sorted(glob.glob(str(ROCM / "lib" / "librocprofiler-sdk.so.*.*.*")))
    m = re.search(r"\.so\.(\d+)\.(\d+)\.(\d+)$", libs[-1]) if libs else None
    return (m.group(1), f"{m.group(1)}.{m.group(2)}.{m.group(3)}") if m else ("1", "1.0.0")


def values(features):
    """Explicit values, else the first catalog value (or None)."""
    return {
        f: (v if v is not None else (cat.F[f]["values"][0] if cat.F[f]["values"] else None))
        for f, v in features.items()
    }


def cli(features, ctx):
    args = []
    order = sorted(features, key=lambda f: list(cat.F).index(f))
    for f in order:
        if f in NO_CLI or (f in IN_INPUT and "input" in features):
            continue
        v = features[f]
        args += ARG[f](v, ctx) if f in ARG else [long_opt(f)]
    if "output_dir" not in features:
        args += ["-d", str(ctx["run_dir"])]
    if "output_file" not in features:
        args += ["-o", "run_%rank%" if ctx["wl"].name in ("mpi_app", "rocshmem_app") else "run"]
    if "log_level" not in features:
        args += ["--log-level", "warning"]
    return args


# ------------------------------------------------------------------------------------------------ outputs


class Out:
    def __init__(self, d):
        self.d = Path(d)
        self.files = [p for p in self.d.rglob("*") if p.is_file()] if self.d.exists() else []
        self.dbs, self.errors = [], []  # errors: output files that exist but cannot be read
        for f in self.files:
            if f.suffix == ".db":
                try:
                    db = sqlite3.connect(f)
                    db.execute("select count(*) from sqlite_master").fetchone()
                    self.dbs.append(db)
                except sqlite3.Error as e:
                    self.errors.append(f"{f.name}:{e}")
        self.json = []
        for f in self.files:
            if f.name.endswith("results.json"):
                try:
                    self.json += json.loads(f.read_text()).get("rocprofiler-sdk-tool", [])
                except (ValueError, AttributeError) as e:
                    self.errors.append(f"{f.name}:{type(e).__name__}")
        self.pftrace = [f for f in self.files if f.suffix == ".pftrace"]
        self.otf2 = [f for f in self.files if f.suffix in (".otf2", ".def", ".evt")]

    def csv(self, suffix):
        rows = []
        for f in self.files:
            if f.name.endswith(suffix):
                rows += csv_rows(f, newline="")
        return rows

    def has_csv(self, suffix):
        return any(f.name.endswith(suffix) for f in self.files)

    def has_format(self, fmt):
        """Output of format fmt exists and is readable (CSV: any file; JSON: tool records; rocpd: a database)."""
        return {"csv": any(f.suffix == ".csv" for f in self.files), "json": bool(self.json), "rocpd": bool(self.dbs)}[
            fmt
        ]

    def sql(self, q):
        n, ok = 0, False
        for db in self.dbs:
            try:
                r = db.execute(q).fetchone()
                n += (r[0] or 0) if r else 0
                ok = True
            except sqlite3.Error:
                pass
        return n if ok else None

    def rows_sql(self, q):
        out = []
        for db in self.dbs:
            with contextlib.suppress(sqlite3.Error):
                out += db.execute(q).fetchall()
        return out

    def jcount(self, key):
        if not self.json:
            return None
        return sum(
            len(t.get("buffer_records", {}).get(key, []) or t.get("callback_records", {}).get(key, []) or [])
            for t in self.json
        )


def pftrace_readable(trace):
    """None without a trace processor; False when it cannot load the trace (the query then returns no rows, which a
    record count would read as 0)."""
    if not trace_query.trace_processor():
        return None
    return bool(trace_query.tp_query(str(trace), "select count(*) from slice;"))


def canon(name, exp):
    n = re.sub(r"^void ", "", name or "")
    for k in exp.get("renamed", {}):
        if n.startswith(k):
            return k
    for k in list(exp.get("kernels", {})) + list(exp.get("extra_names", [])):
        if k in n:
            return k
    return re.sub(r"\(.*", "", n)


def original(name, exp):
    c = canon(name, exp)
    return exp.get("original", {}).get(c, c)


# ------------------------------------------------------------------------------------------------ checks


class Checks:
    def __init__(self):
        self.items = []  # (name, ok, detail, known)
        self.unchecked = []  # (name, reason): a check the run needed that could not be made (missing tool)
        self.unverified = []  # (name, reason): a check the node cannot make at all (kernel log hidden); not counted
        self.armed = set()  # known-defect keys a check that ran could have shown

    def add(self, name, ok, detail="", known=""):
        self.arm(known)
        self.items.append((name, bool(ok), str(detail), known if not ok else ""))

    def arm(self, *keys):
        self.armed |= {k for k in keys if k}

    def skip(self, name, reason):
        self.unchecked.append((name, reason))

    def unverify(self, name, reason):
        self.unverified.append((name, reason))

    def failed(self):
        return [i for i in self.items if not i[1]]


# known aborts by their signature: combination -> (known-defect key, fatal line). A run that ends this way writes no
# output, so its per-format presence checks carry the same key (an output that depends on the process finishing is not
# a new defect after a known abort); missing output without that abort, and every other failure, stay new
KNOWN_ABORTS = {
    "S7": ("spm_unit_refclk_abort", re.compile(r"^F\d{4} [\d:.]+\s+\d+ tool\.cpp:\d+\] Invalid input parameter", re.M)),
    # MX18 (SPM with --collection-period and kernel tracing): the rocpd writer's lookup of an SPM-sampled dispatch
    # outside the periods throws, so the process aborts while writing its database
    "MX18": (
        "spm_collection_period_abort",
        re.compile(
            r"terminate called after throwing an instance of 'std::out_of_range'\s*\n\s*what\(\):\s+unordered_map::at",
            re.M,
        ),
    ),
}


def known_abort(cid, rc, runlog):
    """The known key when the run of combination cid ended with its known abort (exit 134 and the fatal line), else
    ''."""
    k = KNOWN_ABORTS.get(cid)
    return k[0] if k and shell_rc(rc) == 134 and k[1].search(runlog) else ""


ONE_PASS_REFUSAL = r"exceeds the capabilities of the hardware|EXCEEDS_HW_LIMIT|error code 38|status 38\b"
# the SDK's and aqlprofile's buffer-full warnings ("Thread trace buffer full!", "SQTT data buffer full, SE(n)", "GPU
# buffer full!"); the decoder's "Data Lost ... bandwidth limitations" names another cause
ATT_BUFFER_FULL_MSG = re.compile(r"buffer (is )?full|full buffer", re.I)
# kernel-log lines of a queue-preemption timeout or a GPU reset (the node-reset defects' own signature)
GPU_RESET_RE = re.compile(
    r"qcm fence wait loop timeout|unsuccessful queues preemption|Failed to evict process queues|"
    r"GPU reset begin|VRAM is lost|MODE1 reset"
)
GLOG_FATAL_RE = re.compile(r"^F\d{4} [\d:.]+\s+\d+ \S+:\d+\]", re.M)
ATT_ABORT_RE = re.compile(r"\berror(?: code)? 19\b|status 19\b", re.I)


def shell_rc(rc):
    """rc in shell form (a negative Python status -N becomes 128 + N)."""
    return None if rc is None else (128 - rc if rc < 0 else rc)


# MX1 on gfx1151: thread trace of a program with several kernels faults the GPU (a page fault at the thread-trace
# address) and the run hangs at exit with rocprofv3's queue-sync timeout; known only on a stopped run with one of those
ATT_FAULT_COMBOS = {"MX1"}
ATT_FAULT_ADDRESS = re.compile(r"page starting at address 0x0*700000000000\b")
QUEUE_SYNC_TIMEOUT = re.compile(r"Timeout while waiting for queue sync: \d+ kernels? still active")


def att_fault_known(cid, gfx, rc, hung, runlog, klog):
    """'att_multi_kernel_fault' for an ATT_FAULT_COMBOS run on gfx1151 that hung or hit its time limit with a kernel-log
    page fault at the thread-trace address or the queue-sync timeout line in its console, else ''."""
    if cid not in ATT_FAULT_COMBOS or not str(gfx).startswith("gfx1151"):
        return ""
    if not (hung or shell_rc(rc) in (124, 137)):
        return ""
    fault = any(ATT_FAULT_ADDRESS.search(ln) for ln in klog or [])
    return "att_multi_kernel_fault" if fault or QUEUE_SYNC_TIMEOUT.search(runlog or "") else ""


def exit_known(cid, rc, hung, runlog, klog):
    """The known key of combination cid's failed exit, only on that defect's own signature, else '':
    S3 (consecutive thread trace resets the node): SIGBUS or a hang, with a queue-preemption timeout or GPU reset in
    the kernel log; S5 (--att-no-intercept with every SE): an abort with a fatal line or error 19, a hang with the
    buffer-full messages, or SIGBUS after a GPU reset; S7 (SPM refclk unit): its abort (known_abort). Any other exit
    (another signal, a time limit without the signature, an exit 1) is new."""
    r = shell_rc(rc)
    reset = any(GPU_RESET_RE.search(ln) for ln in klog or [])
    stopped = hung or r in (124, 137)
    if cid == "S3":
        return "att_consecutive_reset" if (r == 135 or stopped) and reset else ""
    if cid == "S5":
        if r == 134 and (GLOG_FATAL_RE.search(runlog) or ATT_ABORT_RE.search(runlog)):
            return "att_no_intercept_all_se"
        if stopped and ATT_BUFFER_FULL_MSG.search(runlog):
            return "att_no_intercept_all_se"
        return "att_no_intercept_all_se" if r == 135 and reset else ""
    if cid in ("S7", "MX18"):
        return known_abort(cid, r, runlog)
    return ""


# combinations whose documented outcome may be a refusal before the program starts (judged with refusal_outcome)
REFUSAL_OK = {"S4", "S5", "S7"}
FEAT_APP_RAN_RE = re.compile(r"^(EXPECT |DONE$|hip\w+.* failed: )", re.M)


def feat_app_ran(runlog):
    """feat_app started its work: its EXPECT or DONE line, or one of its own HIP failure lines."""
    return bool(FEAT_APP_RAN_RE.search(runlog))


ATTACH_PARENT_RE = re.compile(r"rocp-bg-attach'? thread not found")


def attach_parent_signature(runlog):
    """Output of an attach-parent failure seen on builds before 2026-11-18 (a Python traceback naming the missing
    attach thread); never filed, so not a known defect: a run with it fails as new and the detail names it."""
    return "Traceback (most recent call last)" in runlog and bool(ATTACH_PARENT_RE.search(runlog))


# the attach target's own abort while its detach output is written (attach_exit_during_detach), and the PARENT lines
# attach_target prints per child with --attach-children
ATTACH_DETACH_ABORT_RE = re.compile(
    r"Check failed: ptr != nullptr 'get_code_objects\(\)'|ROCPD_STATUS_ERROR_SQL_SCHEMA_INVALID_VERSION"
    r"|Unsupported SQL schema version"
)
ATTACH_PARENT_LINE_RE = re.compile(r"^PARENT child=(\d+) exit=(-?\d+) signal=(\d+)", re.M)


def attach_target_exit(rc, txt, kids):
    """(ok, detail, known) of the attach target's exit: rc 0 and, with children, one PARENT line per child with exit=0
    signal=0. Known (attach_exit_during_detach) only with that defect's abort line in the target log and every failure
    an abort: the target itself ended on SIGABRT (no children), or every failed child ended on signal 6 and the parent
    exited 1 because of them."""
    r = shell_rc(rc)
    parents = ATTACH_PARENT_LINE_RE.findall(txt)
    bad = [(p, e, s) for p, e, s in parents if e != "0" or s != "0"]
    problems = []
    if r is None:
        problems.append("no exit status")
    elif r != 0:
        problems.append(f"target rc={r}")
    if kids and len(parents) != kids:
        problems.append(f"PARENT lines {len(parents)} of {kids}")
    problems += [f"child {p} exit={e} signal={s}" for p, e, s in bad]
    if not problems:
        return True, f"rc=0{f' children={kids} exit=0 signal=0' if kids else ''}", ""
    aborts = bool(bad) and all(s == "6" for _, _, s in bad) and r == 1 and len(parents) == kids if kids else r == 134
    known = "attach_exit_during_detach" if aborts and ATTACH_DETACH_ABORT_RE.search(txt) else ""
    return False, "; ".join(problems), known


def att_buffer_loss_reported(runlog):
    """(ok, detail): a thread trace that lost data (the decoder's "Data Lost" or "Wave incomplete") must come with a
    message that names the full buffer; no loss needs no message."""
    lost, cut = runlog.count("Data Lost"), runlog.count("Wave incomplete")
    named = len(ATT_BUFFER_FULL_MSG.findall(runlog))
    return (not (lost or cut) or named > 0), f"data_lost={lost} wave_incomplete={cut} buffer_full_messages={named}"


PCS_CONFIG_REFUSED = "Given PC sampling configuration is not supported on any of the agents"  # tool.cpp:2604
PCS_PMC_REFUSAL = re.compile(r"cannot|not compatible|incompatible|conflict|mutually exclusive", re.I)


def pcs_busy_reason(runlog, others):
    """BLOCKED reason when rocprofv3 refused the PC-sampling configuration while other processes use the GPU: another
    process's PC sampling session (documented, pc_sampling.rst:135; the message does not say so)."""
    if PCS_CONFIG_REFUSED not in runlog or not others:
        return ""
    pids = "_".join(map(str, others))
    return (
        f"gpu_busy_with_pc_sampling_by_pid_{pids}(rocprofv3:configuration_not_supported_on_any_agent;"
        "documented,pc_sampling.rst:135)"
    )


def pcs_pmc_refusal(runlog):
    """The first line of the run that names the refusal of PC sampling with counters ('' if none); the command line
    does not count. Only names the message: whether the run was refused is refusal_outcome's decision."""
    for ln in runlog.splitlines():
        if not ln.startswith("+ ") and PCS_PMC_REFUSAL.search(ln) and PCS_CONFIG_REFUSED not in ln:
            return re.sub(r"\s+", "_", ln.strip())[:120]
    return ""


KNOWN_GAPS = {  # (domain, format): known-defect key, for cells that are empty by a known defect
    # PC samples and rocSHMEM records reach rocpd on builds whose rocpd schema has them: an empty cell there is a
    # defect
    ("kfd", "csv"): "kfd_csv_empty",
    ("spm", "csv"): "spm_output_rocpd_only",
    ("rocjpeg", "rocpd"): "rocjpeg_rocpd_missing",
}
# documented as rocpd-only (OMPT: using-rocprofv3.rst:666 "not emitted by the direct CSV / JSON / Perfetto / OTF2
# generators"): an empty cell is expected; judged is a run-time warning that names the domain
ROCPD_ONLY = {("ompt", "csv"): "ompt_rocpd_only_no_warning", ("ompt", "json"): "ompt_rocpd_only_no_warning"}


def names_domain_warning(runlog, dom, fmt):
    """A warning or error line of the run that names the domain and the output format (or rocpd, or the output format
    in general); the command line itself ('+ ...') and warnings from the domain's own code (ompt.cpp:92 ...) do not
    count."""
    for ln in runlog.splitlines():
        if ln.startswith("+ ") or not re.search(r"^\s*\[?[WE]\d{4}|\bwarn(ing)?\b", ln, re.I):
            continue
        msg = re.sub(r"^\s*\[?[WE]\d{4}[^\]]*\]\s*", "", ln)
        if re.search(rf"\b{dom}\b", msg, re.I) and re.search(rf"\b{fmt}\b|\brocpd\b|output format", msg, re.I):
            return True
    return False


NOT_IN_FORMAT = {  # documented: rocprofv3 warns that these domains may not reach the deprecated direct formats
    ("graph", "csv"),
    ("event", "csv"),
    ("hipfile", "csv"),
    ("rocshmem", "csv"),
}
DOMAINS = {  # domain: (csv file suffix, Domain column prefix or None, rocpd query, json key)
    "kernel": ("kernel_trace.csv", None, "select count(*) from kernels", "kernel_dispatch"),
    "copy": ("memory_copy_trace.csv", None, "select count(*) from memory_copies", "memory_copy"),
    "marker": (
        "marker_api_trace.csv",
        None,
        "select count(*) from regions where category like 'MARKER%'",
        "marker_api",
    ),
    "hip_runtime": (
        "hip_api_trace.csv",
        "HIP_RUNTIME",
        "select count(*) from regions where category like 'HIP_RUNTIME%'",
        "hip_api",
    ),
    "hip_compiler": (
        "hip_api_trace.csv",
        "HIP_COMPILER",
        "select count(*) from regions where category like 'HIP_COMPILER%'",
        "hip_api",
    ),
    "hsa_core": (
        "hsa_api_trace.csv",
        "HSA_CORE",
        "select count(*) from regions where category like 'HSA_CORE%'",
        "hsa_api",
    ),
    "hsa_amd": (
        "hsa_api_trace.csv",
        "HSA_AMD",
        "select count(*) from regions where category like 'HSA_AMD%'",
        "hsa_api",
    ),
    "alloc": ("memory_allocation_trace.csv", None, "select count(*) from memory_allocations", "memory_allocation"),
    "scratch": ("scratch_memory_trace.csv", None, "select count(*) from scratch_memory", "scratch_memory"),
    "graph": (None, None, "select count(*) from graph_launches", "hip_graph"),
    "event": (None, None, "select count(*) from hip_events", "hip_event"),
    "kfd": ("kfd_events.csv", None, "select count(*) from regions where category like 'KFD%'", "kfd"),
    "page_fault": (
        "kfd_events.csv",
        None,
        "select count(*) from regions where category in ('KFD_PAGE_FAULT','KFD_PAGE_MIGRATE')",
        "kfd",
    ),
    "pcs": ("pc_sampling_", None, "select count(*) from samples", "pc_sample"),
    "spm": ("spm_", None, "select count(*) from spm_counters", "spm_counter_collection"),
    "rccl": ("rccl_api_trace.csv", None, "select count(*) from regions where category like 'RCCL%'", "rccl_api"),
    "ompt": ("ompt_api_trace.csv", None, "select count(*) from regions where category like 'OMPT%'", "ompt"),
    "rocdecode": (
        "rocdecode_api_trace.csv",
        None,
        "select count(*) from regions where category like 'ROCDECODE%'",
        "rocdecode_api",
    ),
    "rocjpeg": (
        "rocjpeg_api_trace.csv",
        None,
        "select count(*) from regions where category like 'ROCJPEG%'",
        "rocjpeg_api",
    ),
    "rocshmem": (
        "rocshmem_api_trace.csv",
        None,
        "select count(*) from regions where category like 'ROCSHMEM%'",
        "rocshmem_api",
    ),
    "hipfile": (
        "hipfile_api_trace.csv",
        None,
        "select count(*) from regions where category like 'HIPFILE%'",
        "hipfile_api",
    ),
}
FEATURE_DOMAINS = {
    "kernel_trace": ["kernel"],
    "memory_copy_trace": ["copy"],
    "marker_trace": ["marker"],
    "hip_runtime_trace": ["hip_runtime"],
    "hip_compiler_trace": ["hip_compiler"],
    "hsa_core_trace": ["hsa_core"],
    "hsa_amd_trace": ["hsa_amd"],
    "memory_allocation_trace": ["alloc"],
    "scratch_memory_trace": ["scratch"],
    "hip_graph_trace": ["graph"],
    "hip_event_trace": ["event"],
    "kfd_trace": ["kfd"],
    "kfd_page_migration_trace": ["page_fault"],
    "kfd_page_mapping_trace": ["kfd"],
    "hip_trace": ["hip_runtime", "hip_compiler"],
    "hsa_trace": ["hsa_core", "hsa_amd"],
    "runtime_trace": ["kernel", "copy", "marker", "hip_runtime", "alloc", "scratch"],
    "sys_trace": ["kernel", "copy", "marker", "hip_runtime", "hip_compiler", "hsa_core", "hsa_amd", "alloc", "scratch"],
    "rccl_trace": ["rccl"],
    "ompt_trace": ["ompt"],
    "rocdecode_trace": ["rocdecode"],
    "rocjpeg_trace": ["rocjpeg"],
    "rocshmem_trace": ["rocshmem"],
    "hipfile_trace": ["hipfile"],
    "pcs_beta": ["pcs"],
    "spm": ["spm"],
}
WL_DOMAINS = {  # domains a workload produces (the aggregate options only promise what the program does)
    "feat_app": {
        "kernel",
        "copy",
        "marker",
        "hip_runtime",
        "hip_compiler",
        "hsa_core",
        "hsa_amd",
        "alloc",
        "scratch",
        "graph",
        "event",
        "pcs",
        "spm",
    },
    "combo_mgpu": {
        "kernel",
        "copy",
        "marker",
        "hip_runtime",
        "hip_compiler",
        "hsa_core",
        "hsa_amd",
        "alloc",
        "pcs",
        "spm",
    },
    "attach_target": {"kernel", "hip_runtime", "hsa_core", "hsa_amd"},
    "mpi_app": {"kernel", "copy", "marker", "hip_runtime", "alloc"},
    "omp_app": {"kernel", "ompt"},
    "rccl_app": {"kernel", "rccl", "hip_runtime"},
    "kokkos_app": {"kernel", "marker"},
    "rocshmem_app": {"kernel", "rocshmem"},
    "rocdecode_app": {"rocdecode", "rocjpeg"},
    "hipfile_app": {"kernel", "hipfile"},
    "torch_app": {"kernel", "marker"},
}
WL_DOMAINS["feat_app_xnack"] = WL_DOMAINS["feat_app"] | {"kfd", "page_fault"}
RUN_DOMAINS = {
    "rocdecode": {"rocdecode"},
    "rocjpeg": {"rocjpeg"},
}  # workloads with several programs: domains per program


def formats(features):
    v = features.get("format")
    if v is None:
        return ["rocpd"]
    return ["csv", "json", "pftrace", "otf2", "rocpd"] if v == "all five" else v.split()


def domain_counts(o, dom, fmts):
    suf, prefix, q, jkey = DOMAINS[dom]
    out = {}
    for f in fmts:
        if f == "csv":
            if suf is None:
                continue
            rows = [
                r
                for x in o.files
                if suf in x.name and x.suffix == ".csv" and "stats" not in x.name
                for r in csv_rows(x, newline="")
            ]
            if prefix:
                rows = [r for r in rows if r.get("Domain", "").startswith(prefix)]
            out["csv"] = len(rows)
        elif f == "rocpd" and o.dbs:
            # pc_samples is the rocpd_gpu_pc_sample view of newer rocpd schemas
            n = o.sql("select count(*) from pc_samples") if dom == "pcs" else None
            out["rocpd"] = n if n is not None else o.sql(q)  # None: the query failed in every database
        elif f == "json" and o.json:
            if jkey == "pc_sample":
                out["json"] = (o.jcount("pc_sample_host_trap") or 0) + (o.jcount("pc_sample_stochastic") or 0)
            elif prefix:
                out["json"] = o.jcount(jkey) or 0
            else:
                out["json"] = o.jcount(jkey) or 0
    return out


def kernel_list(o, exp):
    """(dispatch id, canonical name, waves expected, agent) from the kernel trace (CSV first, then rocpd); waves use the
    GPU's wave size (64 on CDNA, 32 on RDNA)."""
    wave = int(hw().get("wave_size") or 64)
    rows = o.csv("kernel_trace.csv")
    out = []
    if rows:
        for r in rows:
            try:
                g = [int(r[f"Grid_Size_{a}"]) for a in "XYZ"]
                w = [max(1, int(r[f"Workgroup_Size_{a}"])) for a in "XYZ"]
                nwg = 1
                for gi, wi in zip(g, w, strict=False):
                    nwg *= -(-gi // wi)
                waves = nwg * -(-(w[0] * w[1] * w[2]) // wave)
            except (KeyError, ValueError):
                waves = None
            out.append((int(r["Dispatch_Id"]), canon(r["Kernel_Name"], exp), waves, r.get("Agent_Id", "")))
    else:
        for did, name, gx, gy, gz, wx, wy, wz in o.rows_sql(
            "select dispatch_id, name, grid_x, grid_y, grid_z, workgroup_x, workgroup_y, workgroup_z from kernels"
        ):
            nwg = (-(-gx // max(1, wx))) * (-(-gy // max(1, wy))) * (-(-gz // max(1, wz)))
            out.append((int(did), canon(name, exp), nwg * -(-(wx * wy * wz) // wave), ""))
    return sorted(out)


def parse_ranges(v):
    return [(int(a), int(b or a)) for a, b in re.findall(r"(\d+)(?:-(\d+))?", v or "")]


def selection(kl, ctx, first_only):
    inc, exc = ctx.get("include_on"), ctx.get("exclude_on")
    ranges = parse_ranges(ctx["features"].get("iteration_range"))
    seen, out, done = collections.Counter(), set(), set()
    exp = ctx["wl"].expect
    for did, name, _, _ in kl:
        if did in done:
            continue
        done.add(did)
        orig = exp.get("original", {}).get(name, name)
        if inc and not re.search(ctx["include"], orig):
            continue
        if exc and re.search(ctx["exclude"], orig):
            continue
        seen[orig] += 1
        it = seen[orig]
        if (ranges and any(a <= it <= b for a, b in ranges)) or (not ranges and (not first_only or it == 1)):
            out.add(did)
    return out


GRAPH_KERNELS = {"k_graph", "phase_graph"}
# kernel replay runs these once: HIP graph launches (documented limitation; rocprofv3 warns once) and dispatches with
# managed-memory arguments (using-kernel-replay.rst:207-210)
NO_REPLAY_KERNELS = GRAPH_KERNELS | {"k_managed", "phase_managed"}


def kernel_replay_passes(F):
    """Passes per replayed dispatch: one per --pmc group under kernel replay, else 1."""
    return len(pmc_groups(F.get("pmc"), F)) if F.get("replay_mode") == "kernel" else 1


def expected_per_name(exp, F, ctx=None):
    """Kernel trace records per kernel name: one per pass for each replayed dispatch, one for every other dispatch.
    Replayed are the dispatches the kernel filters select (include and exclude regex, iteration range per kernel:
    tool.cpp kernel_replay_pass_count_callback returns 1 for the others), except
    NO_REPLAY_KERNELS. Renamed kernels split their original kernel's launches in program order (FEAT_RENAMED order)."""
    p = kernel_replay_passes(F)
    renamed = "kernel_rename" in F
    ref = exp["renamed"] if renamed else exp["kernels"]
    if p == 1:
        return dict(ref)
    ctx = ctx or {}
    orig = exp.get("original", {}) if renamed else {}
    ranges = parse_ranges(F.get("iteration_range"))
    done, out = collections.Counter(), {}
    for k, n in ref.items():
        o = orig.get(k, k)
        first, done[o] = done[o], done[o] + n
        if (
            k in NO_REPLAY_KERNELS
            or o in NO_REPLAY_KERNELS
            or (ctx.get("include_on") and not re.search(ctx["include"], o))
            or (ctx.get("exclude_on") and re.search(ctx["exclude"], o))
        ):
            out[k] = n
            continue
        sel = sum(1 for i in range(first + 1, first + n + 1) if any(a <= i <= b for a, b in ranges)) if ranges else n
        out[k] = n + (p - 1) * sel
    return out


def replayed_total(exp, F, ctx=None):
    return sum(expected_per_name(exp, F, ctx).values())


def _int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


# Without feat_app's COPY_ENQUEUE line (an older program) the kernel rows bound the copy loop: feat_app enqueues its
# 600 async copies right after its compute phase synchronizes. Under MX5's options plus a HIP runtime trace the loop
# took 11.5-13.3 ms on MI325X and MI350X and 4.9-5.6 ms on Strix Halo (8-10 runs each); the enqueue window placed
# without HIP API records ends about twice that after the last k_compute (or at the first k_scratch, if earlier); GPUs
# not measured get the longer bound
COPY_ENQUEUE_BOUND_MS = {"gfx1151": 12}
COPY_ENQUEUE_BOUND_DEFAULT_MS = 25


def copy_enqueue_bound_ns() -> int:
    return COPY_ENQUEUE_BOUND_MS.get(hw().get("gfx", ""), COPY_ENQUEUE_BOUND_DEFAULT_MS) * 1_000_000


COPY_ENQUEUE_RE = re.compile(r"^COPY_ENQUEUE begin_ns=(\d+) end_ns=(\d+)", re.M)


def period_copy_calls(o, ctx) -> int | None:
    """Evidence that feat_app's copies were made while a collection window was on, for the copy cell under a period:
    with HIP API records, the HIP copy calls (hipMemcpy*) that lie wholly inside a window; without them, 1 or 0 for
    whether the copies' enqueue window overlaps a window's core: feat_app's own COPY_ENQUEUE line (its copy loop on
    the records' clock) when its output has one, else placed by the records (the copy rows when present, else from the
    last k_compute end before the first k_scratch to at most copy_enqueue_bound_ns() later, cut at the first k_scratch).
    None without a window log, or without HIP API records and a placeable phase (a copy
    record then stays required). A copy record is not required only when this is 0. The evidence (placed phase,
    windows it overlaps, which records placed it) is kept in ctx["_period_copy_evidence"]."""
    if "_period_copy_calls" not in ctx:
        log_path = period_check.find_log(ctx["run_dir"])
        wins = period_check.parse_log(log_path.read_text(errors="replace")) if log_path else []
        _fmt, api, gpu, _p = period_records(o, ctx["formats"]) if wins else (None, [], [], None)
        n, phase, by = None, None, ""
        if any(a.name.startswith("hip") for a in api):
            calls = [a for a in api if a.name.startswith("hipMemcpy")]
            n = sum(1 for a in calls if period_check.in_core(wins, a.start, a.end))
            phase, by = (
                ((min(a.start for a in calls), max(a.end for a in calls)), f"HIP copy calls ({n} inside a window core)")
                if calls
                else (None, "not placed: no HIP copy call recorded")
            )
        elif wins:
            lines = [(int(a), int(b)) for a, b in COPY_ENQUEUE_RE.findall(ctx.get("_runlog", ""))]
            if lines:
                # several processes: their copy loops together
                phase = (min(a for a, _ in lines), max(b for _, b in lines))
                by = "feat_app's COPY_ENQUEUE line (its copy loop)" + (f" x{len(lines)}" if len(lines) > 1 else "")
            else:
                phase, by = copy_enqueue_window([g for g in gpu if g.kind == "copy"], kernel_spans(o, ctx["formats"]))
            n = None if phase is None else int(overlaps_core(wins, *phase))
        ctx["_period_copy_calls"] = n
        ctx["_period_copy_evidence"] = copy_evidence(wins, phase, by)
    return ctx["_period_copy_calls"]


def copy_enqueue_window(copies, spans) -> tuple[tuple[int, int] | None, str]:
    """((start, end) of the copies' enqueue window, which records placed it) without HIP API records: the copy rows'
    own span when there are any (their execution starts); else the last k_compute end before the first k_scratch to at
    most copy_enqueue_bound_ns() later, cut at the first k_scratch start, and only when every phase_compute k_compute
    has a row (a missing last row would move the window before the copies); (None, why) when it cannot be placed."""
    starts = [g.start for g in copies if g.start is not None]
    if starts:
        return (min(starts), max(starts)), "copy rows (execution starts)"
    bounds = copy_phase(spans)
    if bounds is None:
        return None, "not placed: no k_compute row before a k_scratch row"
    a, b = bounds
    want = FEAT_RENAMED["phase_compute"]
    seen = sum(1 for n, s, _ in spans if "k_compute" in n and s < b)
    if seen < want:
        return None, f"not placed: {seen} of {want} k_compute rows before the first k_scratch"
    bound = copy_enqueue_bound_ns()
    return (a, min(b, a + bound)), (
        f"kernel rows: last k_compute end + at most {bound // 1_000_000} ms enqueue window"
        + (" (cut at the first k_scratch)" if b < a + bound else "")
    )


def copy_evidence(wins, phase, by: str) -> str:
    """'copy phase <start>..<end> ms after the first window opened, placed by <records>; overlaps windows
    [<start>..<end>, ...]', times in ms from the first window's start (the run's window log)."""
    if not wins:
        return "no window log"
    t0 = wins[0].on
    ms = lambda t: f"{(t - t0) / 1e6:.1f}"  # noqa: E731
    if phase is None:
        return f"copy phase {by or 'not placed'}"
    m = period_check.CORE_MARGIN_NS
    hit = [w for w in wins if phase[0] < (w.off - m if w.off is not None else float("inf")) and phase[1] > w.on + m]
    ws = ", ".join(f"{ms(w.on)}..{ms(w.off) if w.off is not None else 'end'}" for w in hit[:4]) or "none"
    more = f", +{len(hit) - 4} more" if len(hit) > 4 else ""
    return (
        f"copy phase {ms(phase[0])}..{ms(phase[1])} ms after the first window opened, placed by {by}; overlaps windows "
        f"[{ws}{more}]"
    )


def kernel_spans(o, fmts) -> list[tuple[str, int, int]]:
    """(kernel name, start, end) of the kernel records of the first format that has them (rocpd, then the CSV kernel
    trace, then CSV counter rows; counter collection writes kernel rows without a kernel trace)."""
    if "rocpd" in fmts and o.dbs:
        rows = [
            (str(n), int(s), int(e))
            for n, s, e in o.rows_sql("select name, start, end from kernels")
            if s is not None and e is not None
        ]
        if rows:
            return rows
    for suffix in ("kernel_trace.csv", "counter_collection.csv"):
        rows = []
        for r in o.csv(suffix):
            s, e = _int(r.get("Start_Timestamp")), _int(r.get("End_Timestamp"))
            if s is not None and e is not None:
                rows.append((r.get("Kernel_Name", ""), s, e))
        if rows:
            return rows
    return []


def copy_phase(spans) -> tuple[int, int] | None:
    """(start, end) of feat_app's copy phase: from the end of the last recorded k_compute before the first recorded
    k_scratch to that k_scratch's start (the copy and allocation phases lie between them); None without both."""
    scratch = [s for n, s, _ in spans if "k_scratch" in n]
    if not scratch:
        return None
    first = min(scratch)
    compute = [e for n, s, e in spans if "k_compute" in n and s < first]
    if not compute:
        return None
    return max(compute), first


def overlaps_core(wins, a: int, b: int) -> bool:
    """[a, b] overlaps the core of a collection window (between its start call returning and its stop call, with the
    same margins as ``period_check.in_core``)."""
    m = period_check.CORE_MARGIN_NS
    return any(a < (w.off - m if w.off is not None else float("inf")) and b > w.on + m for w in wins)


def period_records(o, fmts):
    """(format, API records, GPU records, counter dispatch ids or None) for the period oracle, from the first requested
    format of rocpd, CSV, JSON."""
    pc = period_check
    if "rocpd" in fmts and o.dbs:
        api = [
            pc.Api(sid, tid, s, e, n, c or "", ps or None)
            for sid, tid, s, e, n, c, ps in o.rows_sql(
                "select stack_id, tid, start, end, name, category, parent_stack_id from regions"
            )
        ]
        gpu = [
            pc.Gpu("kernel", s, sid, did)
            for s, sid, did in o.rows_sql("select start, stack_id, dispatch_id from kernels")
        ]
        gpu += [pc.Gpu("copy", s, sid) for s, sid in o.rows_sql("select start, stack_id from memory_copies")]
        pmc = o.rows_sql("select dispatch_id, min(start) from pmc_events group by dispatch_id")
        gpu += [pc.Gpu("pmc", s, None, did) for did, s in pmc]
        return "rocpd", api, gpu, [d for d, _ in pmc] if pmc else None
    if "csv" not in fmts:
        return period_records_json(o)
    api = []
    for f in o.files:
        if f.suffix == ".csv" and f.name.endswith("_api_trace.csv"):
            for r in csv_rows(f, newline=""):
                cid, tid, s, e = (
                    _int(r.get(k)) for k in ("Correlation_Id", "Thread_Id", "Start_Timestamp", "End_Timestamp")
                )
                if None not in (cid, tid, s, e):
                    api.append(pc.Api(cid, tid, s, e, r.get("Function", ""), r.get("Domain", "")))
    gpu = [
        pc.Gpu("kernel", _int(r["Start_Timestamp"]), _int(r.get("Correlation_Id")), _int(r.get("Dispatch_Id")))
        for r in o.csv("kernel_trace.csv")
    ]
    gpu += [
        pc.Gpu("copy", _int(r["Start_Timestamp"]), _int(r.get("Correlation_Id")))
        for r in o.csv("memory_copy_trace.csv")
    ]
    rows = o.csv("counter_collection.csv")
    ids = sorted({d for d in (_int(r.get("Dispatch_Id")) for r in rows) if d is not None})
    first = {}
    for r in rows:
        d, s = _int(r.get("Dispatch_Id")), _int(r.get("Start_Timestamp"))
        if d is not None and s is not None:
            first[d] = min(s, first.get(d, s))
    gpu += [pc.Gpu("pmc", first[d], None, d) for d in ids if d in first]
    return "csv", api, [g for g in gpu if g.start is not None], ids or None


def period_records_json(o):
    """period_records from the JSON output: names from its string table, ids from correlation_id (internal: the
    record, ancestor: the call it is nested in)."""
    pc = period_check
    api, gpu = [], []
    for t in o.json:
        kinds = (t.get("strings") or {}).get("buffer_records") or []
        for key, recs in (t.get("buffer_records") or {}).items():
            for r in recs or []:
                cid = r.get("correlation_id") or {}
                s, rid = r.get("start_timestamp"), cid.get("internal")
                if s is None:
                    continue
                if key.endswith("_api"):
                    k, op = r.get("kind", 0), r.get("operation", 0)
                    kind = kinds[k] if 0 <= k < len(kinds) else {}
                    ops = kind.get("operations") or []
                    name = ops[op] if 0 <= op < len(ops) else ""
                    api.append(
                        pc.Api(
                            rid,
                            r.get("thread_id", 0),
                            s,
                            r.get("end_timestamp", s),
                            name,
                            kind.get("kind", ""),
                            cid.get("ancestor") or None,
                        )
                    )
                elif key == "kernel_dispatch":
                    gpu.append(pc.Gpu("kernel", s, rid, (r.get("dispatch_info") or {}).get("dispatch_id")))
                elif key == "memory_copy":
                    gpu.append(pc.Gpu("copy", s, rid))
    return "json", api, gpu, None


# A known-defect key for counter rows that --collection-period does not window (MX5: every dispatch has counter rows,
# also outside the windows; on some GPUs rows start before the first window); its issue is filed. It covers only the
# counter-derived checks (the cut of the counter records, the counter rows outside the windows, and the kernel records
# outside them when no kernel trace was requested: those are written by counter collection), never a copy record or a
# traced kernel outside the windows.
PERIOD_COUNTER_KEY = "collection_period_counters_not_windowed"
PERIOD_COUNTER_KEY_FILED = True


def period_known(name, primary, kernels_from_counters=False):
    """The known key of one period check: PERIOD_COUNTER_KEY for the counter-derived checks once filed, else ''.
    kernels_from_counters: no kernel trace was requested, so the kernel records come from counter collection."""
    counter = (
        name == "collection_period_gpu_outside_pmc"
        or (name == "collection_period_cut" and primary == "pmc")
        or (name == "collection_period_gpu_outside_kernel" and kernels_from_counters)
    )
    return PERIOD_COUNTER_KEY if PERIOD_COUNTER_KEY_FILED and counter else ""


# domains whose records the work inside the collection-period windows always makes (see check_feat)
PERIOD_REQUIRED = frozenset({"kernel", "copy", "hip_runtime", "hsa_core", "hsa_amd"})


def check_period(o, ctx, ch, want):
    """--collection-period: the windows from the run's own window log (ROCPROF_COLLECTION_PERIOD_TESTING) cut feat_app's
    work; records outside them are absent and records inside are complete (period_check)."""
    feats, exp = ctx["features"], ctx["wl"].expect
    log_path = period_check.find_log(ctx["run_dir"])
    wins = period_check.parse_log(log_path.read_text(errors="replace")) if log_path else []
    if not wins:
        ch.skip("collection_period_windows", "no_window_log(ROCPROF_COLLECTION_PERIOD_TESTING_not_honoured)")
        return
    fmt, api, gpu, pmc_ids = period_records(o, ctx["formats"])
    # the kernel filters select counter collection, thread trace and kernel replay, not the kernel trace
    # (rocprofv3-cli-options.rst): every dispatch inside the windows has its kernel record
    filt = ctx.get("include_on") or ctx.get("exclude_on")
    primary = "kernel" if "kernel" in want else ("pmc" if "pmc" in feats else "copy")
    full = {"kernel": sum(exp["kernels"].values()), "pmc": sum(exp["kernels"].values()), "copy": exp["copies"]}[primary]
    nodes = exp["kernels"]["k_graph"] // exp["graph_launches"]
    launch_counts = {"hipLaunchKernel": {1}, "hipGraphLaunch": {nodes}}
    results = period_check.judge(
        wins,
        api,
        gpu,
        full=full,
        primary=primary,
        launch_counts=launch_counts if "kernel" in want and "hip_runtime" in want else None,
        pmc_ids=pmc_ids if primary == "kernel" and "pmc" in feats else None,
        holes_judged=not (filt and primary == "pmc"),
    )
    from_pmc = "kernel" not in want and "pmc" in feats
    for name, ok, detail in results:
        if from_pmc and name == "collection_period_gpu_outside_kernel":
            detail += " (written by counter collection: no kernel trace requested)"
        ch.add(f"{name}_{fmt}", ok, detail, period_known(name, primary, from_pmc))


# rocprofiler-sdk's warning on RDNA without KFD profiler interface v2 when the GPU performance level is 'auto' (it
# prints the level it read; at 'manual' or another level the GRBM check stays judged)
PERF_LEVEL_AUTO = re.compile(r"force_performance_level='auto'\. Set it to 'profile_standard'")


def grbm_check(ch, busy, runlog):
    """pmc_grbm_positive: every dispatch's GRBM_GUI_ACTIVE above 0. Zeros in a run whose console has rocprofiler-sdk's
    perf-level warning for 'auto' are documented (without KFD profiler interface v2, RDNA counters need the GPU
    performance level profile_standard: perfmon clock gating at 'auto'): reported, not judged."""
    if not busy:
        return
    zero = sum(1 for b in busy if b <= 0)
    if zero and PERF_LEVEL_AUTO.search(runlog or ""):
        REPORTED.append(
            f"pmc_grbm_positive: {zero} of {len(busy)} dispatches read GRBM_GUI_ACTIVE 0 at GPU performance level "
            "'auto' (the SDK's warning asks for profile_standard; documented counter clock gating, not judged)"
        )
        ch.add("pmc_grbm_positive", True, f"zero={zero} at perf level auto (documented, reported)")
        return
    ch.add("pmc_grbm_positive", not zero, f"zero={zero}")


def check_feat(o, ctx, ch, runlog):  # noqa: C901 - one block per feature, in the order of the catalog
    """Checks for the single-GPU programs with known counts (feat_app, mpi_app ranks, hipfile, rccl, omp, decode)."""
    feats, exp, fmts, wl = ctx["features"], ctx["wl"].expect, ctx["formats"], ctx["wl"].name
    # benchmark mode measures the profiler's own cost; records are not the point (disabled-sdk-contexts writes none)
    if "benchmark_mode" in feats:
        n = len(o.csv("kernel_trace.csv"))
        ch.add("benchmark_mode_output", n in (0, sum(exp["kernels"].values())), f"{n} kernel records")
        return
    period = "collection_period" in feats
    want = set()
    for f in feats:
        want |= set(FEATURE_DOMAINS.get(f, []))
    want &= WL_DOMAINS.get(wl, set())
    want &= RUN_DOMAINS.get(ctx.get("run_name"), want)
    if "selected_regions" in feats:
        want -= {"hip_runtime", "hip_compiler", "hsa_core", "hsa_amd"}
    # every requested record format was written and can be read (a missing format would otherwise skip its checks)
    if want:
        for fmt in [f for f in fmts if f in ("csv", "json", "rocpd")]:
            ch.add(
                f"output_{fmt}",
                o.has_format(fmt),
                ",".join(o.errors)[:160] or ("present" if o.has_format(fmt) else "missing"),
                ctx.get("known_abort", ""),
            )
    # per domain and format: records present (exact where the workload knows the count)
    for dom in sorted(want):
        counts = domain_counts(o, dom, [f for f in fmts if f in ("csv", "json", "rocpd")])
        for fmt, n in counts.items():
            key = (dom, fmt)
            if key in NOT_IN_FORMAT:
                continue
            if key in ROCPD_ONLY:
                ch.arm(ROCPD_ONLY[key])
            if key in ROCPD_ONLY and not n:
                w = names_domain_warning(runlog, dom, fmt)
                ch.add(
                    f"{dom}_{fmt}_runtime_warning",
                    w,
                    f"{n or 0} records (documented rocpd-only); a warning naming " f"{dom}: {'yes' if w else 'none'}",
                    ROCPD_ONLY[key],
                )
                continue
            if n is None:
                ch.add(f"{dom}_{fmt}", False, "query_failed")
                continue
            exact = None
            if wl.startswith("feat_app") and not period:
                exact = {
                    "kernel": replayed_total(exp, feats, ctx),
                    "copy": exp["copies"],
                    "marker": exp["markers"],
                    "graph": exp["graph_launches"],
                    "event": exp["hip_events"],
                }.get(dom)
            ok = n > 0 if exact is None else n == exact
            if dom == "alloc" and wl.startswith("feat_app") and not period:
                ok = n >= exp["allocs_min"]
            detail = f"{n}" + (f"/{exact}" if exact is not None else "")
            if "minimum_output_data" in feats and fmt == "csv" and dom != "kernel" and n == 0:
                # the tool writes a domain's CSV only when that domain's data reaches the limit (tool.cpp
                # generate_csv per buffer); the database holds every domain (judged exactly in its own cell)
                written = any(f.suffix == ".csv" and DOMAINS[dom][0] and DOMAINS[dom][0] in f.name for f in o.files)
                ok = not written and counts.get("rocpd") is not None
                detail = f"0, CSV file {'written' if written else 'not written'} (--minimum-output-data); " + (
                    f"rocpd {counts['rocpd']}" if counts.get("rocpd") is not None else "no rocpd output to judge"
                )
            if period and key not in KNOWN_GAPS:
                # what falls inside the windows depends on timing: the period oracle judges the reference format's
                # records; the work inside the windows makes kernel, copy, HIP runtime and HSA API records, so those
                # domains must have some in every format; every other format must hold the same kernel and copy count
                # (one per dispatch or copy in every format; the API and allocation domains are grouped differently
                # per format). The other domains (KFD, page faults, scratch, allocations, markers, graphs, events,
                # the compiler API) can all fall outside the windows: report-only
                ref_fmt = next((f for f in ("rocpd", "csv", "json") if counts.get(f) is not None), fmt)
                ref = counts.get(ref_fmt)
                required = dom in PERIOD_REQUIRED
                why_not, evid = "", ""
                if dom == "copy" and required:
                    ctx.setdefault("_runlog", runlog)
                    calls = period_copy_calls(o, ctx)
                    evid = f"; {ctx['_period_copy_evidence']}" if ctx.get("_period_copy_evidence") else ""
                    if calls == 0:
                        # feat_app's copies come in one phase, which can fall wholly outside the windows
                        required, why_not = False, " (no copy call or copy phase inside a window: not required)"
                ok = n == ref if fmt != ref_fmt and dom in ("kernel", "copy") else (n > 0 or not required)
                detail = (
                    f"{n} recorded under the period"
                    + ("" if fmt == ref_fmt else f" ({ref_fmt}: {ref})")
                    + (why_not or ("" if required else " (report-only under a period)"))
                    + evid
                )
                if evid:
                    ctx.setdefault("_period_copy_cell", f"{fmt}: {detail}")
            # thread trace in the same run: SPM covers only each kernel's first launch (the counters' first-launch
            # filter)
            spm_att = (
                "spm_first_launch_only" if dom == "spm" and "att" in feats and not feats.get("iteration_range") else ""
            )
            ch.add(f"{dom}_{fmt}", ok, detail, KNOWN_GAPS.get(key, "") or spm_att)
    if period and wl.startswith("feat_app"):
        check_period(o, ctx, ch, want)
    kl = kernel_list(o, exp) if "kernel" in want or any(k in feats for k in ("pmc", "att")) else []
    # kernels per name (and the renamed names)
    if wl.startswith("feat_app") and "kernel" in want and kl and not period:
        got = collections.Counter(k for _, k, _, _ in kl)
        ref = expected_per_name(exp, feats, ctx)
        bad = {k: f"{got.get(k, 0)}/{v}" for k, v in ref.items() if got.get(k, 0) != v}
        ch.add("kernels_per_name", not bad, ",".join(f"{k}:{v}" for k, v in bad.items()) or "exact")
    if feats.get("replay_mode") == "kernel" and wl.startswith("feat_app"):
        ch.add(
            "kernel_replay_graph_warning",
            "HIP graph launches are not supported" in runlog,
            "warn-once for graph launches",
        )
    names = [r.get("Kernel_Name", "") for r in o.csv("kernel_trace.csv")] or [
        r[0] for r in o.rows_sql("select name from kernels")
    ]
    ours = [n for n in names if any(k in n for k in ("k_compute", "k_scratch", "k_graph", "k_managed"))]
    if "truncate" in feats and ours:
        ch.add("truncated_names", all("(" not in n for n in ours), ours[0][:40])
    if "mangled" in feats and ours:
        ch.add("mangled_names", all(n.startswith("_Z") for n in ours), ours[0][:40])
    # counters
    if "pmc" in feats:
        cc = o.csv("counter_collection.csv")
        if not cc and o.dbs:
            cc = [
                dict(Dispatch_Id=str(d), Counter_Name=c, Counter_Value=str(v))
                for d, c, v in o.rows_sql("select dispatch_id, counter_name, counter_value from pmc_events")
            ]
        if not cc and o.json:
            cc = []
            for t in o.json:
                for r in t.get("callback_records", {}).get("counter_collection", []):
                    did = r.get("dispatch_data", {}).get("dispatch_info", {}).get("dispatch_id")
                    for rec in r.get("records", []):
                        cc.append(
                            dict(
                                Dispatch_Id=str(did),
                                Counter_Name=str(rec.get("counter_id")),
                                Counter_Value=str(rec.get("value")),
                            )
                        )
        by = collections.defaultdict(dict)
        unparsed = 0
        for r in cc:  # CSV has one row per dispatch and counter; rocpd and JSON one per hardware instance: sum them
            try:
                did, val = int(float(r["Dispatch_Id"])), float(r["Counter_Value"])
            except (KeyError, TypeError, ValueError):
                unparsed += 1
                continue
            v = by[did]
            v[r["Counter_Name"]] = v.get(r["Counter_Name"], 0.0) + val
        ch.add("pmc_rows", bool(by) and not unparsed, f"{len(by)} dispatches, unparsed rows={unparsed}")
        if kl and wl.startswith("feat_app") and not period:
            sel = selection(kl, ctx, first_only=False)
            got = set(by)
            known = "pmc_first_launch_only" if "att" in feats and not feats.get("iteration_range") else ""
            ch.add(
                "pmc_dispatch_selection",
                got == sel,
                f"{len(got)}/{len(sel)} missing={len(sel - got)} extra={len(got - sel)}",
                known,
            )
        if kl and wl.startswith("feat_app"):  # inside the collection windows too: every recorded dispatch is exact
            waves = {d: w for d, _, w, _ in kl}
            judged = sum(1 for d, v in by.items() if "SQ_WAVES" in v and waves.get(d) is not None)
            asked = any("SQ_WAVES" in g for g in pmc_groups(feats.get("pmc"), feats))
            wrong, preempted, detail = sq_waves_off(by, waves, restored_counter() or "SQ_WAVES_RESTORED")
            sporadic = sq_waves_sporadic(ctx.get("cid"), hw().get("gfx"), len(wrong), judged)
            if ctx.get("cid") in SQ_WAVES_SPORADIC_COMBOS and str(hw().get("gfx")).startswith("gfx1151"):
                ch.arm(SQ_WAVES_SPORADIC_KEY)
            ch.add(
                "pmc_sq_waves_exact",
                not wrong and (judged or not asked or not by),
                f"wrong={len(wrong)}/{judged}{detail}",
                "sq_waves_sporadic_miscount" if sporadic else "",
            )
            if preempted:
                REPORTED.append(
                    f"pmc_sq_waves_exact: {len(preempted)} dispatch(es) preempted while counting (SQ_WAVES minus the "
                    "restored waves equals the dispatch's waves; not counted as wrong)"
                )
        grbm_check(ch, [v["GRBM_GUI_ACTIVE"] for v in by.values() if "GRBM_GUI_ACTIVE" in v], runlog)
        groups = pmc_groups(feats.get("pmc"), feats)
        if len(groups) > 1 and kl:
            once = {
                d
                for d, k, _, _ in kl
                if k in (NO_REPLAY_KERNELS if feats.get("replay_mode") == "kernel" else GRAPH_KERNELS)
            }
            allc = {c for g in groups for c in g}
            both = [d for d, v in by.items() if d not in once and not allc <= set(v)]
            ch.add("pmc_all_groups_per_dispatch", not both, f"replayed dispatches missing a group={len(both)}")
            if feats.get("replay_mode") == "kernel" and once & set(by):
                g1 = sum(1 for d in once & set(by) if set(by[d]) == set(groups[0]))
                ch.add(
                    "pmc_unreplayed_dispatches_first_group_only",
                    g1 == len(once & set(by)),
                    f"{g1}/{len(once & set(by))} (graph launches and managed-memory dispatches run once)",
                )
        if "extra_counters" in feats:
            x2 = [(v["SQ_WAVES"], v["TEST_WAVES_X2"]) for v in by.values() if "SQ_WAVES" in v and "TEST_WAVES_X2" in v]
            ch.add("extra_counter_derived", x2 and all(b == 2 * a for a, b in x2), f"{len(x2)} dispatches")
    # thread trace
    if "att" in feats:
        att = [f for f in o.files if f.suffix == ".att"]
        dids = {int(m.group(1)) for f in att for m in [re.search(r"_(\d+)\.att$", f.name)] if m}
        ch.add(
            "att_outputs",
            bool(att),
            f"{len(att)} files, {len(dids)} dispatches",
            "att_no_intercept_all_se" if "att_no_intercept" in feats else "",
        )
        if kl and wl.startswith("feat_app") and not period and "att_consecutive" not in feats:
            sel = selection(kl, ctx, first_only=True)
            ch.add(
                "att_dispatch_selection",
                dids == sel,
                f"{len(dids)}/{len(sel)} missing={len(sel - dids)} extra={len(dids - sel)}",
            )
        if "att_no_detail" not in feats and att:
            ch.add("att_decoded", any("ui_output_agent" in str(f) for f in o.files), "decoder output")
        if "att_buffer_size" in feats and feats["att_buffer_size"] == "16 MB":
            ok, detail = att_buffer_loss_reported(runlog)
            ch.add("att_buffer_loss_reported", ok, detail, "att_buffer_loss_unreported")
    # PC sampling and SPM
    if "pcs_beta" in feats and kl:
        pcs = [r for x in o.files if x.name.startswith("run") and "pc_sampling" in x.name for r in csv_rows(x)]
        if pcs:
            known_d = {d for d, _, _, _ in kl}
            ok_d = sum(1 for r in pcs if r.get("Dispatch_Id", "").isdigit() and int(r["Dispatch_Id"]) in known_d)
            ch.add("pcs_samples_map_to_dispatches", ok_d >= 0.99 * len(pcs), f"{ok_d}/{len(pcs)}")
    # summaries and statistics
    if "stats" in feats and "csv" in fmts:
        ch.add("stats_files", any(f.name.endswith("_stats.csv") for f in o.files), "")
    if any(k in feats for k in ("summary", "summary_per_domain", "summary_groups")):
        dest = feats.get("summary_output_file") if "summary_output_file" in feats else "stderr"
        if dest == "file":
            cand = {
                Path(p) for p in glob.glob(str(ctx["run_dir"]) + "/**/summary*", recursive=True) if Path(p).is_file()
            }
            txt = "\n".join(f.read_text(errors="replace") for f in cand)
            ch.add("summary_file", "SUMMARY" in txt, f"{len(cand)} files")
            ch.add(
                "summary_file_at_given_path",
                Path(summary_file(ctx)).exists(),
                ",".join(str(f.relative_to(ctx["run_dir"])) for f in cand)[:120] or "none",
                "summary_output_path",
            )
        else:
            txt = runlog
            ch.add("summary_on_console", "SUMMARY" in txt, dest)
        if "summary_units" in feats:
            ch.add("summary_units", f"({feats['summary_units']})" in txt, feats["summary_units"])
        if "summary_groups" in feats:
            # the group table is named after the grouped domains that have records (generateStats.cpp): inside
            # collection windows a domain can have none
            names = [
                col
                for dom, col in (("kernel", "KERNEL_DISPATCH"), ("copy", "MEMORY_COPY"))
                if not period or any(domain_counts(o, dom, [f for f in fmts if f in ("csv", "json", "rocpd")]).values())
            ]
            head = " + ".join(names) + " SUMMARY"
            ch.add("summary_groups", bool(names) and head in txt, f"group table '{head}'")
    if "output_config" in feats:
        ch.add("output_config_file", any(f.name.endswith("config.json") for f in o.files), "")
    if "agent_index" in feats and "csv" in fmts:
        ids = {r.get("Agent_Id", "") for r in o.csv("kernel_trace.csv")}
        agents = [a for a in o.csv("agent_info.csv") if a.get("Agent_Type") == "GPU"]
        g = GPUS[ctx["gpu"]]
        want_id = {"absolute": f"Agent {g['node']}", "type-relative": f"GPU {g['index']}"}.get(feats["agent_index"])
        if feats["agent_index"] == "relative":
            want_id = next((f"Agent {a['Logical_Node_Id']}" for a in agents if int(a["Node_Id"]) == g["node"]), None)
        if ids:
            ch.add("agent_index_ids", ids == {want_id}, ",".join(sorted(ids)) + f" want {want_id}")
    if "minimum_output_data" in feats and "csv" in fmts:
        small = [x for x in ("marker_api_trace.csv",) if o.has_csv(x)]
        ch.add("minimum_output_data", o.has_csv("kernel_trace.csv") and not small, f"small_files_written={small}")
    if "preload" in feats:
        ch.add("preload_loaded", "PRELOAD_PROBE_LOADED" in runlog, "")
    if "pftrace" in fmts and feats.get("perfetto_backend") == "system" and not ctx.get("perfetto_daemon"):
        # documented precondition (rocprofv3-io-options.rst:179: "system mode requires starting traced and perfetto
        # daemons"); without traced on this host the system backend's output is not judged
        for name in ("pftrace_file", "pftrace_kernels"):
            ch.skip(name, "perfetto_daemons_not_running(traced_not_found)")
    elif "pftrace" in fmts:
        ch.add(
            "pftrace_file", bool(o.pftrace) and all(f.stat().st_size > 0 for f in o.pftrace), f"{len(o.pftrace)} files"
        )
        if o.pftrace and wl.startswith("feat_app") and "kernel" in want and not period:
            readable = pftrace_readable(o.pftrace[0])
            if readable is None:
                ch.skip("pftrace_kernels", "no_trace_processor(set_TRACE_PROCESSOR)")
            elif not readable:
                ch.add(
                    "pftrace_kernels",
                    False,
                    "the trace processor could not read the file",
                    "perfetto_small_buffer_loss" if feats.get("perfetto_fill_policy") == "ring_buffer" else "",
                )
            else:
                r = trace_query.pftrace_kernels(str(o.pftrace[0]), "k_%")
                n = r.get("count")
                total = sum(v for k, v in exp["kernels"].items() if k.startswith("k_"))
                known = (
                    "perfetto_small_buffer_loss"
                    if feats.get("perfetto_buffer_size") == "2 MB" or feats.get("perfetto_shmem_hint") == "4 KB"
                    else ""
                )
                ch.add("pftrace_kernels", n == total, f"{n}/{total} loss={r.get('data_loss')}", known)
    if "otf2" in fmts:
        ch.add("otf2_files", bool(o.otf2), f"{len(o.otf2)} files")
    # library workloads: exact API counts
    if wl == "hipfile_app" and "hipfile_trace" in feats and o.dbs:
        got = dict(o.rows_sql("select name, count(*) from regions where category like 'HIPFILE%' group by name"))
        bad = {k: got.get(k, 0) for k, v in exp["hipfile"].items() if got.get(k, 0) != v}
        ch.add("hipfile_calls_exact", not bad, ",".join(f"{k}:{v}" for k, v in bad.items()) or "exact")
    if wl == "rocshmem_app" and "rocshmem_trace" in feats and o.dbs:
        # the demo calls every function of rocSHMEM's host-stream API table (9 or 11, depending on the rocSHMEM version)
        per = []
        for db in o.dbs:
            try:
                per.append(
                    dict(
                        db.execute(
                            "select name, count(*) from regions where category like 'ROCSHMEM%' group by name"
                        ).fetchall()
                    )
                )
            except sqlite3.Error:
                per.append({})
        ok = len(per) == exp["ranks"] and all(len(p) >= 9 for p in per) and all(p == per[0] for p in per)
        ch.add(
            "rocshmem_functions_per_rank",
            ok,
            f"{len(per)} rank databases, functions per rank {[len(p) for p in per]}, "
            f"calls {sum(sum(p.values()) for p in per)}" + ("" if all(p == per[0] for p in per) else ", ranks differ"),
        )
    if wl == "rccl_app" and "rccl_trace" in feats and o.dbs:
        got = dict(o.rows_sql("select name, count(*) from regions where category like 'RCCL%' group by name"))
        ch.add(
            "rccl_allreduce_exact",
            got.get("ncclAllReduce", 0) == exp["allreduce"],
            f"{got.get('ncclAllReduce', 0)}/{exp['allreduce']}",
        )
        nk = sum(1 for _, k, _, _ in kl if k.startswith("ncclDevKernel"))
        if kl:
            ch.add(
                "rccl_one_kernel_per_allreduce",
                nk == exp["allreduce"],
                f"{nk} ncclDevKernel dispatches / {exp['allreduce']} calls",
            )
        ch.add(
            "rccl_group_start_exact",
            got.get("ncclGroupStart", 0) == exp["group_start"],
            f"{got.get('ncclGroupStart', 0)}/{exp['group_start']}",
        )
    if wl == "omp_app" and kl:
        n = sum(1 for _, k, _, _ in kl if "omp_offloading" in k)
        ch.add("omp_target_kernels", n == exp["omp_kernels"], f"{n}/{exp['omp_kernels']}")
    if wl == "kokkos_app":
        regions = (
            o.sql("select count(*) from regions where category like 'MARKER%'")
            if o.dbs
            else len(o.csv("marker_api_trace.csv"))
        )
        ch.add("kokkos_regions", (regions or 0) > 0, f"{regions}")
        kn = [k for _, k, _, _ in kl]
        ch.add("kokkos_kernel_rename", kn and sum(1 for k in kn if "Kokkos::" not in k) > 0, f"{len(kn)} kernels")


def check_mgpu(o, ctx, ch):
    """combo_mgpu: combo_check.py with the expectations of the combination."""
    feats, e = ctx["features"], ctx["wl"].expect
    n, regions = e["n"], "selected_regions" in feats
    exp = {"gpus": n, "dispatches": 6 if regions else 18}
    if "memory_copy_trace" in feats:
        exp["copies"] = 2 if regions else 4
    if "pmc" in feats:
        exp.update(pmc=6 if regions else 18, waves=9728)
    if "att" in feats:
        exp.update(att_gpus=ctx["att_gpus"])
        if regions or "att_consecutive" in feats:
            exp.update(att_device=1, att_kernels=["A", "B", "V", "G2", "O", "G1"])
    if "pcs_beta" in feats:
        exp["pcs"] = 1
    r = subprocess.run(
        [sys.executable, str(HERE / "combo_check.py"), str(o.d), json.dumps(exp)], capture_output=True, text=True
    )
    line = (r.stdout.strip().splitlines() or ["bad=checker_failed"])[-1]
    bad = line.rsplit("bad=", 1)[-1]
    known = (
        "pmc_first_launch_only"
        if bad == "pmc_dispatch_count" and "att" in feats and not feats.get("iteration_range")
        else ""
    )
    ch.add("combo_check", bad == "-", line[-300:], known)


def check_mpi(o, ctx, ch, runlog):
    feats = ctx["features"]
    kts = [f for f in o.files if f.name.endswith("kernel_trace.csv")]
    ranks = feats.get("profile_mpi_ranks") or "0-1"
    want = len(parse_ranges(ranks)) if "-" not in ranks else 2
    ch.add("mpi_profiled_ranks", len(kts) == want, f"{len(kts)} kernel traces, want {want} ({ranks})")
    m = dict(re.findall(r"RANKMAP pid=(\d+) custom=(\d+)", runlog))
    if kts and "mpi_rank_var" in feats:
        names = [f.name for f in kts]
        good = all(
            any(f"_{m.get(p, '?')}_{p}_" in nm or nm.startswith(f"run_{m.get(p, '?')}_{p}") for p in m) for nm in names
        )
        ch.add("mpi_custom_rank_in_name", good and m, f"{names[:2]} map={m}")
    total = sum(FEAT_KERNELS.values())
    for f in kts:
        n = len(csv_rows(f))
        ch.add(f"mpi_kernels_{f.name[:24]}", n == total, f"{n}/{total}")
    ch.add(
        "mpi_all_ranks_ran", runlog.count("EXPECT k_compute") == 2, f"{runlog.count('EXPECT k_compute')} ranks finished"
    )


def check_attach(o, ctx, ch, runlog, target_log):
    feats = ctx["features"]
    n = o.sql("select count(*) from kernels") if o.dbs else len(o.csv("kernel_trace.csv"))
    ch.add("attach_kernels", (n or 0) > 0, f"{n}")
    txt = target_log.read_text(errors="replace") if target_log.exists() else ""
    kids = ctx["wl"].expect["children"]
    # a target that exits while its detach output is written aborts, with or without
    # --attach-sync-output (seen as a failed get_code_objects() check, or a rocpd SQL schema error followed by
    # SIGABRT); the target's exit itself is judged in run_combo (attach_target_exit)
    aborted = ATTACH_DETACH_ABORT_RE.search(txt)
    known = "attach_exit_during_detach" if aborted else ""
    ch.add(
        "attach_target_finished", txt.count("DONE pid=") == max(1, kids), f"DONE lines={txt.count('DONE pid=')}", known
    )
    if "attach_children" in feats:
        pids = o.sql("select count(distinct pid) from kernels") if o.dbs else None
        ch.add(
            "attach_children_records", (pids or 0) == kids, f"processes with kernels={pids} of {kids} children", known
        )
    if "pmc" in feats:
        rows = o.sql("select count(*) from pmc_events") if o.dbs else len(o.csv("counter_collection.csv"))
        ch.add("attach_pmc", (rows or 0) > 0, f"{rows}", known)  # children that abort at detach write no counters


# ------------------------------------------------------------------------------------------------ recipe checks


def _trace_counts(o, exp):
    return collections.Counter(k for _, k, _, _ in kernel_list(o, exp))


def rc_summary_matches_trace(o, ctx, ch, runlog):
    """The summary (console or file) lists the same calls per kernel as the kernel trace. Per-domain output has a
    KERNEL_DISPATCH table; `-S` alone prints one combined table with a DOMAIN column."""
    exp = ctx["wl"].expect
    txt = runlog + "".join(f.read_text(errors="replace") for f in o.files if "summary" in f.name and f.suffix == ".txt")
    if "KERNEL_DISPATCH SUMMARY:" in txt:
        table = txt.split("KERNEL_DISPATCH SUMMARY:", 1)[1].split("SUMMARY:", 1)[0]
    else:
        table = txt.split("ROCPROFV3 SUMMARY:", 1)[1] if "ROCPROFV3 SUMMARY:" in txt else ""
    calls = collections.Counter()
    for line in table.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) > 2 and cells[1] == "KERNEL_DISPATCH" and cells[2].isdigit():
            calls[canon(cells[0], exp)] += int(cells[2])
    trace = _trace_counts(o, exp)
    ch.add(
        "summary_matches_trace",
        calls and calls == trace,
        (
            f"summary {dict(calls)} trace {dict(trace)}"
            if calls != trace
            else f"{sum(calls.values())} calls in {len(calls)} kernels"
        ),
    )


def rc_kernel_stats_match_trace(o, ctx, ch, runlog):
    """kernel_stats.csv: calls and total duration per kernel equal the kernel trace's."""
    exp = ctx["wl"].expect
    stats = {
        canon(r["Name"], exp): (int(r["Calls"]), int(float(r["TotalDurationNs"]))) for r in o.csv("kernel_stats.csv")
    }
    calls, dur = collections.Counter(), collections.Counter()
    for r in o.csv("kernel_trace.csv"):
        k = canon(r["Kernel_Name"], exp)
        calls[k] += 1
        dur[k] += int(r["End_Timestamp"]) - int(r["Start_Timestamp"])
    bad = [
        k
        for k in calls
        if k not in stats or stats[k][0] != calls[k] or abs(stats[k][1] - dur[k]) > max(1000, dur[k] // 1000)
    ]
    ch.add(
        "kernel_stats_match_trace", stats and not bad, f"{len(stats)} kernels" + (f", differ: {bad[:4]}" if bad else "")
    )


def rc_copy_directions_and_bytes(o, ctx, ch, runlog):
    """feat_app copies 200 times host to device and 200 times device to host, 4 MiB each (its device-to-device copies
    are
    shader kernels, not copy records)."""
    rows = o.csv("memory_copy_trace.csv")
    d = collections.Counter(r["Direction"] for r in rows)
    want = {"MEMORY_COPY_HOST_TO_DEVICE": 200, "MEMORY_COPY_DEVICE_TO_HOST": 200}
    ch.add("copy_directions", dict(d) == want, dict(d))
    sizes = collections.Counter(s for (s,) in o.rows_sql("select size from memory_copies"))
    if o.dbs:
        ch.add("copy_bytes", dict(sizes) == {4 << 20: 400}, dict(sizes))
    st = {r["Name"]: int(r["Calls"]) for r in o.csv("memory_copy_stats.csv")}
    if st:
        ch.add("copy_stats_match_trace", st == dict(d), st)


def rc_kernel_api_correlation(o, ctx, ch, runlog):
    """Every kernel record shares its correlation id with the HIP call that launched it, and that call starts first."""
    exp = ctx["wl"].expect
    api = {r["Correlation_Id"]: r for r in o.csv("hip_api_trace.csv")}
    launcher = {"k_graph": "hipGraphLaunch", "__amd_rocclr_copyBuffer": "hipMemcpyAsync"}
    missing = wrong = late = 0
    rows = o.csv("kernel_trace.csv")
    for r in rows:
        a = api.get(r["Correlation_Id"])
        if not a:
            missing += 1
            continue
        if a["Function"] != launcher.get(canon(r["Kernel_Name"], exp), "hipLaunchKernel"):
            wrong += 1
        if int(a["Start_Timestamp"]) > int(r["Start_Timestamp"]):
            late += 1
    ch.add(
        "kernel_api_correlation",
        rows and not (missing or wrong or late),
        f"{len(rows)} kernels: no API record {missing}, other launcher {wrong}, API after kernel {late}",
    )


def rc_pmc_check_agrees(o, ctx, ch, runlog):
    """rocprofv3-avail pmc-check accepts every group the recipe passes."""
    avail = str(Path(RPV3).with_name("rocprofv3-avail"))
    env = dict(os.environ, **ctx["wl"].env)
    if not os.access(avail, os.X_OK):
        ch.skip("pmc_check", f"no_{Path(avail).name}")
        return
    for g in pmc_groups(ctx["features"].get("pmc"), ctx["features"]):
        try:
            r = subprocess.run([avail, "pmc-check", *g], capture_output=True, text=True, env=env, timeout=300)
            out = r.stdout + r.stderr
        except subprocess.TimeoutExpired:
            out = "rocprofv3-avail pmc-check did not finish in 300 s"
        ch.add(
            f"pmc_check_{'_'.join(g)}",
            "can be collected together" in out,
            out.strip().splitlines()[-1][:100] if out.strip() else "no output",
        )


def rc_memory_counters_plausible(o, ctx, ch, runlog):
    """k_compute reads and writes 4 MiB (1 Mi floats): FETCH_SIZE and WRITE_SIZE (KB) of each counted launch within
    0.5x-2x."""
    vals = collections.defaultdict(dict)
    for r in o.csv("counter_collection.csv"):
        if "k_compute" in r["Kernel_Name"]:
            vals[r["Dispatch_Id"]][r["Counter_Name"]] = float(r["Counter_Value"])
    for c in ("FETCH_SIZE", "WRITE_SIZE"):
        v = [x[c] for x in vals.values() if c in x]
        ok = v and all(2048 <= x <= 8192 for x in v)
        ch.add(
            f"memory_counter_{c}", ok, f"{len(v)} launches, KB {sorted(round(x) for x in v)[:6]} (expected about 4096)"
        )


def rc_pcs_hotspot_matches_time(o, ctx, ch, runlog):
    """The kernel with the most host-trap samples is the one with the most GPU time; every kernel above 10% has
    samples."""
    exp = ctx["wl"].expect
    kt = o.csv("kernel_trace.csv")
    owner = {r["Dispatch_Id"]: canon(r["Kernel_Name"], exp) for r in kt}
    dur = collections.Counter()
    for r in kt:
        dur[canon(r["Kernel_Name"], exp)] += int(r["End_Timestamp"]) - int(r["Start_Timestamp"])
    samples = collections.Counter(
        owner.get(r.get("Dispatch_Id")) for x in o.files if "pc_sampling" in x.name for r in csv_rows(x)
    )
    total = sum(dur.values()) or 1
    top_s = samples.most_common(1)[0][0] if samples else None
    top_t = dur.most_common(1)[0][0] if dur else None
    unsampled = [k for k, t in dur.items() if t / total >= 0.10 and not samples.get(k)]
    ch.add(
        "pcs_top_kernel_is_top_time",
        top_t is not None and top_s == top_t,
        f"samples top {top_s}, time top {top_t} ({sum(samples.values())} samples, {len(kt)} kernels)",
    )
    ch.add("pcs_every_major_kernel_sampled", not unsampled, f"unsampled above 10% time: {unsampled}")


def rc_pftrace_markers(o, ctx, ch, runlog):
    """The Perfetto trace holds the program's 7 ROCTx ranges by name."""
    if not o.pftrace:
        ch.add("pftrace_markers", False, "no Perfetto file")
        return
    readable = pftrace_readable(o.pftrace[0])
    if readable is None:
        ch.skip("pftrace_markers", "no_trace_processor(set_TRACE_PROCESSOR)")
        return
    if not readable:
        ch.add("pftrace_markers", False, "the trace processor could not read the file")
        return
    rows = trace_query.tp_query(str(o.pftrace[0]), "select name from slice where category = 'marker_api';")
    if rows is None:
        ch.add("pftrace_markers", False, "the trace processor failed on the marker query")
        return
    names = sorted(r[0] for r in rows)
    want = sorted(ctx["wl"].expect.get("renamed", {}).keys() | {"phase_alloc"})
    ch.add("pftrace_markers", names == want, f"{len(names)} ranges: {names}")


def rc_torch_step_attribution(o, ctx, ch, runlog):
    """NVTX step ranges recorded; kernels renamed after their step; the same number of kernels in every steady step."""
    steps, warm = ctx["wl"].expect["steps"], ctx["wl"].expect["warmup"]
    marks = collections.Counter(
        v for r in o.csv("marker_api_trace.csv") for v in r.values() if re.fullmatch(r"step_\d+", str(v))
    )
    ch.add(
        "torch_step_ranges",
        sorted(marks) == sorted(f"step_{i}" for i in range(steps)),
        f"{len(marks)} of {steps} step ranges",
    )
    per = collections.Counter(
        r["Kernel_Name"] for r in o.csv("kernel_trace.csv") if re.fullmatch(r"step_\d+", r["Kernel_Name"])
    )
    steady = [per.get(f"step_{i}", 0) for i in range(warm, steps)]
    ch.add("torch_kernels_renamed_per_step", len(per) == steps, f"{len(per)} step names on kernels")
    ch.add(
        "torch_steady_steps_equal",
        steady and min(steady) > 0 and len(set(steady)) == 1,
        f"kernels per steady step {steady}",
    )


RECIPE_CHECK_FN = {
    "summary_matches_trace": rc_summary_matches_trace,
    "kernel_stats_match_trace": rc_kernel_stats_match_trace,
    "copy_directions_and_bytes": rc_copy_directions_and_bytes,
    "kernel_api_correlation": rc_kernel_api_correlation,
    "pmc_check_agrees": rc_pmc_check_agrees,
    "memory_counters_plausible": rc_memory_counters_plausible,
    "pcs_hotspot_matches_time": rc_pcs_hotspot_matches_time,
    "pftrace_markers": rc_pftrace_markers,
    "torch_step_attribution": rc_torch_step_attribution,
}


# ------------------------------------------------------------------------------------------------ main flow


def prepare(cid, wlname, features, g):
    wl, why = workload(wlname, g, features)
    if wl is None:
        return None, why
    run_dir = OUT / cid
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True)
    ctx = dict(
        cid=cid,
        features=values(features),
        wl=wl,
        gpu=g,
        run_dir=run_dir,
        sdk=sdk_versions(),
        include=features.get("include_regex") or "k_(compute|scratch|graph)",
        exclude=features.get("exclude_regex") or "k_graph",
        include_on="include_regex" in features,
        exclude_on="exclude_regex" in features,
    )
    ctx["formats"] = formats(ctx["features"])
    if "att_gpu_index" in features:
        ctx["att_gpus"] = wl.expect.get("pick", [g]) if ctx["features"]["att_gpu_index"] == "three GPUs" else [g]
    else:
        ctx["att_gpus"] = wl.expect.get("order", [g])
    if "extra_counters" in features:
        ctx["extra_yaml"] = OUT / "extra_counters.yaml"
        archs = sorted({x["arch"] for x in GPUS})
        ctx["extra_yaml"].write_text(
            "rocprofiler-sdk:\n  counters-schema-version: 1\n  counters:\n    - name: TEST_WAVES_X2\n"
            "      description: SQ_WAVES times two\n      properties: []\n      definitions:\n"
            f"        - architectures: [{', '.join(archs)}]\n          expression: SQ_WAVES*2\n"
        )
    if "preload" in features:
        so = program("libpreload_probe.so")
        if not so:
            return None, missing_program("libpreload_probe.so")
        ctx["preload_lib"] = so
    if "input" in features:
        ctx["input_file"] = OUT / f"{cid}_input.yaml"
        jobs = "".join(f"    {k}: True\n" for k in IN_INPUT if k in features)
        ctx["input_file"].write_text(f"jobs:\n  - output_file: run\n{jobs}")
    return ctx, ""


def wrap(ctx, prof_args, argv):
    """Command line of one profiled run, by workload kind."""
    wl = ctx["wl"]
    if wl.name in ("mpi_app", "rocshmem_app"):
        mpirun = wl.expect["mpirun"]
        # mpi_app: custom rank variables in reverse order of the MPI rank, so their use shows in the file names
        rank = [sys.executable, str(HERE / "rank_env.py")] if wl.name == "mpi_app" else []
        x = [
            "-x",
            "PATH",
            "-x",
            "LD_LIBRARY_PATH",
            "-x",
            "HSA_DISABLE_COREDUMP_ON_EXCEPTION",
            "-x",
            "ROCR_VISIBLE_DEVICES",
        ]
        if wl.name == "rocshmem_app":
            x += ["-x", "OMPI_MCA_btl", "-x", "OMPI_MCA_pml"]
        return (
            [mpirun, "-np", "2", "--oversubscribe", "--bind-to", "none"]
            + x
            + rank
            + ([RPV3, *prof_args, "--"] if prof_args is not None else [])
            + argv
        )
    return ([RPV3, *prof_args, "--"] if prof_args is not None else []) + argv


def start_traced(env):
    """The Perfetto tracing service for --perfetto-backend system (spec traced, else traced or tracebox on PATH) on a
    socket pair of its own set in env (so the run stays off any traced already running on the host), or None."""
    exe = SPEC.get("traced") or shutil.which("traced") or shutil.which("tracebox")
    if not exe:
        log("perfetto system backend: no traced or tracebox on this host (ROCM_TEST_PROFILER_TRACED)")
        return None
    sock = OUT / "perfetto_sockets"
    sock.mkdir(parents=True, exist_ok=True)
    env.update(PERFETTO_PRODUCER_SOCK_NAME=str(sock / "producer"), PERFETTO_CONSUMER_SOCK_NAME=str(sock / "consumer"))
    cmd = [exe, "traced"] if exe.endswith("tracebox") else [exe]
    with open(OUT / "traced.log", "w") as tl:
        p = subprocess.Popen(cmd, env=env, stdout=tl, stderr=subprocess.STDOUT, start_new_session=True)
    time.sleep(1)
    if p.poll() is not None:
        log(f"perfetto system backend: {exe} exited at once (rc {p.returncode}, see traced.log)")
        return None
    atexit.register(lambda: (p.poll() is None and os.killpg(p.pid, signal.SIGKILL)))
    return p


def run_combo(cid, wlname, features, purpose, g, ev, ch):  # noqa: C901 - control, profiled run, statistics, checks
    ctx, why = prepare(cid, wlname, features, g)
    if ctx is None:
        return why
    wl = ctx["wl"]
    env = dict(os.environ, HSA_DISABLE_COREDUMP_ON_EXCEPTION="1", **wl.env)
    env.pop("HIP_VISIBLE_DEVICES", None)
    if wl.name == "none":
        for f in features:
            opt = {
                "help": ["--help"],
                "version": ["--version"],
                "list_avail": ["--list-avail"],
                "doctor": ["--doctor"],
            }[f]
            r = run_cmd([RPV3, *opt], env, OUT / f"{cid}_{f}.log", timeout=600, stall=300)
            txt = (OUT / f"{cid}_{f}.log").read_text(errors="replace")
            if not_started(r, txt):
                return not_started(r, txt)
            ch.add(
                f"{f}_runs", r["rc"] == 0 and len(txt.splitlines()) > 3, f"rc={r['rc']} lines={len(txt.splitlines())}"
            )
        return ""
    args = cli(ctx["features"], ctx)
    daemon = None
    if ctx["features"].get("perfetto_backend") == "system":
        daemon = start_traced(env)
        ctx["perfetto_daemon"] = daemon is not None
        ev["perfetto_daemon"] = "traced" if daemon else "none"
        if daemon is None:  # documented precondition: "system mode requires starting traced and perfetto daemons"
            return "perfetto_daemons_not_running(traced_not_found,rocprofv3-io-options.rst:179)"
    log(f"{cid} ({purpose}) workload={wl.name} gpus={wl.gpus} formats={ctx['formats']}")
    log(f"{cid} rocprofv3 {' '.join(shlex.quote(a) for a in args)}")
    for rname, argv, renv in wl.runs:
        tag = f"{cid}_{rname}"
        e2 = dict(env, **renv)
        # control: the workload without the profiler
        if wl.name != "attach_target":
            base = run_cmd(wrap(ctx, None, argv), e2, OUT / f"{tag}.control.log", timeout=1200, stall=600)
            btxt = (OUT / f"{tag}.control.log").read_text(errors="replace")
            if base["rc"] != 0 or "ok=0" in btxt:
                ch.add(f"{rname}_control", False, f"rc={base['rc']}", "")
                ev[f"{rname}_control"] = f"rc{base['rc']}"
                return "control_failed(see_" + f"{tag}.control.log)"
        else:
            base = None
        rd = ctx["run_dir"] / rname if len(wl.runs) > 1 else ctx["run_dir"]
        ctx["run_dir_run"] = rd
        c2 = dict(ctx, run_dir=rd)
        rd.mkdir(parents=True, exist_ok=True)
        a2 = cli(ctx["features"], c2)
        mark, irq0 = kmark(), amdgpu_irqs()
        smp = Sampler(wl.gpus)
        smp.start()
        target_log = OUT / f"{tag}.target.log"
        if wl.name == "attach_target":
            tenv = dict(e2)
            # the target and rocprofv3 run as root (ptrace_scope) with these variables only, passed by name
            keys = (
                "PATH",
                "LD_LIBRARY_PATH",
                "ROCR_VISIBLE_DEVICES",
                "ROCP_TOOL_ATTACH",
                "HSA_DISABLE_COREDUMP_ON_EXCEPTION",
            )
            tcmd = privileged.as_root(argv, {k: tenv[k] for k in keys if k in tenv})
            tf = open(target_log, "w")  # noqa: SIM115 - the target writes to it until it exits (closed below)
            tp = procs.spawn_group(tcmd, stdout=tf, stderr=subprocess.STDOUT)
            pid = None
            for _ in range(60):
                time.sleep(0.5)
                m = re.search(r"STEP pid=(\d+)", target_log.read_text(errors="replace"))
                if m:
                    pid = m.group(1)
                    break
                if tp.poll() is not None:
                    break
            if pid and wl.expect["children"]:  # the GPU work runs in the children: attach to their parent
                try:
                    pid = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1]
                except (OSError, IndexError):
                    pid = None
                a2 = ["run_%pid%" if a == "run" and i and a2[i - 1] == "-o" else a for i, a in enumerate(a2)]
            if not pid:
                kill_group(tp.pid)
                tp.wait()
                tf.close()
                smp.stop_ev.set()
                return f"attach_target_did_not_start(rc={tp.returncode},see_{target_log.name})"
            ev["attach_pid"] = pid
            a2 = [pid if a == "PID" else a for a in a2]
            pcmd = privileged.as_root(
                [RPV3, *a2], {"PATH": env["PATH"], "LD_LIBRARY_PATH": env.get("LD_LIBRARY_PATH", "")}
            )
            res = run_cmd(pcmd, e2, OUT / f"{tag}.log", timeout=600, stall=300)
            try:
                tp.wait(timeout=120)
            except subprocess.TimeoutExpired:
                kill_group(tp.pid)
                tp.wait()
                ch.add(f"{rname}_target_exit", False, "target still running 120 s after the attach session: killed")
            else:
                # the target prints DONE before it returns: whatever runs at its exit (the detach finalization) and
                # the children's exits are only in its exit status and the PARENT lines
                ttxt = target_log.read_text(errors="replace")
                ok, detail, tknown = attach_target_exit(tp.returncode, ttxt, wl.expect["children"])
                ch.arm("attach_exit_during_detach")
                ch.add(f"{rname}_target_exit", ok, detail, tknown)
                ev["attach_target_rc"] = shell_rc(tp.returncode)
            tf.close()
            # the attach session runs as root: its output and the .rocprofv3 it leaves in the working directory
            owned = [str(rd)] + [str(p) for p in (Path.cwd() / ".rocprofv3",) if p.exists()]
            privileged.run_as_root(["chown", "-R", f"{os.getuid()}:{os.getgid()}", *owned], timeout=300)
        else:
            if "collection_period" in features:  # the tool then writes its window log next to the output
                e2 = dict(e2, ROCPROF_COLLECTION_PERIOD_TESTING="true")
            res = run_cmd(wrap(ctx, a2, argv), e2, OUT / f"{tag}.log", timeout=3000, stall=900)
        smp.stop_ev.set()
        smp.join()
        runlog = (OUT / f"{tag}.log").read_text(errors="replace")
        if not_started(res, runlog):
            return not_started(res, runlog)
        klog = ksince(mark)
        faults = [ln for ln in klog or [] if re.search(r"amdgpu|kfd", ln, re.I) and FAULT_RE.search(ln)]
        new_k = own_gpu_lines(faults, {GPUS[x]["bdf"] for x in wl.gpus}, smp.pids)
        other_k = [ln for ln in faults if ln not in new_k]
        if other_k:
            REPORTED.append(
                f"{rname}: {len(other_k)} kernel-log fault line(s) name neither this test's GPU nor its processes "
                f"(another job on the node; not judged): {other_k[0][:160]}"
            )
        stats = smp.summary()
        left = "n/a(container_pid_namespace)" if CHILD_PIDNS else len(kfd_left(smp.pids))
        stats.update(
            irqs=amdgpu_irqs() - irq0,
            kfd_left=left,
            kernel_log_faults=len(new_k) if klog is not None else "n/a(kernel_log_unreadable)",
            kernel_log_other_faults=len(other_k),
            wall_s=res["wall_s"],
            cpu_s=res["cpu_s"],
            maxrss_mb=res["maxrss_mb"],
            out_mb=round(sum(f.stat().st_size for f in rd.rglob("*") if f.is_file()) / 1e6, 1),
        )
        if base:
            stats.update(
                control_wall_s=base["wall_s"],
                control_cpu_s=base["cpu_s"],
                wall_x=round(res["wall_s"] / max(0.01, base["wall_s"]), 2),
                cpu_x=round(res["cpu_s"] / max(0.01, base["cpu_s"]), 2),
            )
        (OUT / f"{tag}.stats.json").write_text(json.dumps(stats, indent=1))
        if new_k:
            (OUT / f"{tag}.kernel_log.txt").write_text("\n".join(new_k) + "\n")
        log(f"{tag} rc={res['rc']} hung={res['hung']} stats={json.dumps(stats, separators=(',', ':'))}")
        ev[f"{rname}_rc"] = res["rc"]
        ev[f"{rname}_wall_x"] = stats.get("wall_x", "-")
        ev[f"{rname}_kfd_queues"] = stats.get("queues", 0)
        ev[f"{rname}_irqs"] = stats["irqs"]
        if "pcs_beta" in features and res["rc"] != 0:
            busy = pcs_busy_reason(runlog, gpu_procs_on(g, exclude=smp.pids))
            if busy:
                return busy
        pcs_pmc = "pcs_beta" in features and "pmc" in features
        refused = ""
        if (cid in REFUSAL_OK or pcs_pmc) and res["rc"] != 0 and not res["hung"]:
            # the shared refusal rule: non-zero, not a signal or time limit, a refusal message, feat_app never started
            out = refusal_outcome(shell_rc(res["rc"]), runlog, program_ran=feat_app_ran(runlog))
            if out.refused:
                refused = (pcs_pmc_refusal(runlog) if pcs_pmc else "") or re.sub(r"\s+", "_", out.message)[:120]
            else:
                ev["refusal_outcome"] = out.why
        known_rc = {
            "S3": "att_consecutive_reset",
            "S5": "att_no_intercept_all_se",
            "S7": "spm_unit_refclk_abort",
            "MX18": "spm_collection_period_abort",
        }.get(cid, "")
        if known_rc:
            ch.arm(known_rc)
            known_rc = exit_known(cid, res["rc"], res["hung"], runlog, klog)
        att_key = att_fault_known(cid, hw().get("gfx"), res["rc"], res["hung"], runlog, klog)
        if cid in ATT_FAULT_COMBOS and str(hw().get("gfx")).startswith("gfx1151"):
            ch.arm("att_multi_kernel_fault")
        known_rc = known_rc or att_key
        hint = ""
        if wl.name == "attach_target" and wl.expect["children"] and attach_parent_signature(runlog):
            hint = " (traceback 'rocp-bg-attach thread not found': the attach-parent failure of earlier builds)"
        if cid == "S8":
            # documented: "Job fails if the entire set of counters can't be collected in a single pass"
            # (using-rocprofv3.rst:1094), error 38 named in the skill; judged: the run fails and says so. That it aborts
            # the application instead of a usage error before start is an enhancement, reported only
            said = bool(re.search(ONE_PASS_REFUSAL, runlog))
            ch.add(
                f"{rname}_one_pass_refusal_reported",
                res["rc"] != 0 and said and not res["hung"],
                f"rc={res['rc']} hung={res['hung']} message={'yes' if said else 'none'}",
            )
            ev["S8_note"] = (
                "application_aborted(enhancement:usage_error_before_start)"
                if res["rc"] in (134, -6)
                else f"rc{res['rc']}"
            )
        elif refused:
            # documented outcomes: PC sampling with counters is unsupported (pc_sampling.h:95-96); S5 and S7 may be
            # refused before the program starts. A refusal with a message (refusal_outcome) is the expected outcome
            name = "pcs_pmc_refused_with_message" if pcs_pmc else "refused_with_message"
            ch.add(f"{rname}_{name}", True, f"rc={res['rc']} message={refused}")
            ev["refused"] = refused
        else:
            why = res.get("stalled") or ("time limit" if res.get("timed_out") else "")
            stacks = f" stacks={len(res.get('stacks') or [])} ({tag}.*.stack.txt)" if why else ""
            ch.add(
                f"{rname}_exit",
                res["rc"] == 0 and not res["hung"],
                f"rc={res['rc']} hung={res['hung']}" + (f" ({why}){stacks}" if why else "") + hint,
                known_rc,
            )
            if res["rc"] != 0:  # where the run died, so the crash's signature can be matched
                crash = crash_lines(runlog)
                for x in crash:
                    log(f"  crash: {x}")
                if crash:
                    ev[f"{rname}_crash"] = " | ".join(crash)[:900]
            if pcs_pmc and res["rc"] == 0 and not res["hung"]:
                # the SDK refuses the pair only inside one context (service.cpp:164); rocprofv3 configures PC
                # sampling in its client context and counters in counter_collection_ctx (tool.cpp:2592,
                # 3750-3752). Report-only: the data checks below still judge the run
                REPORTED.append(
                    f"{rname}: rocprofv3 accepted PC sampling together with --pmc, which rocprofiler-sdk "
                    "documents as unsupported (pc_sampling.h:95-96); the run's data is judged as usual"
                )
        if klog is None:
            ch.unverify(f"{rname}_no_gpu_faults", "kernel log not readable")
        else:
            # the node-reset defect only on its own lines (a queue-preemption timeout or GPU reset); other faults new
            reset = "att_consecutive" in features and any(GPU_RESET_RE.search(ln) for ln in klog)
            if "att_consecutive" in features:
                ch.arm("att_consecutive_reset")
            # the gfx1151 thread-trace fault of a hung MX1 run: its fault lines are that defect's when every faulting
            # address in the run's kernel log is the thread-trace address
            addr = [ln for ln in klog if "page starting at address" in ln]
            att_faults = bool(att_key) and bool(addr) and all(ATT_FAULT_ADDRESS.search(ln) for ln in addr)
            ch.add(
                f"{rname}_no_gpu_faults",
                not new_k,
                new_k[0][:120] if new_k else "0",
                "att_consecutive_reset" if reset else ("att_multi_kernel_fault" if att_faults else ""),
            )
        if not CHILD_PIDNS:  # in a container the KFD pids cannot be matched with this run's processes
            ch.add(f"{rname}_no_kfd_process_left", left == 0, f"{left}")
        if "ok=0" in runlog:
            ch.add(f"{rname}_program_self_check", False, "ok=0 under the profiler")
        if cid == "S8" or refused:  # the documented outcome is a failed job: there is no output to judge
            continue
        if res["hung"] or res.get("timed_out") or res["rc"] < 0 or res["rc"] > 128:
            # a run that hung or ended on a signal: its exit check is the finding; the outputs that depend on a clean
            # exit are listed as not checked instead of one failure each
            ch.skip(f"{rname}_outputs", f"run_{'hung' if res['hung'] else 'ended_by_signal'}(rc={res['rc']})")
            if "att" in features and hw().get("gfx") == "gfx1151" and not att_key:
                REPORTED.append(
                    f"{rname}: thread trace of a program with several kernels on gfx1151 hung or crashed; a minimal "
                    "thread-trace program with several kernels does the same outside this test (a GPU page fault from "
                    "the thread-trace client SQG, then a hang at exit): a product failure, judged new"
                )
            continue
        o = Out(rd)
        c3 = dict(
            c2,
            formats=ctx["formats"],
            run_name=rname if len(wl.runs) > 1 else None,
            known_abort=known_abort(cid, res["rc"], runlog),
            cid=cid,
        )
        if wl.name == "combo_mgpu":
            check_mgpu(o, c3, ch)
        elif wl.name == "mpi_app":
            check_mpi(o, c3, ch, runlog)
        elif wl.name == "attach_target":
            check_attach(o, c3, ch, runlog, target_log)
        else:
            check_feat(o, c3, ch, runlog)
            if "_period_copy_cell" in c3:
                ev[f"{rname}_copy_phase"] = c3["_period_copy_cell"]
        for name in RECIPE_CHECKS.get(cid, []):
            RECIPE_CHECK_FN[name](o, c3, ch, runlog)
        for f in rd.rglob("*"):
            if f.is_file() and f.stat().st_size > (64 << 20) and not SPEC.get("keep_outputs"):
                f.unlink()
    return ""


def refusal_sets():
    """Each refused constraint with the options it needs to be a complete command line."""
    out = []
    for kind, s, src in cat.CONSTRAINTS:
        if kind != "refused" or s == {"pmc", "input"} or src.startswith("semantic"):
            continue
        fs = dict.fromkeys(s)
        changed = True
        while changed:
            changed = False
            for f in list(fs):
                for alt in cat.F[f]["requires"]:
                    if not set(fs) & set(alt):
                        fs[alt[0]] = None
                        changed = True
        if "att_consecutive" in fs:
            fs["att_consecutive"] = "3"
        out.append(("+".join(sorted(s)), fs, src))
    return out


def run_refusals(g, ev, ch):
    ctx, why = prepare("RF", "feat_app", {}, g)
    if ctx is None:
        return why
    env = dict(os.environ, HSA_DISABLE_COREDUMP_ON_EXCEPTION="1", **ctx["wl"].env)
    # rocprofv3 refuses these pairs before it starts the program; a program that never opens the GPU keeps a refusal
    # that stopped working from running consecutive thread trace or SPM on a shared node
    exe = ["sh", "-c", "echo EXPECT k_compute"]
    for name, fs, src in refusal_sets():
        c2 = dict(ctx, features=values(fs), formats=["csv"], run_dir=OUT / "RF" / name.replace("+", "_"))
        c2["run_dir"].mkdir(parents=True, exist_ok=True)
        lg = OUT / f"RF_{name.replace('+', '_')}.log"
        if "attach" in fs:  # a process of our own that must not be touched: the options are refused before attaching
            dummy = subprocess.Popen(["sleep", "60"])
            a = [x if x != "PID" else str(dummy.pid) for x in cli(c2["features"], c2)]
            r = run_cmd([RPV3, *a], env, lg, timeout=120, stall=60)
            dummy.kill()
            dummy.wait()
        else:
            r = run_cmd([RPV3, *cli(c2["features"], c2), "--", *exe], env, lg, timeout=600, stall=300)
        txt = lg.read_text(errors="replace")
        if not_started(r, txt):
            return not_started(r, txt)
        # a refusal stops rocprofv3 before the program starts (the log's first line is the command itself)
        ran = any(ln.startswith("EXPECT k_compute") for ln in txt.splitlines())
        out = refusal_outcome(r["rc"], txt, program_ran=ran)
        ch.add(
            f"refused_{name}",
            out.refused,
            f"rc={r['rc']} {out.why} message={'yes' if out.message else 'no'} program_ran={int(ran)} "
            f"({src.split()[0]})",
        )
        shutil.rmtree(c2["run_dir"], ignore_errors=True)
    ev["refusal_runs"] = len(refusal_sets())
    return ""


RECIPE_CHECKS = {r[0]: r[4] for r in cat.RECIPES}


def combos():
    out = {c[0]: c for c in cat.COMBOS}
    out.update({r[0]: (r[0], r[1], r[2], r[3], False) for r in cat.RECIPES})
    out["RF"] = ("RF", "feat_app", {}, "every refused pair of options: refused with a message, no abort", True)
    return out


def hw_gaps(features):
    """Features of a combination this GPU does not have (hardware profile): no PC sampling of the requested method,
    no SPM, no thread trace."""
    p = hw()
    gaps = []
    known = p.get("avail_ok") is not False  # rocprofv3-avail failed: PC sampling and SPM are unknown, not absent
    # pcs_busy: other processes used the GPU when the profile was built, so its PC-sampling list is unknown; the run
    # itself then shows a busy GPU (pcs_busy_reason)
    # a failed rocprofv3-avail query leaves that feature unknown: the case runs and is judged
    if any(k.startswith("pcs") for k in features) and known and not p.get("pcs_busy") and not p.get("pcs_query_error"):
        method = features.get("pcs_method") if isinstance(features.get("pcs_method"), str) else "host_trap"
        if method not in p.get("pcs_methods", []):
            gaps.append(f"pc_sampling_{method}")
    if "spm" in features and known and not p.get("spm") and not p.get("spm_query_error"):
        gaps.append("spm")
    if "att" in features and not p.get("att"):
        gaps.append("thread_trace")
    return gaps


def risky_sets(features, cid=""):
    """Short names of the risky constraints a combination contains, and of the combination itself when it is risky as a
    whole (it then runs only when the spec allows it)."""
    out = [src.split(":")[0] for kind, st, src in cat.CONSTRAINTS if kind == "risky" and st <= set(features)]
    return out + ([cat.RISKY_COMBOS[cid].split(":")[0]] if cid in cat.RISKY_COMBOS else [])


def why_status(why):
    """Status of a run that stopped before its checks: a program missing for a library this ROCm lacks or a sample
    that is not installed is UNSUPPORTED; a workload broken without a profiler or a program that did not build is
    INFRA_ERROR; a missing tool or privilege on the host is BLOCKED."""
    if re.search(r"_not_in_this_ROCm_tree|_not_in_ROCm$", why):
        return "UNSUPPORTED"
    starts = ("control_failed", "attach_target_did_not_start", "profiler_did_not_start")
    if why.startswith(starts) or re.search(r"build_failed|_not_built", why):
        return "INFRA_ERROR"
    return "BLOCKED"


def main(argv):
    allc = combos()
    if not argv or argv[0] == "--list":
        for cid, (_, wl, _fs, purpose, _standalone) in allc.items():
            print(f"{cid:5} {wl:15} {purpose}")
        return
    cid = argv[0]
    if cid not in allc:
        sys.exit(f"unknown combination {cid}; --list shows them")
    configure(json.loads(argv[1]) if len(argv) > 1 else {})
    with contextlib.suppress(Done):
        run_main(cid, allc[cid])


def log_checks(ch):
    for name, ok, detail, known in ch.items:
        log(f"check {name}: {'ok' if ok else 'FAIL'} {detail}{' known=' + known if known else ''}")
    for name, why in ch.unchecked:
        log(f"check {name}: NOT CHECKED {why}")
    for name, why in ch.unverified:
        log(f"check {name}: UNVERIFIED {why}")


def run_main(cid, combo):
    OUT.mkdir(parents=True, exist_ok=True)
    _, wlname, features, purpose, _standalone = combo
    risky = risky_sets(features, cid)
    if risky and not SPEC.get("risky_allowed"):
        verdict("BLOCKED", {"reason": "risky(GPU_hang_or_reset:" + ";".join(risky) + ")_not_allowed", "combo": cid})
    g = gpu_under_test()
    ev, ch = {"combo": cid}, Checks()
    gate = gpu_gate()
    if gate:
        verdict(gate[0], {"reason": gate[1], "combo": cid})
    if wlname == "combo_mgpu" and len(acquired_gpus()) < 2:
        verdict("UNSUPPORTED", {"reason": "needs_2_GPUs"})
    gaps = hw_gaps(features) if cid != "RF" else []
    if gaps:
        verdict("UNSUPPORTED", {"reason": f"not_on_{hw().get('gfx', 'this_gpu')}:" + ",".join(gaps), "combo": cid})
    variants = [features]
    for f, v in features.items():
        if isinstance(v, list):
            variants = [dict(features, **{f: x}) for x in v]
            break
    for i, fs in enumerate(variants):
        sub = cid if len(variants) == 1 else f"{cid}v{i + 1}"
        why = run_refusals(g, ev, ch) if cid == "RF" else run_combo(sub, wlname, fs, purpose, g, ev, ch)
        if why:
            verdict(why_status(why), dict(ev, reason=why), ch, REPORTED)
    log_checks(ch)
    if not ch.items and not ch.unchecked:
        verdict("INFRA_ERROR", dict(ev, reason="no_check_made"), ch, REPORTED)
    bad = ch.failed()
    ev.update(checks=len(ch.items), failed=len(bad))
    if not bad and ch.unchecked:
        verdict(
            "INCONCLUSIVE",
            dict(ev, reason="not_checked:" + ",".join(f"{n}({w})" for n, w in ch.unchecked)),
            ch,
            REPORTED,
        )
    verdict("FAIL" if bad else "PASS", ev, ch, REPORTED)


if __name__ == "__main__":
    main(sys.argv[1:])
