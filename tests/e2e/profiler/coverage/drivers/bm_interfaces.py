# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Interface map per profiler mode: system calls, KFD ioctls, threads, file descriptors, libraries, queues and driver
tracepoints, node side (strace; root or passwordless sudo for tracefs and debugfs).

  bm_interfaces.py --rocm R --out O --gpu G --hw HW.json --bin BUILD_DIR [modes...]

Per mode prints ``== <mode> rc= wall_ms= launch_sync_ns=`` and the interface lines. The tracepoints are counted in a
tracefs instance of this run (``instances/rocm_test_<pid>``); instances of earlier runs whose driver no longer exists
(killed before it could remove its own) are switched off and removed first. Every run gets what is left of the
driver's budget (ROCM_TEST_PROFILER_DRIVER_BUDGET_S, default 3,000 s, below the case's 3,600 s), at most 1,800 s, so the
driver ends and cleans up before the case's time limit kills it.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import os
from pathlib import Path
import re
import subprocess
import time

import labcommon as lc

TR = "/sys/kernel/tracing"
DEADLINE = time.monotonic() + float(os.environ.get("ROCM_TEST_PROFILER_DRIVER_BUDGET_S") or 3000)


def left(limit: float = 1800.0) -> float:
    """Time limit of the next run: the rest of the driver's budget, at most *limit*, at least 30 s."""
    return max(30.0, min(limit, DEADLINE - time.monotonic()))


EVENTS = [
    "amdgpu/amdgpu_iv",
    "amdgpu/amdgpu_vm_flush",
    "amdgpu/amdgpu_device_wreg",
    "amdgpu/amdgpu_vm_bo_map",
    "amdkfd/kfd_evict_process_worker_start",
    "amdkfd/kfd_restore_process_worker_start",
    "amdkfd/kfd_map_memory_to_gpu_start",
]
KFD_IOCTL = {
    0x01: "GET_VERSION",
    0x02: "CREATE_QUEUE",
    0x03: "DESTROY_QUEUE",
    0x04: "SET_MEMORY_POLICY",
    0x05: "GET_CLOCK_COUNTERS",
    0x06: "GET_PROCESS_APERTURES",
    0x07: "UPDATE_QUEUE",
    0x08: "CREATE_EVENT",
    0x09: "DESTROY_EVENT",
    0x0A: "SET_EVENT",
    0x0B: "RESET_EVENT",
    0x0C: "WAIT_EVENTS",
    0x11: "SET_SCRATCH_BACKING_VA",
    0x12: "GET_TILE_CONFIG",
    0x13: "SET_TRAP_HANDLER",
    0x14: "GET_PROCESS_APERTURES_NEW",
    0x15: "ACQUIRE_VM",
    0x16: "ALLOC_MEMORY_OF_GPU",
    0x17: "FREE_MEMORY_OF_GPU",
    0x18: "MAP_MEMORY_TO_GPU",
    0x19: "UNMAP_MEMORY_FROM_GPU",
    0x1A: "SET_CU_MASK",
    0x1B: "GET_QUEUE_WAVE_STATE",
    0x1C: "GET_DMABUF_INFO",
    0x1D: "IMPORT_DMABUF",
    0x1E: "ALLOC_QUEUE_GWS",
    0x1F: "SMI_EVENTS",
    0x21: "SET_XNACK_MODE",
    0x22: "CRIU_OP",
    0x23: "AVAILABLE_MEMORY",
    0x24: "EXPORT_DMABUF",
    0x25: "RUNTIME_ENABLE",
    0x26: "DBG_TRAP",
    0x27: "CREATE_PROCESS",
    0x28: "PROFILER",
    0x80: "IPC_IMPORT_HANDLE",
    0x81: "IPC_EXPORT_HANDLE",
    0x84: "RLC_SPM",
    0x85: "PC_SAMPLE",
    0x87: "AIS_OP",
}


def prefix(v3: str, m: str, d: Path) -> tuple[list[str], dict]:
    o = ["-d", str(d), "-o", "run", "--"]
    pcs = ["--pc-sampling-unit", "time", "--pc-sampling-method", "host_trap", "--pc-sampling-interval", "1000"]
    return {
        "bare": ([], {}),
        "kernel": ([v3, "--kernel-trace", *o], {}),
        "hip_runtime": ([v3, "--hip-runtime-trace", *o], {}),
        "sys_inline": ([v3, "--sys-trace", "--hip-graph-trace", "False", "--hip-event-trace", "False", *o], {}),
        "sys": ([v3, "--sys-trace", *o], {}),
        "pmc": ([v3, "--pmc", "SQ_WAVES", *o], {}),
        "pcs": ([v3, *pcs, *o], {"ROCPROFILER_PC_SAMPLING_BETA_ENABLED": "on"}),
        "att": ([v3, "--att", *o], {}),
        "spm": ([v3, "--spm-beta-enabled", "--spm", "SQ_WAVES", *o], {}),
    }[m]


def tee(path: str, value: str, env: dict) -> None:
    subprocess.run([*lc.sudo_prefix(), "tee", path], input=value, text=True, capture_output=True, env=env, check=False)


def remove_instance(inst: str, env: dict) -> None:
    for ev in EVENTS:
        tee(f"{inst}/events/{ev}/enable", "0", env)
    tee(f"{inst}/tracing_on", "0", env)
    lc.capture([*lc.sudo_prefix(), "rmdir", inst], env=env, timeout=60)


def stale_instances(names: list[str], alive) -> list[str]:
    """Instances rocm_test_<pid> of drivers that no longer run (alive(pid) False)."""
    out = []
    for n in names:
        m = re.fullmatch(r"rocm_test_(\d+)", n.strip())
        if m and int(m.group(1)) != os.getpid() and not alive(int(m.group(1))):
            out.append(n.strip())
    return out


def remove_stale_instances(env: dict) -> list[str]:
    """Switch off and remove the instances of earlier drivers that were killed before their own cleanup ran."""
    _rc, names, _ = lc.capture([*lc.sudo_prefix(), "ls", f"{TR}/instances"], env=env, timeout=60)
    gone = stale_instances(names.split(), lambda pid: Path(f"/proc/{pid}").exists())
    for n in gone:
        remove_instance(f"{TR}/instances/{n}", env)
    return gone


@contextlib.contextmanager
def trace_instance(env: dict):
    """A tracefs instance of this run (its own buffer, events and tracing_on), removed afterwards: the node's global
    trace buffer and settings are left alone. Yields its path, or None when it cannot be created."""
    gone = remove_stale_instances(env)
    if gone:
        lc.log(f"tracefs instances of earlier runs removed: {' '.join(gone)}")
    inst = f"{TR}/instances/rocm_test_{os.getpid()}"
    rc, _o, _e = lc.capture([*lc.sudo_prefix(), "mkdir", inst], env=env, timeout=60)
    try:
        yield inst if rc == 0 else None
    finally:
        if rc == 0:
            remove_instance(inst, env)


def ioctl_counts(path: Path) -> list[str]:
    c: collections.Counter = collections.Counter()
    for line in lc.read(path).splitlines():
        r = re.search(r"ioctl\(\d+, (0x[0-9a-f]+)", line)
        if not r:
            continue
        req = int(r.group(1), 16)
        typ, nr = (req >> 8) & 0xFF, req & 0xFF
        c[KFD_IOCTL.get(nr, hex(nr)) if typ == 0x4B else f"type{hex(typ)}_nr{hex(nr)}"] += 1
    return [f"{v} {k}" for k, v in c.most_common()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rocm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--hw")
    ap.add_argument("--bin", required=True)
    ap.add_argument("modes", nargs="*")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = lc.base_env(a.rocm, a.gpu)
    v3, bench = f"{a.rocm}/bin/rocprofv3", f"{a.bin}/api_overhead_bench"
    strace = lc.which("strace", env) or "strace"
    if not os.access(bench, os.X_OK):
        lc.log(f"LAB_INFRA_ERROR missing_binary={bench}")
        return 1
    hw = lc.Hw(a.hw)
    with trace_instance(env) as inst:
        for mode in a.modes or ["bare", "kernel", "hip_runtime", "sys_inline", "sys", "pmc", "pcs", "att"]:
            one_mode(a, hw, env, out, v3, bench, strace, inst, mode)
    return 0


def one_mode(a, hw, env, out, v3, bench, strace, inst, mode) -> None:  # noqa: C901 - one section per interface
    if mode in ("pcs", "att", "spm") and not hw.modes(mode):
        lc.log(f"== {mode} skipped=unsupported({mode}_not_on_this_gpu)")
        return
    d = lc.fresh_dir(out / mode)
    n = 200 if mode == "att" else 20000
    pre, extra = prefix(v3, mode, d / "t1")
    e = dict(env, **extra)
    lc.run(
        [strace, "-f", "-qq", "-c", "-o", str(d / "strace_summary.txt"), *pre, bench, "launch_sync", str(n // 10)],
        env=e,
        timeout=left(),
        out=d / "run_strace_c.log",
    )
    pre, extra = prefix(v3, mode, d / "t2")
    lc.run(
        [
            strace,
            "-f",
            "-qq",
            "-X",
            "raw",
            "-e",
            "trace=ioctl",
            "-o",
            str(d / "strace_ioctl.txt"),
            *pre,
            bench,
            "launch_sync",
            str(n // 10),
        ],
        env=e,
        timeout=left(),
        out=d / "run_strace_i.log",
    )
    if inst:
        tee(f"{inst}/trace", "", env)
        for ev in EVENTS:
            tee(f"{inst}/events/{ev}/enable", "1", env)
        tee(f"{inst}/tracing_on", "1", env)
    pre, extra = prefix(v3, mode, d / "t3")
    t0 = time.time()
    lf = open(d / "run.log", "w")  # noqa: SIM115 - closed below
    w = lc.procs.spawn_group(
        [*pre, bench, "launch_sync", str(n)], env=dict(env, **extra), stdout=lf, stderr=subprocess.STDOUT
    )
    lf.close()
    time.sleep(1.0)
    pid = w.pid if w.poll() is None else None
    threads = fds = libs = status = queues = ""
    if pid and Path(f"/proc/{pid}").is_dir():
        tc = collections.Counter(lc.read(t / "comm").strip() for t in Path(f"/proc/{pid}/task").glob("*"))
        threads = " ".join(f"{k}x{v}" for k, v in tc.most_common())
        fc: collections.Counter = collections.Counter()
        for fd in Path(f"/proc/{pid}/fd").glob("*"):
            with contextlib.suppress(OSError):
                fc[re.sub(r"[0-9]+", "N", os.readlink(fd))] += 1
        fds = " ".join(f"{k}x{v}" for k, v in fc.most_common())
        maps = {x.split()[-1] for x in lc.read(f"/proc/{pid}/maps").splitlines() if len(x.split()) >= 6}
        libs = " ".join(
            sorted(
                os.path.basename(x)
                for x in maps
                if re.search(r"rocprof|roctx|roctracer|aqlprofile|hsa-runtime|amdhip|register", x)
            )
        )
        status = " ".join(x for x in lc.read(f"/proc/{pid}/status").splitlines() if re.match(r"VmRSS|Threads", x))
        _rc, mq, _ = lc.capture([*lc.sudo_prefix(), "cat", "/sys/kernel/debug/kfd/mqds"], env=env, timeout=60)
        qc: collections.Counter = collections.Counter()
        cur = None
        for x in mq.splitlines():
            if x.startswith("Process "):
                cur = x.split()[1]
            elif "queue on device" in x and cur == str(pid):
                qc[" ".join(x.split()[:2])] += 1
        queues = " ".join(f"{v} {k}" for k, v in qc.items())
    try:
        rc = lc.shell_rc(w.wait(timeout=left()))
    except subprocess.TimeoutExpired:
        lc.kill_group(w.pid)
        rc = lc.shell_rc(w.wait())
    t1 = time.time()
    tr = ""
    if inst:
        tee(f"{inst}/tracing_on", "0", env)
        _rc, tr, _ = lc.capture([*lc.sudo_prefix(), "cat", f"{inst}/trace"], env=env, timeout=120)
    tpc: collections.Counter = collections.Counter()
    for x in tr.splitlines():
        if x.startswith("#"):
            continue
        m = next((f[:-1] for f in x.split() if re.match(r"^[a-z_0-9]+:$", f)), None)
        if m:
            tpc[m] += 1
    if inst:
        for ev in EVENTS:
            tee(f"{inst}/events/{ev}/enable", "0", env)
    b = re.search(r"ns_per_op=([0-9.]*)", lc.read(d / "run.log"))
    lc.log(f"== {mode} rc={rc} wall_ms={int((t1 - t0) * 1000)} launch_sync_ns={b.group(1) if b else 'NA'}")
    lc.log(f"   ioctls: {';'.join(ioctl_counts(d / 'strace_ioctl.txt')[:8])}")
    sc = [x.split() for x in lc.read(d / "strace_summary.txt").splitlines()[2:]]
    lc.log(f"   syscalls(top): {' '.join(f'{p[-1]}={p[3]}' for p in sc if len(p) >= 5 and p[-1] != 'total')[:400]}")
    lc.log(f"   threads: {threads}")
    lc.log(f"   fds: {fds}")
    lc.log(f"   libs: {libs}")
    lc.log(f"   queues: {queues} {status}")
    tp = ";".join(f"{v} {k}" for k, v in tpc.most_common(8)) if inst else "unavailable(no_tracefs_instance)"
    lc.log(f"   tracepoints: {tp}")
    for t in ("t1", "t2", "t3"):
        lc.rm(d / t)


if __name__ == "__main__":
    raise SystemExit(main())
