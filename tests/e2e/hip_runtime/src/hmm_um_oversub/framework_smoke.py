#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# hmm_um_framework_smoke: one inference-style step whose weights + KV cache exceed VRAM.
#
# PyTorch's default allocator uses hipMalloc, which can never exceed VRAM, so
# a footprint above VRAM would only ever reach a clean OOM. This script swaps
# in libhmm_um_managed_alloc.so (hipMallocManaged) before any CUDA/HIP
# allocation. Pass requires completion with correct values AND page_out rising
# in the KFD counters (the tensors really were evicted from VRAM). OOM is a
# fail. A missing torch import, allocator library, HIP symbols, unreadable KFD
# counters, or a device that does not report xnack+ is exit 2.
#
# The walk is chunked, like every C++ subtest. A single kernel over a whole
# 1.25x buffer hung for hours on MI325X, so no operation here touches more than
# --chunk-mib of a tensor, and every step runs under a per-step watchdog
# (--stall-sec). A stalled step writes diagnostics under
# <results-dir>/stall_diag/ before the process exits 1.

from __future__ import annotations

import argparse
from collections.abc import Callable
import contextlib
import ctypes
import os
import re
import subprocess
import sys
import threading
import time

EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_SETUP = 2

MIN_FREE_RAM = 16 << 30
KFD_PROC = "/sys/class/kfd/kfd/proc"


def parse_args() -> argparse.Namespace:
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description="HMM UM framework smoke")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--results-dir", default="results")
    p.add_argument("--oversub-factor", type=float, default=1.25)
    p.add_argument(
        "--alloc-lib",
        default=os.path.join(here, "build", "libhmm_um_managed_alloc.so"),
        help="managed-memory pluggable allocator built with this suite",
    )
    p.add_argument(
        "--stall-sec",
        type=int,
        default=300,
        help="wall budget of one step (one chunk of one operation); 0 disables",
    )
    p.add_argument(
        "--chunk-mib",
        type=int,
        default=4096,
        help="largest slice of a tensor any single operation may touch",
    )
    args = p.parse_args()
    if args.chunk_mib < 16:
        p.error("--chunk-mib must be >= 16")
    if args.stall_sec < 0:
        p.error("--stall-sec must be >= 0")
    return args


def try_import_torch():
    try:
        import torch

        return torch
    except Exception as exc:
        print(f"SETUP: torch import failed: {exc}", file=sys.stderr)
        return None


def host_ram_avail() -> int:
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError):
        return 0


def install_managed_allocator(torch, lib: str) -> tuple[int, str]:
    if not os.path.isfile(lib):
        return EXIT_SETUP, f"allocator library not found: {lib} (build the suite first)"
    try:
        from torch.cuda.memory import CUDAPluggableAllocator, change_current_allocator
    except ImportError as exc:
        return EXIT_SETUP, f"torch has no pluggable allocator API: {exc}"
    try:
        alloc = CUDAPluggableAllocator(lib, "hmm_um_managed_malloc", "hmm_um_managed_free")
        change_current_allocator(alloc)
    except Exception as exc:
        return EXIT_SETUP, f"could not install managed allocator: {exc}"
    return EXIT_PASS, "installed"


def read_kfd_counters(pid: int) -> tuple[int, int, int] | None:
    """Sum faults, page_in, page_out over every counters_<gpu> of this process.

    Mirrors read_kfd_counters() in hmm_um_oversub.cpp. Returns None if no GPU
    counter could be read, so the caller can fail closed.
    """
    base = os.path.join(KFD_PROC, str(pid))
    try:
        names = [n for n in os.listdir(base) if n.startswith("counters_")]
    except OSError:
        return None
    faults = page_in = page_out = 0
    ok = False
    for name in names:
        try:
            vals = []
            for field in ("faults", "page_in", "page_out"):
                with open(os.path.join(base, name, field)) as fh:
                    vals.append(int(fh.read().split()[0]))
        except (OSError, ValueError, IndexError):
            continue
        faults += vals[0]
        page_in += vals[1]
        page_out += vals[2]
        ok = True
    return (faults, page_in, page_out) if ok else None


# ---- Stall diagnostics ------------------------------------------------------
#
# Mirrors capture_stall_diagnostics() in hmm_um_oversub.cpp. A stalled step
# leaves, under <results-dir>/stall_diag/<step>-pid<pid>/:
#   summary.txt          step, pid, time, KFD counter totals
#   progress.txt         KFD counters and gpu_busy_percent sampled 3x, 5 s
#                        apart, ending in MOVING or FLAT
#   kfd_counters.txt     every file under /sys/class/kfd/kfd/proc/<pid>
#   proc_status.txt      /proc/<pid>/status
#   threads.txt          per thread: comm, stat, wchan, syscall, kernel stack
#   dmesg.txt            last 1000 kernel log lines (often denied inside a
#                        container or without CAP_SYSLOG)
#   amd_smi_process.txt  amd-smi process for the test GPU only


def _read_text(path: str, limit: int = 16384) -> str:
    try:
        with open(path, errors="replace") as fh:
            return fh.read(limit)
    except OSError as exc:
        return f"<unreadable: {exc}>\n"


def _dump_tree(path: str, depth: int, out: list[str]) -> None:
    try:
        names = sorted(n for n in os.listdir(path) if not n.startswith("."))
    except OSError as exc:
        out.append(f"{path}: cannot open ({exc})\n")
        return
    for n in names:
        full = os.path.join(path, n)
        if os.path.isdir(full):
            if depth > 0:
                _dump_tree(full, depth - 1, out)
            continue
        first = _read_text(full, 256).split("\n", 1)[0]
        out.append(f"{full} = {first}\n")


def _run_to_file(out_path: str, sec: int, argv: list[str]) -> None:
    # `timeout` bounds the command, so a hung dmesg or amd-smi cannot hold up
    # the exit.
    cmd = ["timeout", "-k", "2", str(sec), *argv]
    try:
        with open(out_path, "w") as fh:
            subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, timeout=sec + 10, check=False)
    except Exception as exc:
        with contextlib.suppress(OSError), open(out_path, "w") as fh:
            fh.write(f"could not run {argv[0] if argv else '?'}: {exc}\n")


def _progress_samples(pid: int, pci: str) -> str:
    """Three samples, 5 s apart: one snapshot cannot tell slow from wedged.

    KFD counters that still rise mean pages are still moving.
    gpu_busy_percent counts the GFX engine only, so it shows whether a kernel
    is executing; migration by the driver and SDMA (prefetch) reads 0 there.
    """
    kfd = os.path.join(KFD_PROC, str(pid))
    busy_path = f"/sys/bus/pci/devices/{pci}/gpu_busy_percent" if pci else ""
    lines = [
        f"test GPU pci={pci or '?'} (gpu_busy_percent is the GFX engine only; " "prefetch/SDMA migration reads 0)\n"
    ]
    sums: list[int] = []
    for i in range(3):
        if i:
            time.sleep(5)
        busy = _read_text(busy_path, 64).strip() if busy_path else ""
        if not busy.isdigit():
            busy = "-1"
        parts = [f"t={i * 5}s gpu_busy_percent={busy}"]
        total = 0
        try:
            names = sorted(n for n in os.listdir(kfd) if n.startswith("counters_"))
        except OSError:
            names = []
        for name in names:
            try:
                vals = []
                for field in ("faults", "page_in", "page_out"):
                    with open(os.path.join(kfd, name, field)) as fh:
                        vals.append(int(fh.read().split()[0]))
            except (OSError, ValueError, IndexError):
                continue
            if any(vals):
                parts.append(f"{name}: faults={vals[0]} page_in={vals[1]} page_out={vals[2]}")
                total += sum(vals)
        lines.append(" ".join(parts) + "\n")
        sums.append(total)
    moving = sums[-1] > sums[0]
    lines.append(
        "kfd counters over 10 s: "
        + ("MOVING (pages still migrating)\n" if moving else "FLAT (no migration activity)\n")
    )
    return "".join(lines)


def capture_stall_diagnostics(results_dir: str, label: str, stall_sec: int, pci: str = "") -> None:
    pid = os.getpid()
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", label) or "stall"
    root = os.path.join(results_dir, "stall_diag", f"{safe}-pid{pid}")
    try:
        os.makedirs(root, exist_ok=True)
    except OSError as exc:
        print(f"stall diagnostics: cannot create {root}: {exc}", file=sys.stderr, flush=True)
        return
    print(f"stall diagnostics: writing to {root}", file=sys.stderr, flush=True)

    def put(name: str, text: str) -> None:
        with contextlib.suppress(OSError), open(os.path.join(root, name), "w") as fh:
            fh.write(text)

    counters = read_kfd_counters(pid)
    kfd_line = (
        f"kfd totals: faults={counters[0]} page_in={counters[1]} page_out={counters[2]}"
        if counters
        else "kfd totals: unreadable"
    )
    put(
        "summary.txt",
        f"step: {label}\npid: {pid}\nstall_sec: {stall_sec}\nunix_time: {int(time.time())}\n{kfd_line}\n",
    )
    put("progress.txt", _progress_samples(pid, pci))
    tree: list[str] = []
    _dump_tree(os.path.join(KFD_PROC, str(pid)), 3, tree)
    put("kfd_counters.txt", "".join(tree))
    put("proc_status.txt", _read_text(f"/proc/{pid}/status"))

    threads: list[str] = []
    try:
        tids = sorted(os.listdir(f"/proc/{pid}/task"))
    except OSError as exc:
        tids = []
        threads.append(f"cannot open /proc/{pid}/task: {exc}\n")
    for tid in tids:
        threads.append(f"==== tid {tid} ====\n")
        for field in ("comm", "stat", "wchan", "syscall", "stack"):
            threads.append(f"{field}: {_read_text(f'/proc/{pid}/task/{tid}/{field}')}\n")
    put("threads.txt", "".join(threads))

    _run_to_file(os.path.join(root, "dmesg.txt"), 20, ["sh", "-c", "dmesg | tail -n 1000"])
    # The process has a context on every GPU, so the full listing shows an
    # entry per GPU; only the test GPU's entry says anything about the stall.
    # Fall back to the full listing if this amd-smi rejects a BDF for -g.
    if pci:
        smi = ["sh", "-c", f"echo 'test GPU pci={pci}'; amd-smi process -g {pci} || amd-smi process"]
    else:
        smi = ["amd-smi", "process"]
    _run_to_file(os.path.join(root, "amd_smi_process.txt"), 30, smi)


class StepWatchdog:
    """Ends the run if a single step takes longer than stall_sec.

    The step body runs on the main thread; this class only watches the clock
    from a side thread. On expiry it prints a FAIL line, writes diagnostics, and
    calls os._exit(EXIT_FAIL), because the main thread is blocked inside a HIP
    call that Python cannot interrupt. torch.cuda.synchronize() and
    Tensor.item() release the GIL while they wait, so the side thread keeps
    running during a hang.
    """

    def __init__(self, stall_sec: int, results_dir: str) -> None:
        self.stall_sec = stall_sec
        self.results_dir = results_dir
        # PCI address of the GPU under test, set once it is known.
        self.pci = ""
        self._lock = threading.Lock()
        self._label: str | None = None
        self._deadline = 0.0
        self._tripped = False
        if stall_sec > 0:
            threading.Thread(target=self._run, daemon=True).start()

    @contextlib.contextmanager
    def step(self, label: str):
        if self.stall_sec > 0:
            with self._lock:
                self._label = label
                self._deadline = time.monotonic() + self.stall_sec
        try:
            yield
        finally:
            with self._lock:
                self._label = None
                tripped = self._tripped
            if tripped:
                # The deadline passed first and diagnostics are being written.
                # The watchdog ends the process; do not start more GPU work.
                while True:
                    time.sleep(1)

    def _run(self) -> None:
        while True:
            time.sleep(0.2)
            with self._lock:
                if self._label is None or time.monotonic() < self._deadline:
                    continue
                label = self._label
                self._label = None
                self._tripped = True
            print(
                f"FAIL: framework_smoke step '{label}' stalled for {self.stall_sec} s "
                "with no completion (wedged migration or idle GPU wait)",
                file=sys.stderr,
                flush=True,
            )

            # However the capture below goes, the process must end.
            def deadman() -> None:
                time.sleep(90)
                os._exit(EXIT_FAIL)

            threading.Thread(target=deadman, daemon=True).start()
            capture_stall_diagnostics(self.results_dir, label, self.stall_sec, self.pci)
            os._exit(EXIT_FAIL)


def read_noretry() -> int | None:
    try:
        with open("/sys/module/amdgpu/parameters/noretry") as fh:
            return int(fh.read().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def require_fault_platform(props) -> tuple[int, str]:
    """Same gate as require_fault_platform() in hmm_um_oversub.cpp.

    The runtime reports the XNACK mode it actually enabled in the target ID.
    HSA_XNACK alone proves nothing: the driver can still refuse XNACK.
    """
    if getattr(props, "is_integrated", 0):
        return EXIT_SETUP, "integrated GPU (APU); discrete VRAM oversubscription does not apply"
    noretry = read_noretry()
    if noretry == 1:
        return EXIT_SETUP, "amdgpu.noretry=1 blocks recoverable page-fault retry"
    arch = getattr(props, "gcnArchName", "")
    if not arch:
        return EXIT_SETUP, "torch does not report gcnArchName, so XNACK mode cannot be confirmed"
    if "xnack+" not in arch:
        return EXIT_SETUP, (
            f"device reports {arch}; XNACK is not enabled for this process "
            "(needs HSA_XNACK=1, amdgpu.noretry=0, and an XNACK-capable part)"
        )
    print(
        f"platform: gcn={arch} HSA_XNACK={os.environ.get('HSA_XNACK', '<unset>')} noretry={noretry}",
        flush=True,
    )
    return EXIT_PASS, "ok"


def run_smoke(  # noqa: C901
    torch, device: int, factor: float, lib: str, chunk_bytes: int, wd: StepWatchdog
) -> tuple[int, str]:
    # Must run before anything initializes the caching allocator.
    rc, detail = install_managed_allocator(torch, lib)
    if rc != EXIT_PASS:
        return rc, detail

    if not torch.cuda.is_available():
        return EXIT_SETUP, "cuda/hip not available in this image"
    if device < 0 or device >= torch.cuda.device_count():
        return EXIT_SETUP, f"device {device} out of range"

    torch.cuda.set_device(device)
    if ctypes.CDLL(lib).hmm_um_managed_ready() != 1:
        return EXIT_SETUP, "allocator could not resolve HIP symbols from the loaded runtime"

    props = torch.cuda.get_device_properties(device)
    rc, detail = require_fault_platform(props)
    if rc != EXIT_PASS:
        return rc, detail

    total = int(props.total_memory)
    pci = ""
    if hasattr(props, "pci_bus_id"):
        wd.pci = (
            f"{getattr(props, 'pci_domain_id', 0):04x}:"
            f"{props.pci_bus_id:02x}:{getattr(props, 'pci_device_id', 0):02x}.0"
        )
        pci = f" pci={wd.pci}"
    target = int(total * factor)
    if target <= total:
        return EXIT_SETUP, f"--oversub-factor {factor} does not exceed VRAM"
    avail = host_ram_avail()
    if avail and target + MIN_FREE_RAM > avail:
        return EXIT_SETUP, f"host RAM {avail >> 20} MiB cannot back {target >> 20} MiB"

    # Two float16 buffers of target/2 bytes each: weights-like and KV-like.
    half_elems = target // 4
    chunk_elems = max(chunk_bytes // 2, 1)
    nchunks = (half_elems + chunk_elems - 1) // chunk_elems
    print(
        f"framework_smoke device={device}{pci} vram={total >> 20} MiB "
        f"target={target >> 20} MiB allocator=hipMallocManaged "
        f"chunk={chunk_elems * 2 >> 20} MiB chunks_per_tensor={nchunks} "
        f"stall_sec={wd.stall_sec}",
        flush=True,
    )

    # Counters are read after HIP init and before the first tensor, so the
    # delta covers only this workload. --pid=host in Docker keeps os.getpid()
    # equal to the PID the KFD proc directory is named after.
    before = read_kfd_counters(os.getpid())
    if before is None:
        return EXIT_SETUP, (
            f"KFD counters unreadable under {KFD_PROC}/{os.getpid()}; cannot show "
            "that page_out rose (in Docker, run with --pid=host)"
        )

    def span(i: int) -> tuple[int, int]:
        lo = i * chunk_elems
        return lo, min(half_elems, lo + chunk_elems)

    t0 = time.monotonic()

    def run_step(label: str, fn: Callable[[], object]):
        """Run fn, then wait for the GPU, all under the per-step watchdog."""
        with wd.step(label):
            result = fn()
            torch.cuda.synchronize(device)
        print(f"  framework_smoke {label} done at {time.monotonic() - t0:.1f} s", flush=True)
        return result

    try:
        dev = f"cuda:{device}"

        def alloc():
            return (
                torch.empty(half_elems, dtype=torch.float16, device=dev),
                torch.empty(half_elems, dtype=torch.float16, device=dev),
            )

        w, kv = run_step("alloc", alloc)

        # Pass 1: write the whole buffer, one slice at a time. By the end, the
        # early slices have been evicted to make room for the later ones.
        for i in range(nchunks):
            lo, hi = span(i)

            def fill(lo=lo, hi=hi):
                w[lo:hi].fill_(1.0)
                kv[lo:hi].fill_(0.5)

            run_step(f"fill chunk {i + 1}/{nchunks}", fill)

        # Pass 2: re-read every slice after the whole buffer was written, so
        # evicted slices must page back in intact. w = w * kv = 0.5 everywhere.
        lo_all, hi_all = 1.0, 0.0
        for i in range(nchunks):
            lo, hi = span(i)

            def mul_check(lo=lo, hi=hi):
                w[lo:hi].mul_(kv[lo:hi])
                return float(w[lo:hi].min().item()), float(w[lo:hi].max().item())

            cmin, cmax = run_step(f"mul+check chunk {i + 1}/{nchunks}", mul_check)
            if cmin != 0.5 or cmax != 0.5:
                return EXIT_FAIL, (f"wrong result in chunk {i + 1}/{nchunks}: min={cmin} max={cmax}, " "expected 0.5")
            lo_all = min(lo_all, cmin)
            hi_all = max(hi_all, cmax)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            return EXIT_FAIL, f"out of memory at {factor}x VRAM with managed memory: {exc}"
        return EXIT_FAIL, f"unexpected RuntimeError: {exc}"
    except Exception as exc:
        return EXIT_FAIL, f"{type(exc).__name__}: {exc}"

    after = read_kfd_counters(os.getpid())
    if after is None:
        return EXIT_SETUP, "KFD counters became unreadable during the run"
    df = after[0] - before[0]
    dpi = after[1] - before[1]
    dpo = after[2] - before[2]
    print(
        f"  framework_smoke kfd delta faults={df} page_in={dpi} page_out={dpo}",
        flush=True,
    )
    print(
        f"framework_smoke completed elements={2 * half_elems} min={lo_all} max={hi_all}",
        flush=True,
    )
    if dpo <= 0:
        return EXIT_SETUP, (
            "page_out did not increase; the tensors were never evicted from VRAM, "
            "so oversubscription was not exercised"
        )
    return EXIT_PASS, f"completed page_out_delta={dpo}"


def main() -> int:
    args = parse_args()
    os.makedirs(args.results_dir, exist_ok=True)
    # Always 1, even if the caller exported HSA_XNACK=0: this subtest is the
    # fault-driven path. The platform gate below confirms what the runtime
    # actually enabled. Must be set before torch initializes HIP.
    os.environ["HSA_XNACK"] = "1"
    wd = StepWatchdog(args.stall_sec, args.results_dir)

    torch = try_import_torch()
    if torch is None:
        return EXIT_SETUP

    rc, detail = run_smoke(torch, args.device, args.oversub_factor, args.alloc_lib, args.chunk_mib << 20, wd)
    if rc == EXIT_PASS:
        print(f"VERDICT: PASS framework_smoke detail={detail}")
    elif rc == EXIT_SETUP:
        print(f"SETUP: {detail}", file=sys.stderr)
    else:
        print(f"FAIL: {detail}", file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
