# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Helpers used inside worker processes (one process = one hipFile configuration)."""

import argparse
import json
import os
import resource
import sys
import threading
import time
import traceback

RESULT_MARKER = "HFTEST_RESULT "


def percentile(values, q):
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * q / 100.0
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def lat_summary(samples_s, prefix):
    ms = [s * 1e3 for s in samples_s]
    return {
        f"{prefix}_p50_ms": percentile(ms, 50),
        f"{prefix}_p99_ms": percentile(ms, 99),
        f"{prefix}_max_ms": max(ms) if ms else None,
        f"{prefix}_n": len(ms),
    }


def meminfo_kb(field):
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1])
    return 0


def rss_kb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    return 0


def open_fds():
    return len(os.listdir("/proc/self/fd"))


def process_vram():
    """Device memory held by this process, {KFD gpu_id: bytes}, from /sys/class/kfd/kfd/proc.
    Unlike hipMemGetInfo it excludes other processes on the GPU. None before HIP is initialised
    or without KFD."""
    d = f"/sys/class/kfd/kfd/proc/{os.getpid()}"
    try:
        names = [n for n in os.listdir(d) if n.startswith("vram_")]
    except OSError:
        return None
    out = {}
    for n in names:
        with open(os.path.join(d, n)) as f:
            out[int(n.removeprefix("vram_"))] = int(f.read())
    return out


def thread_count():
    return len(os.listdir("/proc/self/task"))


def cpu_seconds():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


class Measure:
    """Wall time, process CPU time, and system page-cache growth over a region."""

    def __enter__(self):
        self.t0, self.c0, self.pc0 = time.perf_counter(), cpu_seconds(), meminfo_kb("Cached")
        return self

    def __exit__(self, *exc):
        self.wall = time.perf_counter() - self.t0
        self.cpu = cpu_seconds() - self.c0
        self.page_cache_growth_mb = (meminfo_kb("Cached") - self.pc0) / 1024.0


def stats_delta(before, after):
    return {k: after[k] - before[k] for k in after}


def fastpath_share(delta, kind="reads"):
    fp, fb = delta[f"n_nvfs_{kind}"], delta[f"n_posix_{kind}"]
    return fp / (fp + fb) if fp + fb else None


def emit(result):
    sys.stdout.write(RESULT_MARKER + json.dumps(result, default=str) + "\n")
    sys.stdout.flush()


def base_parser(desc):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--params", default="{}", help="JSON parameters")
    return p


def run(main):
    """Run a worker main(params) -> dict, emitting the result or a structured error."""
    args = base_parser(main.__doc__ or "").parse_args()
    params = json.loads(args.params)
    try:
        res = main(params)
        res.setdefault("ok", True)
        emit(res)
    except Exception as e:
        emit(
            {
                "ok": False,
                "error": f"{type(e).__name__}: {e}",
                "error_type": type(e).__name__,
                "hipfile_err": getattr(e, "err", None),
                "errno": getattr(e, "errno", None),
                "traceback": traceback.format_exc(),
            }
        )
        sys.exit(1)


class Barrier:
    """File-based start barrier so multiple worker processes begin I/O together."""

    def __init__(self, path, parties):
        self.path, self.parties = path, parties

    def wait(self, timeout=120):
        with open(self.path, "a") as f:
            f.write(f"{os.getpid()}\n")
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with open(self.path) as f:
                if sum(1 for _ in f) >= self.parties:
                    return
            time.sleep(0.005)
        raise TimeoutError("barrier timeout")


class StopFlag:
    def __init__(self):
        self.ev = threading.Event()

    def set(self):
        self.ev.set()

    def __bool__(self):
        return self.ev.is_set()
