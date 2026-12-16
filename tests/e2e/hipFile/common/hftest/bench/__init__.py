# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Builds the native load generator (hf_bench.c) and runs it with a hipFile environment.

Python threads cannot drive small requests fast enough to show lock contention inside hipFile, so
IOPS, latency, per-process memory and driver reference-count races are measured by this C program.
"""

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import time

from .. import runner
from ..hip import ROCM_PATH

_SRC = os.path.join(os.path.dirname(__file__), "hf_bench.c")
HIPFILE_LIB = os.environ.get("HFTEST_HIPFILE_LIB", os.path.join(ROCM_PATH, "lib", "libhipfile.so"))


class BenchError(AssertionError):
    pass


def _cache():
    base = os.environ.get("HFTEST_BUILD_DIR") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "hftest"
    )
    path = os.path.join(base, "bench")
    os.makedirs(path, exist_ok=True)
    return path


def binary():
    """Path to hf_bench, built once per source hash and hipFile library."""
    lib = os.path.realpath(HIPFILE_LIB)
    inc, hip_lib = os.path.join(ROCM_PATH, "include"), os.path.join(ROCM_PATH, "lib")
    with open(_SRC, "rb") as f:
        digest = hashlib.sha1(f.read() + f"{lib}:{inc}".encode(), usedforsecurity=False).hexdigest()[:12]
    out = os.path.join(_cache(), f"hf_bench-{digest}")
    if os.path.exists(out):
        return out
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or "cc"
    with open(os.path.join(_cache(), ".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not os.path.exists(out):
            tmp = out + f".tmp{os.getpid()}"
            subprocess.run(
                [
                    cc,
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-pthread",
                    f"-I{inc}",
                    "-o",
                    tmp,
                    _SRC,
                    lib,
                    f"-Wl,-rpath,{os.path.dirname(lib)}",
                    f"-L{hip_lib}",
                    f"-Wl,-rpath,{hip_lib}",
                    "-lamdhip64",
                ],
                check=True,
            )
            os.rename(tmp, out)
    return out


def command(mode, opts):
    cmd = [binary(), mode]
    for k, v in opts.items():
        if v is not None:
            cmd += ["--" + k.replace("_", "-"), str(v)]
    return cmd


def spawn(mode, opts, data_mode="fastpath_strict", gpu=None, env=None, name="hf_bench"):
    """Start hf_bench without waiting. ``data_mode`` is a runner preset, ``gpu`` the only GPU
    the process sees (as device 0)."""
    log = os.path.join(runner.log_dir(), f"{name}-{time.monotonic_ns()}.log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    cmd = command(mode, opts)
    f = open(log, "w")  # noqa: SIM115
    f.write("$ " + " ".join(cmd) + "\n")
    f.flush()
    p = subprocess.Popen(
        cmd,
        env=runner.worker_env(data_mode, gpu, env),
        stdout=f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    p.hf_log_path, p.hf_log = log, f
    return p


def collect(p, timeout=600):
    try:
        p.wait(timeout=timeout)
    except subprocess.TimeoutExpired as err:
        runner.kill(p)
        p.wait()
        p.hf_log.close()
        raise BenchError(
            f"hf_bench timed out after {timeout}s; log: {p.hf_log_path}\n" + runner.tail(p.hf_log_path)
        ) from err
    p.hf_log.close()
    res = None
    with open(p.hf_log_path, errors="replace") as f:
        for line in f:
            if line.startswith("{"):
                res = json.loads(line)
    if p.returncode or res is None:
        raise BenchError(f"hf_bench exited {p.returncode}; log: {p.hf_log_path}\n" + runner.tail(p.hf_log_path))
    res["log"] = p.hf_log_path
    return res


def run(mode, opts, data_mode="fastpath_strict", gpu=None, env=None, timeout=600, name="hf_bench"):
    return collect(spawn(mode, opts, data_mode, gpu, env, name), timeout)


def run_parallel(jobs, timeout=600):
    """jobs: spawn() keyword arguments. Starts every process, then collects them in order;
    a failed process yields None and its error."""
    procs = [spawn(**j) for j in jobs]
    out, errors = [], []
    for p in procs:
        try:
            out.append(collect(p, timeout))
        except BenchError as e:
            errors.append(str(e))
            out.append(None)
    return out, errors


def aggregate(results):
    """Combined rate of io runs that measured at the same time (start them on one barrier).

    ``overlap`` is the share of the mean measurement window during which every process was
    measuring; well below 1 the processes did not really run together.
    """
    ok = [r for r in results if r]
    if not ok:
        return None
    start, end = max(r["start_ns"] for r in ok), min(r["end_ns"] for r in ok)
    mean = sum(r["end_ns"] - r["start_ns"] for r in ok) / len(ok)
    return {
        "processes": len(ok),
        "iops": sum(r["iops"] for r in ok),
        "gbps": sum(r["gbps"] for r in ok),
        "errors": sum(r["errors"] for r in ok),
        "overlap": max(0.0, (end - start) / mean) if mean else 0.0,
    }
