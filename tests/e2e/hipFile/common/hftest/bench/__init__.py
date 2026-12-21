# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Builds the native load generator (hf_bench.c) and runs it with a hipFile environment.

Python threads cannot drive small requests fast enough to show lock contention inside hipFile, so
IOPS, latency, per-process memory and driver reference-count races are measured by this C program.

It links the library named by HFTEST_HIPFILE_LIB (default: ROCm's) and compiles against the
hipfile.h in HFTEST_HIPFILE_INCLUDE, else the include/ directory of the same installation, else
ROCm's. The binary is cached per source, header, library file and compiler command.
"""

import fcntl
import hashlib
import json
import os
import shlex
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


def _include_dir(lib):
    env = os.environ.get("HFTEST_HIPFILE_INCLUDE")
    if env:
        return env
    sibling = os.path.join(os.path.dirname(os.path.dirname(lib)), "include")
    if os.path.exists(os.path.join(sibling, "hipfile.h")):
        return sibling
    return os.path.join(ROCM_PATH, "include")


def binary():
    """Path to hf_bench, built once per source, hipfile.h, hipFile library and compiler command."""
    lib = os.path.realpath(HIPFILE_LIB)
    inc, hip_lib = _include_dir(lib), os.path.join(ROCM_PATH, "lib")
    header = os.path.join(inc, "hipfile.h")
    if not os.path.exists(header):
        raise BenchError(f"no hipfile.h in {inc} (HFTEST_HIPFILE_INCLUDE names the directory)")
    cc = shlex.split(os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or "cc")
    flags = ["-O2", "-Wall", "-Wextra", "-pthread", f"-I{inc}"]
    # Old-style RPATH: LD_LIBRARY_PATH must not swap in another libhipfile than the one linked.
    link = [lib, "-Wl,--disable-new-dtags", f"-Wl,-rpath,{os.path.dirname(lib)}"]
    link += [f"-L{hip_lib}", f"-Wl,-rpath,{hip_lib}", "-lamdhip64"]
    digest = hashlib.sha1(usedforsecurity=False)
    for path in (_SRC, header):
        with open(path, "rb") as f:
            digest.update(f.read())
    st = os.stat(lib)
    digest.update(repr((cc, flags, link, st.st_size, st.st_mtime_ns)).encode())
    out = os.path.join(_cache(), f"hf_bench-{digest.hexdigest()[:12]}")
    if os.path.exists(out):
        return out
    with open(os.path.join(_cache(), ".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not os.path.exists(out):
            tmp = out + f".tmp{os.getpid()}"
            try:
                r = subprocess.run(
                    cc + flags + ["-o", tmp, _SRC] + link,
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
            except (OSError, subprocess.TimeoutExpired) as e:
                raise BenchError(f"building hf_bench failed: {e}") from e
            if r.returncode:
                raise BenchError(f"building hf_bench failed (exit {r.returncode}):\n" + (r.stdout + r.stderr)[-3000:])
            os.rename(tmp, out)
    return out


def command(mode, opts):
    cmd = [binary(), mode]
    for k, v in opts.items():
        if v is not None:
            cmd += ["--" + k.replace("_", "-"), str(int(v) if isinstance(v, bool) else v)]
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
                try:
                    res = json.loads(line)
                except ValueError:
                    res = None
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
