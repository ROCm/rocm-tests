# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Launch worker processes with a given hipFile environment and collect JSON results."""

import json
import os
import signal
import subprocess
import sys
import time

from .hip import ROCM_PATH
from .workerlib import RESULT_MARKER

COMMON_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WORKER_DIRS = [os.path.join(COMMON_ROOT, "workers")]

# Environment presets that select the hipFile data path.
MODES = {
    # Fallback disabled so ineligible I/O is an error, which proves every byte took the direct path.
    "fastpath_strict": {"HIPFILE_ALLOW_COMPAT_MODE": "false"},
    "auto": {},
    "compat": {"HIPFILE_FORCE_COMPAT_MODE": "true"},
}
_HIPFILE_ENV = (
    "HIPFILE_FORCE_COMPAT_MODE",
    "HIPFILE_ALLOW_COMPAT_MODE",
    "HIPFILE_UNSUPPORTED_FILE_SYSTEMS",
    "HIPFILE_ASYNC_BUFFER_SIZE",
)
# Variables forwarded through sudo for root workers.
_ROOT_KEEP_PREFIXES = ("HIPFILE_", "HFTEST_", "HIP_", "HF_FAULT_", "ROCR_", "AMD_", "PYTHON")
_ROOT_KEEP = ("LD_PRELOAD", "LD_LIBRARY_PATH", "ROCM_PATH", "PATH", "HOME", "XDG_CACHE_HOME")


class WorkerError(AssertionError):
    pass


def add_worker_dir(path):
    """Register a suite's workers/ directory (searched before the common one)."""
    path = os.path.abspath(path)
    if path not in _WORKER_DIRS:
        _WORKER_DIRS.insert(0, path)


def worker_path(worker):
    for d in _WORKER_DIRS:
        p = os.path.join(d, worker + ".py")
        if os.path.exists(p):
            return p
    raise WorkerError(f"worker {worker!r} not found in {_WORKER_DIRS}")


def base_env():
    """os.environ with ROCM_PATH pointing at the ROCm install the harness resolved.

    CMake's HIP language support and ROCm tools read $ROCM_PATH, so a stale value
    (e.g. from a removed install) would otherwise leak into every child process.
    """
    env = dict(os.environ)
    if not os.path.isdir(env.get("ROCM_PATH") or ""):
        env["ROCM_PATH"] = ROCM_PATH
    return _kernel_guard(env)


def _kernel_guard(env):
    """Force the POSIX path when the plugin flagged the kernel as unsafe for fastpath DMA."""
    if env.get("HFTEST_FORCE_COMPAT"):
        env.pop("HIPFILE_ALLOW_COMPAT_MODE", None)
        env["HIPFILE_FORCE_COMPAT_MODE"] = "true"
    return env


def worker_env(mode, gpu=None, extra=None):
    env = base_env()
    for k in _HIPFILE_ENV:
        env.pop(k, None)
    env["HIPFILE_STATS_LEVEL"] = env.get("HFTEST_STATS_LEVEL", "3")
    paths = [COMMON_ROOT, os.path.join(COMMON_ROOT, "workers"), *_WORKER_DIRS]
    env["PYTHONPATH"] = os.pathsep.join([*paths, env.get("PYTHONPATH", "")])
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if gpu is not None:
        env["HIP_VISIBLE_DEVICES"] = str(gpu)
    env.update(MODES[mode] if mode else {})
    env.update(extra or {})
    for k in [k for k, v in env.items() if v is None]:
        del env[k]
    if env.get("HIP_VISIBLE_DEVICES") == "":
        del env["HIP_VISIBLE_DEVICES"]
    return _kernel_guard(env)


def root_wrapper(env):
    keep = [k for k in env if k.startswith(_ROOT_KEEP_PREFIXES) or k in _ROOT_KEEP]
    return ["sudo", "-n", "env"] + [f"{k}={env[k]}" for k in keep]


def _cmd(worker, params, wrapper, python=None):
    return [*list(wrapper or []), python or sys.executable, worker_path(worker), "--params", json.dumps(params)]


def log_dir():
    return os.environ.get("HFTEST_LOG_DIR", "/tmp")


def spawn(worker, params, mode="auto", gpu=None, env=None, wrapper=None, log_path=None, as_root=False):
    """Start a worker without waiting; returns a Popen with .hf_log_path.

    ``HFTEST_PYTHON`` in ``env`` selects another interpreter (e.g. a venv) for the worker.
    """
    log_path = log_path or os.path.join(log_dir(), f"{worker}-{os.getpid()}-{time.monotonic_ns()}.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    full_env = worker_env(mode, gpu, env)
    if as_root:
        wrapper = root_wrapper(full_env) + list(wrapper or [])
    log = open(log_path, "w")  # noqa: SIM115
    p = subprocess.Popen(
        _cmd(worker, params, wrapper, full_env.get("HFTEST_PYTHON")),
        env=full_env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    p.hf_log_path = log_path
    p.hf_log = log
    p.hf_as_root = as_root
    return p


def kill(p, sig=signal.SIGKILL):
    """Signal the process group of `p` (started with start_new_session)."""
    try:
        if getattr(p, "hf_as_root", False):
            # "kill -9 -PGID" without "--" signals the caller's own group; the new
            # session keeps any such misparse away from this process.
            name = signal.Signals(sig).name[3:]
            subprocess.run(
                ["sudo", "-n", "kill", "-s", name, "--", f"-{p.pid}"],
                check=False,
                start_new_session=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            os.killpg(p.pid, sig)
    except ProcessLookupError:
        pass


def collect(p, timeout):
    try:
        p.wait(timeout=timeout)
    except subprocess.TimeoutExpired as err:
        kill(p)
        p.wait()
        p.hf_log.close()
        raise WorkerError(
            f"worker timed out after {timeout}s (hang?); log: {p.hf_log_path}\n" + tail(p.hf_log_path)
        ) from err
    p.hf_log.close()
    return parse(p.hf_log_path, p.returncode)


def tail(path, n=40):
    with open(path, errors="replace") as f:
        return "".join(f.readlines()[-n:])


def parse(log_path, returncode):
    result = None
    with open(log_path, errors="replace") as f:
        for line in f:
            if line.startswith(RESULT_MARKER):
                result = json.loads(line.split(RESULT_MARKER, 1)[1])
    if result is None:
        raise WorkerError(f"worker exited {returncode} without a result; log: {log_path}\n" + tail(log_path))
    result["returncode"] = returncode
    result["log"] = log_path
    return result


def run(
    worker,
    params,
    mode="auto",
    gpu=None,
    env=None,
    timeout=600,
    wrapper=None,
    expect_ok=True,
    as_root=False,
):
    res = collect(spawn(worker, params, mode, gpu, env, wrapper, as_root=as_root), timeout)
    if expect_ok and not res.get("ok"):
        raise WorkerError(f"{worker} [{mode}] failed: {res.get('error')}\n{res.get('traceback', '')}")
    if expect_ok and res.get("returncode"):
        raise WorkerError(
            f"{worker} [{mode}] reported success but exited {res['returncode']} "
            f"(crash during shutdown?); log: {res['log']}\n{tail(res['log'])}"
        )
    return res


def run_parallel(jobs, timeout=900):
    """jobs: list of dicts with spawn() kwargs. Starts all, then collects all."""
    procs = [spawn(**j) for j in jobs]
    results, errors = [], []
    for p in procs:
        try:
            results.append(collect(p, timeout))
        except WorkerError as e:
            errors.append(str(e))
            results.append({"ok": False, "error": str(e)})
    return results, errors


def run_cmd(cmd, env=None, timeout=600, cwd=None, mode=None, as_root=False, log_name=None):
    """Run an external program (example binary, tool) with a hipFile env; returns a dict."""
    full_env = worker_env(mode, None, env) if (mode or env) else base_env()
    if as_root:
        cmd = root_wrapper(full_env) + list(cmd)
    t0 = time.perf_counter()
    p = subprocess.Popen(
        cmd,
        env=full_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=cwd,
        errors="replace",
        start_new_session=True,
    )
    p.hf_as_root = as_root
    try:
        stdout, stderr = p.communicate(timeout=timeout)
        rc, timed_out = p.returncode, False
    except subprocess.TimeoutExpired:
        kill(p)
        stdout, stderr = p.communicate()
        rc, timed_out = None, True
    res = {
        "cmd": [str(c) for c in cmd],
        "rc": rc,
        "stdout": stdout,
        "stderr": stderr,
        "timed_out": timed_out,
        "wall_s": time.perf_counter() - t0,
    }
    if log_name:
        path = os.path.join(log_dir(), f"{log_name}-{time.monotonic_ns()}.log")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(f"$ {' '.join(res['cmd'])}\nrc={rc} timed_out={timed_out}\n")
            f.write("--- stdout ---\n" + stdout + "\n--- stderr ---\n" + stderr)
        res["log"] = path
    return res
