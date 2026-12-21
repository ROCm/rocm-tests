# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Builds the LD_PRELOAD fastpath fault injector (hf_fault.c) and renders its environment."""

import fcntl
import hashlib
import json
import os
import shutil
import subprocess

_SRC = os.path.join(os.path.dirname(__file__), "hf_fault.c")

ENODEV = 19
EREMOTEIO = 121
EIO = 5
EINVAL = 22
ENOSPC = 28
# hipFile only retries fastpath failures through the POSIX backend for these errnos.
FALLBACK_ELIGIBLE = (ENODEV, EREMOTEIO)


def _cache():
    base = os.environ.get("HFTEST_BUILD_DIR") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "hftest"
    )
    path = os.path.join(base, "fault")
    os.makedirs(path, exist_ok=True)
    return path


def library():
    """Path to the built shim (built once per source hash)."""
    with open(_SRC, "rb") as f:
        digest = hashlib.sha1(f.read(), usedforsecurity=False).hexdigest()[:12]
    out = os.path.join(_cache(), f"libhf_fault-{digest}.so")
    if os.path.exists(out):
        return out
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or "cc"
    with open(os.path.join(_cache(), ".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not os.path.exists(out):
            tmp = out + f".tmp{os.getpid()}"
            subprocess.run([cc, "-O2", "-Wall", "-fPIC", "-shared", "-o", tmp, _SRC, "-ldl"], check=True)
            os.rename(tmp, out)
    return out


def env(mode, op="both", errno_=EIO, skip=0, count=-1, every=1, delay_us=0, log=None, hiperr=999):
    """Environment that preloads the shim with the given fault plan."""
    e = {
        "LD_PRELOAD": library(),
        "HF_FAULT_MODE": mode,
        "HF_FAULT_OP": op,
        "HF_FAULT_ERRNO": str(errno_),
        "HF_FAULT_HIPERR": str(hiperr),
        "HF_FAULT_SKIP": str(skip),
        "HF_FAULT_COUNT": str(count),
        "HF_FAULT_EVERY": str(every),
        "HF_FAULT_DELAY_US": str(delay_us),
    }
    if log:
        e["HF_FAULT_LOG"] = log
    return e


def read_log(path):
    """Summary lines written by the shim's destructor, one per process."""
    if not path or not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def totals(path):
    """Fastpath calls and injections summed over every process that logged to ``path``.

    With ``env("off", log=path)`` the shim injects nothing, so the call counts show
    whether a binary reached ``hipAmdFileRead``/``hipAmdFileWrite`` at all.
    """
    keys = ("read_calls", "write_calls", "read_injected", "write_injected")
    out = dict.fromkeys(keys, 0)
    for rec in read_log(path):
        for k in keys:
            out[k] += int(rec.get(k, 0))
    return out
