# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Builds (once, cached by source hash and GPU arch) and loads the HIP helper kernels."""

import ctypes
import fcntl
import hashlib
import os
import subprocess

from . import envprobe, hip

_SRC = os.path.join(os.path.dirname(__file__), "kernels.hip")


def cache_dir(sub):
    base = os.environ.get("HFTEST_BUILD_DIR") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "hftest"
    )
    path = os.path.join(base, sub)
    os.makedirs(path, exist_ok=True)
    return path


def offload_archs():
    """GPU targets to build for: $HFTEST_OFFLOAD_ARCH, else whatever amdgpu-arch reports."""
    env = os.environ.get("HFTEST_OFFLOAD_ARCH")
    if env:
        return sorted(set(env.split(",")))
    return envprobe.gpu_archs() or ["gfx942"]


def _build():
    archs = offload_archs()
    with open(_SRC, "rb") as f:
        digest = hashlib.sha1(f.read() + ",".join(archs).encode(), usedforsecurity=False).hexdigest()[:12]
    out_dir = cache_dir("kernels")
    so = os.path.join(out_dir, f"libhftest_kernels-{digest}.so")
    if os.path.exists(so):
        return so
    with open(os.path.join(out_dir, ".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not os.path.exists(so):
            hipcc = os.path.join(hip.ROCM_PATH, "bin", "hipcc")
            arch_flags = [f"--offload-arch={a}" for a in archs]
            tmp = so + f".tmp{os.getpid()}"
            subprocess.run([hipcc, "-O3", "-fPIC", "-shared", *arch_flags, "-o", tmp, _SRC], check=True)
            os.rename(tmp, so)
    return so


_lib = ctypes.CDLL(_build())
_u64, _vp = ctypes.c_uint64, ctypes.c_void_p
_ull_p = ctypes.POINTER(ctypes.c_ulonglong)
_lib.hft_fill.argtypes = [_vp, _u64, _u64, _u64, _vp]
_lib.hft_fill.restype = ctypes.c_int
_lib.hft_fill_const.argtypes = [_vp, _u64, ctypes.c_uint8, _vp]
_lib.hft_fill_const.restype = ctypes.c_int
_lib.hft_verify.argtypes = [_vp, _u64, _u64, _u64, _ull_p]
_lib.hft_verify.restype = ctypes.c_longlong
_lib.hft_compare.argtypes = [_vp, _vp, _u64, _ull_p]
_lib.hft_compare.restype = ctypes.c_longlong
_lib.hft_count_not_const.argtypes = [_vp, _u64, ctypes.c_uint8]
_lib.hft_count_not_const.restype = ctypes.c_longlong
_lib.hft_busy.argtypes = [_u64, ctypes.c_int, _vp]
_lib.hft_busy.restype = ctypes.c_int
_lib.hft_pattern_byte.argtypes = [_u64, _u64]
_lib.hft_pattern_byte.restype = ctypes.c_uint8


def fill(ptr, n, file_off, seed, stream=None):
    rc = _lib.hft_fill(ptr, n, file_off, seed, stream)
    if rc:
        raise hip.HipError("hft_fill", rc, "launch failed")


def fill_const(ptr, n, value, stream=None):
    rc = _lib.hft_fill_const(ptr, n, value, stream)
    if rc:
        raise hip.HipError("hft_fill_const", rc, "launch failed")


def verify(ptr, n, file_off, seed):
    """Returns (mismatch_count, first_bad_index or None). Synchronous."""
    first = ctypes.c_ulonglong()
    rc = _lib.hft_verify(ptr, n, file_off, seed, ctypes.byref(first))
    if rc < 0:
        raise hip.HipError("hft_verify", -rc, "verify failed")
    return rc, (first.value if rc else None)


def compare(a, b, n):
    """Byte-compare two device buffers; returns (mismatch_count, first_bad_index or None)."""
    first = ctypes.c_ulonglong()
    rc = _lib.hft_compare(a, b, n, ctypes.byref(first))
    if rc < 0:
        raise hip.HipError("hft_compare", -rc, "compare failed")
    return rc, (first.value if rc else None)


def count_not_const(ptr, n, value):
    rc = _lib.hft_count_not_const(ptr, n, value)
    if rc < 0:
        raise hip.HipError("hft_count_not_const", -rc, "count failed")
    return rc


def busy(cycles, blocks=304, stream=None):
    rc = _lib.hft_busy(cycles, blocks, stream)
    if rc:
        raise hip.HipError("hft_busy", rc, "launch failed")


def pattern_byte(seed, off):
    return _lib.hft_pattern_byte(seed, off)
