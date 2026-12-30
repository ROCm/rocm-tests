# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Minimal ctypes binding to rocprofiler-sdk roctx.

``torch.cuda.nvtx`` on ROCm links the legacy roctracer ``libroctx64``, which
``rocprofv3 --marker-trace`` does not necessarily capture.  Binding
``librocprofiler-sdk-roctx`` directly guarantees the markers land in the
rocprofv3 trace.  Without a profiler the calls are cheap no-ops inside the
library; if the library is missing every call is a Python no-op and
``library_path()`` says why (the run's result reports it).  Only the ROCm
build under test is searched ($ROCM_PATH or $ROCM_HOME, then TheRock's
rocm-sdk wheels): never /opt/rocm or the loader's search path, which may
hold another install's library.
"""

from collections.abc import Iterator
import contextlib
import ctypes
import importlib.util
import os
from pathlib import Path

_LIB_NAMES = ("librocprofiler-sdk-roctx.so", "librocprofiler-sdk-roctx.so.1")


def _wheel_lib_dirs() -> Iterator[Path]:
    """lib/ directories of TheRock ``rocm-sdk`` Python wheels, if installed."""
    for pkg in ("_rocm_sdk_devel", "_rocm_sdk_core"):
        try:
            spec = importlib.util.find_spec(pkg)
        except (ImportError, ValueError):
            continue
        for loc in (spec.submodule_search_locations or []) if spec else []:
            yield Path(loc) / "lib"


def _candidate_paths() -> Iterator[str]:
    for env in ("ROCM_PATH", "ROCM_HOME"):
        root = os.environ.get(env)
        if root:
            for name in _LIB_NAMES:
                yield str(Path(root) / "lib" / name)
    for lib_dir in _wheel_lib_dirs():
        for name in _LIB_NAMES:
            yield str(lib_dir / name)


def _load() -> ctypes.CDLL | None:
    if os.environ.get("ROCM_TEST_PROFILER_DISABLE_ROCTX") == "1":
        return None
    for path in _candidate_paths():
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        lib.roctxRangePushA.argtypes = [ctypes.c_char_p]
        lib.roctxRangePushA.restype = ctypes.c_int
        lib.roctxRangePop.argtypes = []
        lib.roctxRangePop.restype = ctypes.c_int
        lib.roctxMarkA.argtypes = [ctypes.c_char_p]
        lib.roctxMarkA.restype = None
        return lib
    return None


_LIB = _load()


def available() -> bool:
    return _LIB is not None


def library_path() -> str:
    """The loaded library, or why there is none."""
    if _LIB is not None:
        return str(getattr(_LIB, "_name", ""))
    if os.environ.get("ROCM_TEST_PROFILER_DISABLE_ROCTX") == "1":
        return "missing: disabled (ROCM_TEST_PROFILER_DISABLE_ROCTX=1), markers not emitted"
    return (
        "missing: no librocprofiler-sdk-roctx in $ROCM_PATH/lib, $ROCM_HOME/lib or the rocm-sdk wheels, "
        "markers not emitted"
    )


def push(name: str) -> None:
    if _LIB is not None:
        _LIB.roctxRangePushA(name.encode())


def pop() -> None:
    if _LIB is not None:
        _LIB.roctxRangePop()


def mark(name: str) -> None:
    if _LIB is not None:
        _LIB.roctxMarkA(name.encode())


@contextlib.contextmanager
def range_(name: str, enabled: bool = True) -> Iterator[None]:
    if not enabled:
        yield
        return
    push(name)
    try:
        yield
    finally:
        pop()


MEASURE_RANGE = "rpo:measure"
