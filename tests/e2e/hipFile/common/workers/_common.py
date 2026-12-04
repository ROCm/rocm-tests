# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# isort: off
from hftest import hip
from hftest import hipfile as hf
from hftest import kernels
from hftest import pattern
from hftest import workerlib

# isort: on

__all__ = ["alloc", "gpu_verify", "hf", "hip", "init", "kernels", "pattern", "workerlib"]


def init(device=0, open_driver=True):
    hip.init()
    hip.set_device(device)
    if open_driver:
        hf.driver_open()
    return hf.path_summary()


def alloc(size, register=True, kind="device"):
    return hf.DeviceBuffer(size, register=register, kind=kind)


def gpu_verify(ptr, n, file_off, seed, what="buffer"):
    bad, first = kernels.verify(ptr, n, file_off, seed)
    if bad:
        raise AssertionError(
            f"data corruption in {what}: {bad} bad bytes, first at +{first} " f"(file offset {file_off + first})"
        )


def open_flags(write=False, odirect=True, create=False, truncate=False):
    f = os.O_RDWR if write else os.O_RDONLY
    if odirect:
        f |= os.O_DIRECT
    if create:
        f |= os.O_CREAT
    if truncate:
        f |= os.O_TRUNC
    return f
