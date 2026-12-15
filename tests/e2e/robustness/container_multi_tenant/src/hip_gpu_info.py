# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Report the HIP-visible GPU's PCI BDF and free VRAM as JSON."""

import ctypes
import ctypes.util
import json


def _check(status: int, operation: str) -> None:
    if status != 0:
        raise SystemExit(f"{operation} failed with HIP status {status}")


def main() -> None:
    library = ctypes.util.find_library("amdhip64")
    if not library:
        raise SystemExit("libamdhip64 was not found")

    hip = ctypes.CDLL(library)
    count = ctypes.c_int()
    hip.hipGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
    hip.hipGetDeviceCount.restype = ctypes.c_int
    _check(hip.hipGetDeviceCount(ctypes.byref(count)), "hipGetDeviceCount")
    if count.value < 1:
        raise SystemExit("No HIP-visible GPU")

    hip.hipSetDevice.argtypes = [ctypes.c_int]
    hip.hipSetDevice.restype = ctypes.c_int
    _check(hip.hipSetDevice(0), "hipSetDevice")

    bus_id = ctypes.create_string_buffer(64)
    hip.hipDeviceGetPCIBusId.argtypes = [ctypes.POINTER(ctypes.c_char), ctypes.c_int, ctypes.c_int]
    hip.hipDeviceGetPCIBusId.restype = ctypes.c_int
    _check(hip.hipDeviceGetPCIBusId(bus_id, len(bus_id), 0), "hipDeviceGetPCIBusId")

    free_bytes = ctypes.c_size_t()
    total_bytes = ctypes.c_size_t()
    hip.hipMemGetInfo.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    hip.hipMemGetInfo.restype = ctypes.c_int
    _check(hip.hipMemGetInfo(ctypes.byref(free_bytes), ctypes.byref(total_bytes)), "hipMemGetInfo")

    print(json.dumps({"bdf": bus_id.value.decode("ascii"), "free_bytes": free_bytes.value}))


if __name__ == "__main__":
    main()
