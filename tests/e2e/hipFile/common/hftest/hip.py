# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Minimal ctypes binding for the HIP runtime calls the hipFile suites need."""

import ctypes
import os


def _rocm_path():
    for cand in (os.environ.get("HFTEST_ROCM_PATH"), os.environ.get("ROCM_PATH"), "/opt/rocm"):
        if cand and os.path.exists(os.path.join(cand, "lib", "libamdhip64.so")):
            return cand
    raise RuntimeError("ROCm not found; set HFTEST_ROCM_PATH")


ROCM_PATH = _rocm_path()

hipMemcpyHostToDevice = 1  # noqa: N816
hipMemcpyDeviceToHost = 2  # noqa: N816
hipMemcpyDeviceToDevice = 3  # noqa: N816
hipStreamDefault = 0  # noqa: N816
hipStreamNonBlocking = 1  # noqa: N816
hipMemAttachGlobal = 1  # noqa: N816
hipStreamCaptureModeGlobal = 0  # noqa: N816
hipStreamCaptureModeRelaxed = 2  # noqa: N816
hipDeviceAttributePciDomainID = 87  # noqa: N816  # informational only; prefer pci_bus_id()


class HipError(RuntimeError):
    def __init__(self, func, code, msg):
        super().__init__(f"{func} failed: {code} ({msg})")
        self.code = code


class _Uuid(ctypes.Structure):
    _fields_ = [("bytes", ctypes.c_ubyte * 16)]


def _load():
    lib = ctypes.CDLL(os.path.join(ROCM_PATH, "lib", "libamdhip64.so"), mode=ctypes.RTLD_GLOBAL)
    vp, sz, i, u = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_uint
    pvp = ctypes.POINTER(vp)
    sigs = {
        "hipInit": [u],
        "hipGetDeviceCount": [ctypes.POINTER(i)],
        "hipSetDevice": [i],
        "hipGetDevice": [ctypes.POINTER(i)],
        "hipMalloc": [pvp, sz],
        "hipMallocManaged": [pvp, sz, u],
        "hipFree": [vp],
        "hipHostMalloc": [pvp, sz, u],
        "hipHostFree": [vp],
        "hipMemcpy": [vp, vp, sz, i],
        "hipMemcpyAsync": [vp, vp, sz, i, vp],
        "hipMemcpyPeer": [vp, i, vp, i, sz],
        "hipMemcpyPeerAsync": [vp, i, vp, i, sz, vp],
        "hipMemset": [vp, i, sz],
        "hipMemGetInfo": [ctypes.POINTER(sz), ctypes.POINTER(sz)],
        "hipDeviceSynchronize": [],
        "hipDeviceCanAccessPeer": [ctypes.POINTER(i), i, i],
        "hipDeviceEnablePeerAccess": [i, u],
        "hipStreamCreateWithPriority": [pvp, u, i],
        "hipStreamSynchronize": [vp],
        "hipStreamDestroy": [vp],
        "hipStreamQuery": [vp],
        "hipDeviceGetStreamPriorityRange": [ctypes.POINTER(i), ctypes.POINTER(i)],
        "hipDeviceGetUuid": [ctypes.POINTER(_Uuid), i],
        "hipDeviceGetPCIBusId": [ctypes.c_char_p, i, i],
        "hipDeviceGetName": [ctypes.c_char_p, i, i],
        "hipDeviceTotalMem": [ctypes.POINTER(sz), i],
        "hipRuntimeGetVersion": [ctypes.POINTER(i)],
        "hipEventCreate": [pvp],
        "hipEventRecord": [vp, vp],
        "hipEventSynchronize": [vp],
        "hipEventElapsedTime": [ctypes.POINTER(ctypes.c_float), vp, vp],
        "hipEventDestroy": [vp],
        "hipStreamBeginCapture": [vp, i],
        "hipStreamEndCapture": [vp, pvp],
        "hipStreamIsCapturing": [vp, ctypes.POINTER(i)],
        "hipGraphInstantiate": [pvp, vp, vp, ctypes.c_char_p, sz],
        "hipGraphLaunch": [vp, vp],
        "hipGraphExecDestroy": [vp],
        "hipGraphDestroy": [vp],
    }
    for name, args in sigs.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = ctypes.c_int
    lib.hipGetErrorString.argtypes = [ctypes.c_int]
    lib.hipGetErrorString.restype = ctypes.c_char_p
    lib.hipGetLastError.argtypes = []
    lib.hipGetLastError.restype = ctypes.c_int
    return lib


_lib = _load()


def error_string(code):
    s = _lib.hipGetErrorString(code)
    return s.decode() if s else str(code)


def check(func, code):
    if code != 0:
        raise HipError(func, code, error_string(code))


def raw(name, *args):
    """Call a bound HIP function and return its raw hipError_t (for negative tests)."""
    return getattr(_lib, name)(*args)


def init():
    check("hipInit", _lib.hipInit(0))


def device_count():
    n = ctypes.c_int()
    check("hipGetDeviceCount", _lib.hipGetDeviceCount(ctypes.byref(n)))
    return n.value


def set_device(dev):
    check("hipSetDevice", _lib.hipSetDevice(dev))


def get_device():
    d = ctypes.c_int()
    check("hipGetDevice", _lib.hipGetDevice(ctypes.byref(d)))
    return d.value


def runtime_version():
    v = ctypes.c_int()
    check("hipRuntimeGetVersion", _lib.hipRuntimeGetVersion(ctypes.byref(v)))
    return v.value


def malloc(size):
    p = ctypes.c_void_p()
    check("hipMalloc", _lib.hipMalloc(ctypes.byref(p), size))
    return p.value


def malloc_managed(size):
    p = ctypes.c_void_p()
    check("hipMallocManaged", _lib.hipMallocManaged(ctypes.byref(p), size, hipMemAttachGlobal))
    return p.value


def free(ptr):
    check("hipFree", _lib.hipFree(ptr))


def host_malloc(size):
    p = ctypes.c_void_p()
    check("hipHostMalloc", _lib.hipHostMalloc(ctypes.byref(p), size, 0))
    return p.value


def host_free(ptr):
    check("hipHostFree", _lib.hipHostFree(ptr))


def memcpy(dst, src, size, kind):
    check("hipMemcpy", _lib.hipMemcpy(dst, src, size, kind))


def memcpy_async(dst, src, size, kind, stream):
    check("hipMemcpyAsync", _lib.hipMemcpyAsync(dst, src, size, kind, stream))


def memcpy_peer(dst, dst_dev, src, src_dev, size, stream=None):
    if stream is None:
        check("hipMemcpyPeer", _lib.hipMemcpyPeer(dst, dst_dev, src, src_dev, size))
    else:
        check(
            "hipMemcpyPeerAsync",
            _lib.hipMemcpyPeerAsync(dst, dst_dev, src, src_dev, size, stream),
        )


def can_access_peer(dev, peer):
    v = ctypes.c_int()
    check("hipDeviceCanAccessPeer", _lib.hipDeviceCanAccessPeer(ctypes.byref(v), dev, peer))
    return bool(v.value)


def enable_peer_access(peer):
    rc = _lib.hipDeviceEnablePeerAccess(peer, 0)
    if rc not in (0, 704):  # 704 = hipErrorPeerAccessAlreadyEnabled
        check("hipDeviceEnablePeerAccess", rc)


def memset(ptr, value, size):
    check("hipMemset", _lib.hipMemset(ptr, value, size))


def mem_info():
    free_b, total_b = ctypes.c_size_t(), ctypes.c_size_t()
    check("hipMemGetInfo", _lib.hipMemGetInfo(ctypes.byref(free_b), ctypes.byref(total_b)))
    return free_b.value, total_b.value


def total_mem(dev):
    t = ctypes.c_size_t()
    check("hipDeviceTotalMem", _lib.hipDeviceTotalMem(ctypes.byref(t), dev))
    return t.value


def synchronize():
    check("hipDeviceSynchronize", _lib.hipDeviceSynchronize())


def stream_create(priority=0, flags=hipStreamNonBlocking):
    s = ctypes.c_void_p()
    check(
        "hipStreamCreateWithPriority",
        _lib.hipStreamCreateWithPriority(ctypes.byref(s), flags, priority),
    )
    return s.value


def stream_priority_range():
    least, greatest = ctypes.c_int(), ctypes.c_int()
    check(
        "hipDeviceGetStreamPriorityRange",
        _lib.hipDeviceGetStreamPriorityRange(ctypes.byref(least), ctypes.byref(greatest)),
    )
    return least.value, greatest.value


def stream_synchronize(stream):
    check("hipStreamSynchronize", _lib.hipStreamSynchronize(stream))


def stream_query(stream):
    """0 when all work on the stream is complete, 600 (hipErrorNotReady) while busy."""
    return _lib.hipStreamQuery(stream)


def stream_destroy(stream):
    check("hipStreamDestroy", _lib.hipStreamDestroy(stream))


def event_create():
    e = ctypes.c_void_p()
    check("hipEventCreate", _lib.hipEventCreate(ctypes.byref(e)))
    return e.value


def event_record(event, stream=None):
    check("hipEventRecord", _lib.hipEventRecord(event, stream))


def event_synchronize(event):
    check("hipEventSynchronize", _lib.hipEventSynchronize(event))


def event_elapsed_ms(start, end):
    ms = ctypes.c_float()
    check("hipEventElapsedTime", _lib.hipEventElapsedTime(ctypes.byref(ms), start, end))
    return ms.value


def event_destroy(event):
    check("hipEventDestroy", _lib.hipEventDestroy(event))


def stream_begin_capture(stream, mode=hipStreamCaptureModeGlobal):
    return _lib.hipStreamBeginCapture(stream, mode)


def stream_end_capture(stream):
    g = ctypes.c_void_p()
    rc = _lib.hipStreamEndCapture(stream, ctypes.byref(g))
    return rc, g.value


def graph_instantiate(graph):
    ge = ctypes.c_void_p()
    rc = _lib.hipGraphInstantiate(ctypes.byref(ge), graph, None, None, 0)
    return rc, ge.value


def graph_launch(graph_exec, stream):
    return _lib.hipGraphLaunch(graph_exec, stream)


def graph_destroy(graph=None, graph_exec=None):
    if graph_exec:
        _lib.hipGraphExecDestroy(graph_exec)
    if graph:
        _lib.hipGraphDestroy(graph)


def last_error():
    return _lib.hipGetLastError()


def device_uuid(dev):
    u = _Uuid()
    check("hipDeviceGetUuid", _lib.hipDeviceGetUuid(ctypes.byref(u), dev))
    return bytes(u.bytes)


def pci_bus_id(dev):
    buf = ctypes.create_string_buffer(64)
    check("hipDeviceGetPCIBusId", _lib.hipDeviceGetPCIBusId(buf, 64, dev))
    return buf.value.decode().lower()


def device_name(dev):
    buf = ctypes.create_string_buffer(256)
    check("hipDeviceGetName", _lib.hipDeviceGetName(buf, 256, dev))
    return buf.value.decode()


def to_host(dev_ptr, size, offset=0):
    """Copy device memory into a new bytearray."""
    out = bytearray(size)
    if size:
        host = (ctypes.c_char * size).from_buffer(out)
        memcpy(ctypes.addressof(host), dev_ptr + offset, size, hipMemcpyDeviceToHost)
    return out


def from_host(dev_ptr, data, offset=0):
    if not data:
        return
    buf = (ctypes.c_char * len(data)).from_buffer_copy(data)
    memcpy(dev_ptr + offset, ctypes.addressof(buf), len(data), hipMemcpyHostToDevice)
