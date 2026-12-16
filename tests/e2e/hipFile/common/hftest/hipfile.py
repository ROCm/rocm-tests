# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""ctypes binding for libhipfile (hipfile.h, 0.6.x).

ctypes releases the GIL around every foreign call, so Python threads issuing
hipFile I/O run concurrently, like the official Cython bindings.
"""

import ctypes
import os
import time

from . import hip

HIPFILE_LIB = os.environ.get("HFTEST_HIPFILE_LIB", os.path.join(hip.ROCM_PATH, "lib", "libhipfile.so"))

BASE_ERR = 5000
# hipFileOpError_t (hipfile.h); values mirror cuFile's CU_FILE_* codes.
ERR = {
    "Success": 0,
    "DriverNotInitialized": 5001,
    "DriverInvalidProps": 5002,
    "DriverUnsupportedLimit": 5003,
    "DriverVersionMismatch": 5004,
    "DriverVersionReadError": 5005,
    "DriverClosing": 5006,
    "PlatformNotSupported": 5007,
    "IONotSupported": 5008,
    "DeviceNotSupported": 5009,
    "DriverError": 5010,
    "HipDriverError": 5011,
    "HipPointerInvalid": 5012,
    "HipMemoryTypeInvalid": 5013,
    "HipPointerRangeError": 5014,
    "HipContextMismatch": 5015,
    "InvalidMappingSize": 5016,
    "InvalidMappingRange": 5017,
    "InvalidFileType": 5018,
    "InvalidFileOpenFlag": 5019,
    "DIONotSet": 5020,
    "InvalidValue": 5022,
    "MemoryAlreadyRegistered": 5023,
    "MemoryNotRegistered": 5024,
    "PermissionDenied": 5025,
    "DriverAlreadyOpen": 5026,
    "HandleNotRegistered": 5027,
    "HandleAlreadyRegistered": 5028,
    "DeviceNotFound": 5029,
    "InternalError": 5030,
    "GetNewFDFailed": 5031,
    "DriverSetupError": 5033,
    "IODisabled": 5034,
    "BatchSubmitFailed": 5035,
    "GPUMemoryPinningFailed": 5036,
    "BatchFull": 5037,
    "AsyncNotSupported": 5038,
}
ERR_NAME = {v: k for k, v in ERR.items()}

HandleTypeOpaqueFD = 1
HandleTypeOpaqueWin32 = 2
HandleTypeUserspaceFS = 3

BatchRead = 0
BatchWrite = 1

STATUS = {
    1: "Waiting",
    2: "Pending",
    4: "Invalid",
    8: "Canceled",
    16: "Complete",
    32: "Timeout",
    64: "Failed",
}
StatusComplete = 16
StatusFailed = 64
StatusCanceled = 8

STREAM_FIXED_BUF_OFFSET = 1
STREAM_FIXED_FILE_OFFSET = 1 << 1
STREAM_FIXED_FILE_SIZE = 1 << 2
STREAM_PAGE_ALIGNED_INPUTS = 1 << 3

MAX_GPUS = 16
MAX_BATCH = 128

# hipFileSizeTConfigParameter_t / hipFileBoolConfigParameter_t / hipFileStringConfigParameter_t
PARAM_SIZE_T = [
    "ProfileStats",
    "ExecutionMaxIOQueueDepth",
    "ExecutionMaxIOThreads",
    "ExecutionMinIOThresholdSizeKB",
    "ExecutionMaxRequestParallelism",
    "PropertiesMaxDirectIOSizeKB",
    "PropertiesMaxDeviceCacheSizeKB",
    "PropertiesPerBufferCacheSizeKB",
    "PropertiesMaxDevicePinnedMemSizeKB",
    "PropertiesIOBatchsize",
    "PollthresholdSizeKB",
    "PropertiesBatchIOTimeoutMs",
]
PARAM_BOOL = [
    "PropertiesUsePollMode",
    "PropertiesAllowCompatMode",
    "ForceCompatMode",
    "FsMiscApiCheckAggressive",
    "ExecutionParallelIO",
    "ProfileNvtx",
    "PropertiesAllowSystemMemory",
    "UsePcip2pdma",
    "PreferIOUring",
    "ForceOdirectMode",
    "SkipTopologyDetection",
    "StreamMemopsBypass",
]
PARAM_STRING = ["LoggingLevel", "EnvLogfilePath", "LogDir"]

u64 = ctypes.c_uint64


class HipFileErrorT(ctypes.Structure):
    _fields_ = [("err", ctypes.c_int), ("hip_drv_err", ctypes.c_int)]


class _HandleUnion(ctypes.Union):
    _fields_ = [("fd", ctypes.c_int), ("hFile", ctypes.c_void_p)]


class Descr(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("handle", _HandleUnion), ("fs_ops", ctypes.c_void_p)]


class _Nvfs(ctypes.Structure):
    _fields_ = [
        ("major_version", ctypes.c_uint),
        ("minor_version", ctypes.c_uint),
        ("poll_thresh_size", u64),
        ("max_direct_io_size", u64),
        ("driver_status_flags", ctypes.c_uint),
        ("driver_control_flags", ctypes.c_uint),
    ]


class DriverProps(ctypes.Structure):
    _fields_ = [
        ("nvfs", _Nvfs),
        ("feature_flags", ctypes.c_uint),
        ("max_device_cache_size", u64),
        ("per_buffer_cache_size", u64),
        ("max_device_pinned_mem_size", u64),
        ("max_batch_io_count", ctypes.c_uint),
        ("max_batch_io_timeout_msecs", ctypes.c_uint),
    ]


class _BatchParams(ctypes.Structure):
    _fields_ = [
        ("devPtr_base", ctypes.c_void_p),
        ("file_offset", ctypes.c_int64),
        ("devPtr_offset", ctypes.c_int64),
        ("size", ctypes.c_size_t),
    ]


class _ParamsUnion(ctypes.Union):
    _fields_ = [("batch", _BatchParams)]


class IOParams(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_int),
        ("u", _ParamsUnion),
        ("fh", ctypes.c_void_p),
        ("opcode", ctypes.c_int),
        ("cookie", ctypes.c_void_p),
    ]


class IOEvents(ctypes.Structure):
    _fields_ = [("cookie", ctypes.c_void_p), ("status", ctypes.c_int), ("ret", ctypes.c_size_t)]


class Timespec(ctypes.Structure):
    _fields_ = [("tv_sec", ctypes.c_long), ("tv_nsec", ctypes.c_long)]


class OpCounter(ctypes.Structure):
    _fields_ = [("ok", u64), ("err", u64)]


_L1_COUNTERS_A = [
    "read_ops",
    "write_ops",
    "hdl_register_ops",
    "hdl_deregister_ops",
    "buf_register_ops",
    "buf_deregister_ops",
]
_L1_U64_A = [
    "read_bytes",
    "write_bytes",
    "read_bw_bytes_per_sec",
    "write_bw_bytes_per_sec",
    "read_lat_avg_us",
    "write_lat_avg_us",
    "read_ops_per_sec",
    "write_ops_per_sec",
    "read_lat_sum_us",
    "write_lat_sum_us",
]
_L1_COUNTERS_B = [
    "batch_submit_ops",
    "batch_complete_ops",
    "batch_setup_ops",
    "batch_cancel_ops",
    "batch_destroy_ops",
    "batch_enqueued_ops",
    "batch_posix_enqueued_ops",
    "batch_processed_ops",
    "batch_posix_processed_ops",
    "batch_nvfs_submit_ops",
    "batch_p2p_submit_ops",
    "batch_aio_submit_ops",
    "batch_iouring_submit_ops",
    "batch_mixed_io_submit_ops",
    "batch_total_submit_ops",
]
_L1_U64_B = [
    "batch_read_bytes",
    "batch_write_bytes",
    "batch_read_bw_bytes",
    "batch_write_bw_bytes",
    "batch_submit_lat_avg_us",
    "batch_completion_lat_avg_us",
    "batch_submit_ops_per_sec",
    "batch_complete_ops_per_sec",
    "batch_submit_lat_sum_us",
    "batch_completion_lat_sum_us",
    "last_batch_read_bytes",
    "last_batch_write_bytes",
]
L1_OP_COUNTERS = _L1_COUNTERS_A + _L1_COUNTERS_B
L1_U64 = _L1_U64_A + _L1_U64_B


class StatsL1(ctypes.Structure):
    _fields_ = (
        [(n, OpCounter) for n in _L1_COUNTERS_A]
        + [(n, u64) for n in _L1_U64_A]
        + [(n, OpCounter) for n in _L1_COUNTERS_B]
        + [(n, u64) for n in _L1_U64_B]
    )


class StatsL2(ctypes.Structure):
    _fields_ = [
        ("basic", StatsL1),
        ("read_size_kb_hist", u64 * 32),
        ("write_size_kb_hist", u64 * 32),
    ]


_GPU_READ = [
    "read_bytes",
    "read_bw_bytes_per_sec",
    "read_utilization",
    "read_duration_us",
    "n_total_reads",
    "n_p2p_reads",
    "n_nvfs_reads",
    "n_posix_reads",
    "n_unaligned_reads",
    "n_dr_reads",
    "n_sparse_regions",
    "n_inline_regions",
    "n_reads_err",
]
_GPU_WRITE = [
    "write_bytes",
    "write_bw_bytes_per_sec",
    "write_utilization",
    "write_duration_us",
    "n_total_writes",
    "n_p2p_writes",
    "n_nvfs_writes",
    "n_posix_writes",
    "n_unaligned_writes",
    "n_dr_writes",
    "n_writes_err",
]
_GPU_MMAP = ["n_mmap", "n_mmap_ok", "n_mmap_err", "n_mmap_free", "reg_bytes"]
GPU_FIELDS = _GPU_READ + _GPU_WRITE + _GPU_MMAP


class PerGpuStats(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_ubyte * 16)] + [(n, u64) for n in GPU_FIELDS]


class StatsL3(ctypes.Structure):
    _fields_ = [
        ("detailed", StatsL2),
        ("num_gpus", ctypes.c_uint32),
        ("per_gpu_stats", PerGpuStats * MAX_GPUS),
    ]


class HipFileError(RuntimeError):
    def __init__(self, func, err, hip_err=0, errno_=0):
        name = ERR_NAME.get(err, str(err))
        super().__init__(f"{func} failed: hipFile err={err} ({name}) hip_err={hip_err} errno={errno_}")
        self.func = func
        self.err = err
        self.hip_err = hip_err
        self.errno = errno_


def _load():
    lib = ctypes.CDLL(HIPFILE_LIB, use_errno=True)
    vp, sz, E = ctypes.c_void_p, ctypes.c_size_t, HipFileErrorT  # noqa: N806
    hoff = ctypes.c_int64
    sigs = {
        "hipFileDriverOpen": (E, []),
        "hipFileDriverClose": (E, []),
        "hipFileUseCount": (ctypes.c_int64, []),
        "hipFileGetVersion": (E, [ctypes.POINTER(ctypes.c_uint)] * 3),
        "hipFileDriverGetProperties": (E, [ctypes.POINTER(DriverProps)]),
        "hipFileDriverSetPollMode": (E, [ctypes.c_bool, sz]),
        "hipFileDriverSetMaxDirectIOSize": (E, [sz]),
        "hipFileDriverSetMaxCacheSize": (E, [sz]),
        "hipFileDriverSetMaxPinnedMemSize": (E, [sz]),
        "hipFileHandleRegister": (E, [ctypes.POINTER(vp), ctypes.POINTER(Descr)]),
        "hipFileHandleDeregister": (None, [vp]),
        "hipFileBufRegister": (E, [vp, sz, ctypes.c_int]),
        "hipFileBufDeregister": (E, [vp]),
        "hipFileRead": (ctypes.c_ssize_t, [vp, vp, sz, hoff, hoff]),
        "hipFileWrite": (ctypes.c_ssize_t, [vp, vp, sz, hoff, hoff]),
        "hipFileBatchIOSetUp": (E, [ctypes.POINTER(vp), ctypes.c_uint]),
        "hipFileBatchIOSubmit": (
            E,
            [vp, ctypes.c_uint, ctypes.POINTER(IOParams), ctypes.c_uint],
        ),
        "hipFileBatchIOGetStatus": (
            E,
            [
                vp,
                ctypes.c_uint,
                ctypes.POINTER(ctypes.c_uint),
                ctypes.POINTER(IOEvents),
                ctypes.POINTER(Timespec),
            ],
        ),
        "hipFileBatchIOCancel": (E, [vp]),
        "hipFileBatchIODestroy": (None, [vp]),
        "hipFileReadAsync": (
            E,
            [
                vp,
                vp,
                ctypes.POINTER(sz),
                ctypes.POINTER(hoff),
                ctypes.POINTER(hoff),
                ctypes.POINTER(ctypes.c_ssize_t),
                vp,
            ],
        ),
        "hipFileWriteAsync": (
            E,
            [
                vp,
                vp,
                ctypes.POINTER(sz),
                ctypes.POINTER(hoff),
                ctypes.POINTER(hoff),
                ctypes.POINTER(ctypes.c_ssize_t),
                vp,
            ],
        ),
        "hipFileStreamRegister": (E, [vp, ctypes.c_uint]),
        "hipFileStreamDeregister": (E, [vp]),
        "hipFileGetParameterSizeT": (E, [ctypes.c_int, ctypes.POINTER(sz)]),
        "hipFileGetParameterBool": (E, [ctypes.c_int, ctypes.POINTER(ctypes.c_bool)]),
        "hipFileGetParameterString": (E, [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]),
        "hipFileSetParameterSizeT": (E, [ctypes.c_int, sz]),
        "hipFileSetParameterBool": (E, [ctypes.c_int, ctypes.c_bool]),
        "hipFileSetParameterString": (E, [ctypes.c_int, ctypes.c_char_p]),
        "hipFileGetStatsL1": (E, [ctypes.POINTER(StatsL1)]),
        "hipFileGetStatsL2": (E, [ctypes.POINTER(StatsL2)]),
        "hipFileGetStatsL3": (E, [ctypes.POINTER(StatsL3)]),
        "hipFileGetOpErrorString": (ctypes.c_char_p, [ctypes.c_int]),
    }
    for name, (res, args) in sigs.items():
        fn = getattr(lib, name)
        fn.restype = res
        fn.argtypes = args
    return lib


lib = _load()


def err_name(code):
    return ERR_NAME.get(abs(code), str(code))


def _check(func, e):
    if e.err != 0:
        raise HipFileError(func, e.err, e.hip_drv_err)


def error_string(code):
    s = lib.hipFileGetOpErrorString(abs(code))
    return s.decode() if s else ""


def version():
    a, b, c = ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()
    _check(
        "hipFileGetVersion",
        lib.hipFileGetVersion(ctypes.byref(a), ctypes.byref(b), ctypes.byref(c)),
    )
    return a.value, b.value, c.value


def driver_open():
    _check("hipFileDriverOpen", lib.hipFileDriverOpen())


def driver_open_raw():
    e = lib.hipFileDriverOpen()
    return e.err, e.hip_drv_err


def driver_close():
    _check("hipFileDriverClose", lib.hipFileDriverClose())


def driver_close_raw():
    e = lib.hipFileDriverClose()
    return e.err, e.hip_drv_err


def use_count():
    return lib.hipFileUseCount()


def driver_properties_raw():
    p = DriverProps()
    e = lib.hipFileDriverGetProperties(ctypes.byref(p))
    return e.err, p


def raw_call(name, *args):
    """Call a hipFile entry point that returns hipFileError_t; returns (err, hip_drv_err)."""
    e = getattr(lib, name)(*args)
    return e.err, e.hip_drv_err


def get_param_size_t(name):
    v = ctypes.c_size_t()
    e = lib.hipFileGetParameterSizeT(PARAM_SIZE_T.index(name), ctypes.byref(v))
    return e.err, v.value


def get_param_bool(name):
    v = ctypes.c_bool()
    e = lib.hipFileGetParameterBool(PARAM_BOOL.index(name), ctypes.byref(v))
    return e.err, v.value


def get_param_string(name, length=256):
    buf = ctypes.create_string_buffer(length)
    e = lib.hipFileGetParameterString(PARAM_STRING.index(name), buf, length)
    return e.err, buf.value.decode(errors="replace")


def handle_register_raw(fd, handle_type=HandleTypeOpaqueFD):
    fh = ctypes.c_void_p()
    d = Descr()
    d.type = handle_type
    d.handle.fd = fd
    e = lib.hipFileHandleRegister(ctypes.byref(fh), ctypes.byref(d))
    return e, fh.value


def handle_register(fd):
    e, fh = handle_register_raw(fd)
    _check("hipFileHandleRegister", e)
    return fh


def handle_deregister(fh):
    lib.hipFileHandleDeregister(fh)


def buf_register_raw(ptr, length, flags=0):
    return lib.hipFileBufRegister(ptr, length, flags)


def buf_register(ptr, length, flags=0):
    _check("hipFileBufRegister", buf_register_raw(ptr, length, flags))


def buf_deregister_raw(ptr):
    return lib.hipFileBufDeregister(ptr)


def buf_deregister(ptr):
    _check("hipFileBufDeregister", buf_deregister_raw(ptr))


def read_raw(fh, ptr, size, file_offset, buf_offset=0):
    """Returns (ret, errno). ret < 0 is -1 (errno set) or a negative hipFile code."""
    ctypes.set_errno(0)
    ret = lib.hipFileRead(fh, ptr, size, file_offset, buf_offset)
    return ret, ctypes.get_errno()


def write_raw(fh, ptr, size, file_offset, buf_offset=0):
    ctypes.set_errno(0)
    ret = lib.hipFileWrite(fh, ptr, size, file_offset, buf_offset)
    return ret, ctypes.get_errno()


def _io_checked(func, raw, fh, ptr, size, file_offset, buf_offset):
    done = 0
    while done < size:
        ret, err = raw(fh, ptr, size - done, file_offset + done, buf_offset + done)
        if ret < 0:
            raise HipFileError(func, -ret if ret != -1 else -1, errno_=err)
        if ret == 0:
            break
        done += ret
    return done


def read(fh, ptr, size, file_offset, buf_offset=0):
    """Read exactly `size` bytes (looping over short reads); returns bytes read."""
    return _io_checked("hipFileRead", read_raw, fh, ptr, size, file_offset, buf_offset)


def write(fh, ptr, size, file_offset, buf_offset=0):
    return _io_checked("hipFileWrite", write_raw, fh, ptr, size, file_offset, buf_offset)


class Batch:
    def __init__(self, capacity=MAX_BATCH):
        h = ctypes.c_void_p()
        _check("hipFileBatchIOSetUp", lib.hipFileBatchIOSetUp(ctypes.byref(h), capacity))
        self.handle = h.value
        self.capacity = capacity

    @staticmethod
    def params(ops):
        """ops: list of (opcode, fh, dev_ptr, dev_offset, file_offset, size)."""
        arr = (IOParams * len(ops))()
        for i, (opcode, fh, ptr, doff, foff, size) in enumerate(ops):
            p = arr[i]
            p.mode = 1
            p.u.batch.devPtr_base = ptr
            p.u.batch.devPtr_offset = doff
            p.u.batch.file_offset = foff
            p.u.batch.size = size
            p.fh = fh
            p.opcode = opcode
            p.cookie = i + 1
        return arr

    def submit_raw(self, ops, flags=0):
        arr = self.params(ops)
        e = lib.hipFileBatchIOSubmit(self.handle, len(ops), arr, flags)
        return e.err, arr

    def submit(self, ops):
        """Submit ops; returns the params array (keep it alive until completion)."""
        err, arr = self.submit_raw(ops)
        if err:
            raise HipFileError("hipFileBatchIOSubmit", err)
        return arr

    def status_raw(self, min_nr, max_nr, timeout_s=None):
        events = (IOEvents * max(max_nr, 1))()
        nr = ctypes.c_uint(max_nr)
        ts = None
        if timeout_s is not None:
            ts = Timespec(int(timeout_s), int((timeout_s % 1) * 1e9))
        e = lib.hipFileBatchIOGetStatus(self.handle, min_nr, ctypes.byref(nr), events, ctypes.byref(ts) if ts else None)
        evs = [(events[i].cookie, events[i].status, ctypes.c_ssize_t(events[i].ret).value) for i in range(nr.value)]
        return e.err, evs

    def status(self, min_nr, max_nr, timeout_s=None):
        err, evs = self.status_raw(min_nr, max_nr, timeout_s)
        if err:
            raise HipFileError("hipFileBatchIOGetStatus", err)
        return evs

    def wait_all(self, n, timeout_s=60.0):
        out, deadline = [], time.monotonic() + timeout_s
        while len(out) < n:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"batch: {len(out)}/{n} completed before timeout")
            out += self.status(1, n - len(out), timeout_s=min(left, 5.0))
        return out

    def cancel_raw(self):
        return lib.hipFileBatchIOCancel(self.handle).err

    def cancel(self):
        _check("hipFileBatchIOCancel", lib.hipFileBatchIOCancel(self.handle))

    def destroy(self):
        if self.handle:
            lib.hipFileBatchIODestroy(self.handle)
            self.handle = None


class AsyncOp:
    """Holds the argument cells for one async op; they must stay alive until the stream syncs."""

    def __init__(self, size, file_offset, buf_offset):
        self.size = ctypes.c_size_t(size)
        self.file_offset = ctypes.c_int64(file_offset)
        self.buf_offset = ctypes.c_int64(buf_offset)
        self.result = ctypes.c_ssize_t(0)


def async_raw(fn_name, fh, ptr, op, stream):
    fn = getattr(lib, fn_name)
    e = fn(
        fh,
        ptr,
        ctypes.byref(op.size),
        ctypes.byref(op.file_offset),
        ctypes.byref(op.buf_offset),
        ctypes.byref(op.result),
        stream,
    )
    return e.err


def _async(func, fh, ptr, size, file_offset, buf_offset, stream):
    op = AsyncOp(size, file_offset, buf_offset)
    err = async_raw(func, fh, ptr, op, stream)
    if err:
        raise HipFileError(func, err)
    return op


def read_async(fh, ptr, size, file_offset, buf_offset, stream):
    return _async("hipFileReadAsync", fh, ptr, size, file_offset, buf_offset, stream)


def write_async(fh, ptr, size, file_offset, buf_offset, stream):
    return _async("hipFileWriteAsync", fh, ptr, size, file_offset, buf_offset, stream)


def stream_register(stream, flags=0):
    _check("hipFileStreamRegister", lib.hipFileStreamRegister(stream, flags))


def stream_deregister(stream):
    _check("hipFileStreamDeregister", lib.hipFileStreamDeregister(stream))


def stats_l1():
    s = StatsL1()
    _check("hipFileGetStatsL1", lib.hipFileGetStatsL1(ctypes.byref(s)))
    return s


def stats_l2():
    s = StatsL2()
    _check("hipFileGetStatsL2", lib.hipFileGetStatsL2(ctypes.byref(s)))
    return s


def stats_l3():
    s = StatsL3()
    _check("hipFileGetStatsL3", lib.hipFileGetStatsL3(ctypes.byref(s)))
    return s


def l1_dict(s=None):
    s = s or stats_l1()
    out = {}
    for n in L1_OP_COUNTERS:
        c = getattr(s, n)
        out[n + "_ok"], out[n + "_err"] = c.ok, c.err
    for n in L1_U64:
        out[n] = getattr(s, n)
    return out


def gpu_stats():
    """Per-GPU L3 counters as {ordinal: {field: value, 'uuid': hex}} for active slots."""
    s = stats_l3()
    out = {}
    for i in range(MAX_GPUS):
        g = s.per_gpu_stats[i]
        d = {f: getattr(g, f) for f in GPU_FIELDS}
        d["uuid"] = bytes(g.uuid).hex()
        if d["n_total_reads"] or d["n_total_writes"] or any(g.uuid):
            out[i] = d
    return {"num_gpus": s.num_gpus, "gpus": out}


PATH_KEYS = [
    "n_nvfs_reads",
    "n_posix_reads",
    "n_nvfs_writes",
    "n_posix_writes",
    "n_reads_err",
    "n_writes_err",
    "n_unaligned_reads",
    "n_unaligned_writes",
    "read_bytes",
    "write_bytes",
]


def path_summary():
    """Fastpath vs fallback operation counts summed over all GPUs."""
    st = gpu_stats()["gpus"]
    return {k: sum(g[k] for g in st.values()) for k in PATH_KEYS}


class Registered:
    """Context manager: open a file and register it with hipFile."""

    def __init__(self, path, flags=os.O_RDONLY | os.O_DIRECT, mode=0o600):
        self.path, self.flags, self.mode = path, flags, mode

    def __enter__(self):
        self.fd = os.open(self.path, self.flags, self.mode)
        try:
            self.fh = handle_register(self.fd)
        except Exception:
            os.close(self.fd)
            raise
        return self

    def __exit__(self, *exc):
        try:
            handle_deregister(self.fh)
        finally:
            os.close(self.fd)


class DeviceBuffer:
    """hipMalloc'd (or managed / pinned-host) buffer, optionally registered with hipFile."""

    def __init__(self, size, register=False, kind="device"):
        self.size = size
        self.kind = kind
        if kind == "device":
            self.ptr = hip.malloc(size)
        elif kind == "managed":
            self.ptr = hip.malloc_managed(size)
        elif kind == "host":
            self.ptr = hip.host_malloc(size)
        else:
            raise ValueError(kind)
        self.registered = False
        if register:
            try:
                buf_register(self.ptr, size)
            except HipFileError:
                self.close()
                raise
            self.registered = True

    def close(self):
        if self.ptr:
            ptr, self.ptr = self.ptr, None
            try:
                if self.registered:
                    self.registered = False
                    buf_deregister(ptr)
            finally:
                # free the memory even if the deregister failed, or it stays allocated
                if self.kind == "host":
                    hip.host_free(ptr)
                else:
                    hip.free(ptr)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
