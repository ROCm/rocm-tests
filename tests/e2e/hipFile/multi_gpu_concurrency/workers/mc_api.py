# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""hipFile API behaviour across GPUs, file descriptors and threads (HF-MC-02, 06, 07, 08).

params = {"op": <name>, ...}; ops:
  topology     the PCI address and UUID of every HIP device this process sees
  attribution  HF-MC-02: write and read a buffer on one GPU while another GPU is the active
               device, through sync, batch and async I/O: per-GPU L3 deltas and UUIDs, data
               checked on the GPU and in the file
  fd_limit     HF-MC-06: under a low RLIMIT_NOFILE, register files until hipFile fails, then
               I/O and recovery, then every API call with no file descriptor left
  fd_init      HF-MC-06: the first hipFileDriverOpen of a process with no file descriptor left
  shared_file  HF-MC-07: threads reading, writing, or reading with every other thread unaligned
               (mixed), disjoint ranges of one registered file
  driver       HF-MC-08: reference count, implicit initialisation and teardown, step by step
"""

import ctypes
import glob
import os
import resource
import threading

from hftest import hip, hipfile as hf, kernels, pattern, workerlib

KiB = 1 << 10
APIS = ("sync", "batch", "async")
COUNTERS = (
    "n_total_reads",
    "n_total_writes",
    "n_nvfs_reads",
    "n_nvfs_writes",
    "n_posix_reads",
    "n_posix_writes",
    "read_bytes",
    "write_bytes",
)


def _name(code):
    return hf.err_name(code) if code else "Success"


def _ret(ret, err=0):
    """A hipFileRead/Write return value for the report."""
    if ret >= 0:
        return {"ret": ret}
    out = {"ret": ret}
    if ret == -1:
        out["errno"] = err
    else:
        out["name"] = hf.err_name(-ret)
    return out


def topology(_p):
    hip.init()
    return {
        "gpus": [
            {"ordinal": i, "bdf": hip.pci_bus_id(i), "uuid": hip.device_uuid(i).hex()}
            for i in range(hip.device_count())
        ]
    }


# --------------------------------------------------------------------------- HF-MC-02


def _io(api, kind, fh, ptr, size, off, stream):
    """One request through `api`; returns the byte count or a negative error."""
    if api == "sync":
        raw = hf.write_raw if kind == "write" else hf.read_raw
        return raw(fh, ptr, size, off, 0)[0]
    if api == "batch":
        try:
            b = hf.Batch(1)
        except hf.HipFileError as e:
            return -e.err
        try:
            opcode = hf.BatchWrite if kind == "write" else hf.BatchRead
            err, _params = b.submit_raw([(opcode, fh, ptr, 0, off, size)])
            if err:
                return -err
            try:
                (_cookie, status, ret), *_ = b.wait_all(1)
            except TimeoutError:
                b.cancel_raw()  # the request must not outlive the buffer and the batch
                raise
            except hf.HipFileError as e:
                return -e.err
            return ret if status == hf.StatusComplete else -abs(ret or 1)
        finally:
            b.destroy()
    fn = "hipFileWriteAsync" if kind == "write" else "hipFileReadAsync"
    op = hf.AsyncOp(size, off, 0)
    err = hf.async_raw(fn, fh, ptr, op, stream)
    # A failed submission can leave host functions on the stream that still read op's cells.
    hip.stream_synchronize(stream)
    return -err if err else op.result.value


def read_syscalls():
    """read(2)-family system calls made so far by every thread of this process."""
    with open("/proc/self/io") as f:
        for line in f:
            if line.startswith("syscr:"):
                return int(line.split()[1])
    return 0


def attribution(p):
    hip.init()
    count = hip.device_count()
    bg, active, size, seed = int(p["buffer_gpu"]), int(p["active"]), int(p["size"]), p["seed"]
    path = p["path"]
    uuids = {i: hip.device_uuid(i).hex() for i in range(count)}
    hip.set_device(bg)
    hf.driver_open()
    buf = hf.DeviceBuffer(size, register=True)
    stream = hip.stream_create()
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_DIRECT, 0o600)
    os.ftruncate(fd, size * len(APIS))
    fh = hf.handle_register(fd)
    out = {"devices": count, "uuids": uuids, "buffer_gpu": bg, "active": active, "apis": []}
    probe = read_syscalls()
    own = read_syscalls() - probe
    try:
        for k, api in enumerate(APIS):
            off = k * size
            hip.set_device(bg)
            kernels.fill(buf.ptr, size, off, seed)
            hip.synchronize()
            hip.set_device(active)
            s0 = hf.gpu_stats()["gpus"]
            wrote = _io(api, "write", fh, buf.ptr, size, off, stream)
            after_write = hip.get_device()
            hip.set_device(bg)
            hip.memset(buf.ptr, 0, size)
            hip.synchronize()
            hip.set_device(active)
            syscr = read_syscalls()
            read = _io(api, "read", fh, buf.ptr, size, off, stream)
            syscr = read_syscalls() - syscr - own
            after_read = hip.get_device()
            s1 = hf.gpu_stats()["gpus"]
            hip.set_device(bg)
            bad, first = kernels.verify(buf.ptr, size, off, seed)
            hip.set_device(active)
            file_bad, file_first = pattern.verify_file(path, size, seed, off)
            delta = {}
            for i in sorted(set(s0) | set(s1)):
                a, b = s0.get(i, {}), s1.get(i, {})
                d = {c: b.get(c, 0) - a.get(c, 0) for c in COUNTERS}
                if any(d.values()):
                    delta[i] = dict(d, uuid=b.get("uuid"))
            out["apis"].append(
                {
                    "api": api,
                    "wrote": wrote,
                    "read": read,
                    "read_syscalls": syscr,
                    "active_after_write": after_write,
                    "active_after_read": after_read,
                    "gpu_mismatches": bad,
                    "gpu_first_bad": first,
                    "file_mismatches": file_bad,
                    "file_first_bad": file_first,
                    "delta": delta,
                }
            )
    finally:
        hf.handle_deregister(fh)
        os.close(fd)
        hip.set_device(bg)
        buf.close()
        hip.stream_destroy(stream)
    return out


# --------------------------------------------------------------------------- HF-MC-06


def _limit(n):
    _soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (n, hard))


def _in_use():
    """Open descriptors, not counting the one that lists /proc/self/fd."""
    return workerlib.open_fds() - 1


def _hog():
    """Open /dev/null until no descriptor is left; returns the descriptors."""
    fds = []
    while True:
        try:
            fds.append(os.open("/dev/null", os.O_RDONLY))
        except OSError:
            return fds


def _check_read(fh, buf, seed):
    """Read and verify the file's first 4 KiB. Every call reads the same bytes, so the buffer is
    cleared first: data left by an earlier read must not pass for this one."""
    hip.memset(buf.ptr, 0, 4 * KiB)
    hip.synchronize()
    ret, err = hf.read_raw(fh, buf.ptr, 4 * KiB, 0)
    out = _ret(ret, err)
    if ret == 4 * KiB:
        out["mismatches"] = kernels.verify(buf.ptr, ret, 0, seed)[0]
    return out


def fd_limit(p):  # noqa: C901
    limit, seed = int(p["limit"]), p["seed"]
    files = sorted(glob.glob(os.path.join(p["dir"], "*.bin")))
    _limit(limit)
    hip.init()
    hip.set_device(0)
    hf.driver_open()
    buf = hf.DeviceBuffer(4 * KiB, register=True)
    spare = hip.malloc(4 * KiB)
    stream = hip.stream_create()
    # Each file costs the caller one descriptor and hipFile one more, so with an even number
    # left the caller's own open() would hit the limit first; a spacer makes hipFile's open()
    # the one that fails.
    spacer = []
    if (limit - _in_use()) % 2 == 0:
        spacer.append(os.open("/dev/null", os.O_RDONLY))
    base = _in_use()
    res = {"limit": limit, "files": len(files), "fds_before": base, "spacer": len(spacer)}
    fds, fhs, pending, failure = [], [], None, None
    for i, path in enumerate(files):
        try:
            fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        except OSError as e:
            failure = {"at": i, "call": "open", "errno": e.errno}
            break
        e, fh = hf.handle_register_raw(fd)
        if e.err:
            failure = {"at": i, "call": "hipFileHandleRegister", "err": e.err}
            failure.update(name=_name(e.err), hip_err=e.hip_drv_err)
            pending = fd
            break
        fds.append(fd)
        fhs.append(fh)
    res["registered"], res["failure"] = len(fhs), failure
    if fhs:
        res["read_after_failure"] = _check_read(fhs[0], buf, seed)
    if pending is not None and len(fhs) >= 2:
        for _ in range(2):
            hf.handle_deregister(fhs.pop())
            os.close(fds.pop())
        # Counting descriptors needs one, so count only now that some are free.
        extra = _in_use() - base - len(fhs) - 1
        res["hipfile_fds_per_file"] = extra / len(fhs) if fhs else None
        e, fh = hf.handle_register_raw(pending)
        res["retry_after_freeing"] = _name(e.err)
        if e.err:
            os.close(pending)
        else:
            fds.append(pending)
            fhs.append(fh)
    elif pending is not None:
        os.close(pending)
    while len(fhs) > 4:
        hf.handle_deregister(fhs.pop())
        os.close(fds.pop())
    for fd in spacer:
        os.close(fd)
    res["fds_with_4_files"] = _in_use()
    unregistered = os.open(files[-1], os.O_RDONLY | os.O_DIRECT)
    hog = _hog()
    calls = {}
    e, fh = hf.handle_register_raw(unregistered)
    calls["hipFileHandleRegister"] = _name(e.err)
    if not e.err:
        hf.handle_deregister(fh)
    e = hf.buf_register_raw(spare, 4 * KiB, 0)
    calls["hipFileBufRegister"] = _name(e.err)
    if not e.err:
        hf.buf_deregister_raw(spare)
    if fhs:
        calls["hipFileRead"] = _check_read(fhs[0], buf, seed)
    err, _ = hf.driver_open_raw()
    calls["hipFileDriverOpen"] = _name(err)
    if not err:
        hf.driver_close_raw()
    h = ctypes.c_void_p()
    e = hf.lib.hipFileBatchIOSetUp(ctypes.byref(h), 4)
    calls["hipFileBatchIOSetUp"] = _name(e.err)
    if not e.err:
        hf.lib.hipFileBatchIODestroy(h.value)
    e = hf.lib.hipFileStreamRegister(stream, 0)
    calls["hipFileStreamRegister"] = _name(e.err)
    if not e.err:
        hf.lib.hipFileStreamDeregister(stream)
    for fd in hog:
        os.close(fd)
    res["exhausted"], res["hog"] = calls, len(hog)
    e, fh = hf.handle_register_raw(unregistered)
    res["register_after_hog"] = _name(e.err)
    if not e.err:
        hf.handle_deregister(fh)
    os.close(unregistered)
    for fh, fd in zip(fhs, fds, strict=True):
        hf.handle_deregister(fh)
        os.close(fd)
    buf.close()
    hip.free(spare)
    hip.stream_destroy(stream)
    res["fds_after"] = _in_use()
    return res


def fd_init(p):
    """hipFile is initialised for the first time while the process has no descriptor left."""
    _limit(int(p["limit"]))
    hip.init()
    hip.set_device(0)
    hog = _hog()
    err, hip_err = hf.driver_open_raw()
    first = {"err": _name(err), "hip_err": hip_err, "count": hf.use_count()}
    for fd in hog:
        os.close(fd)
    err2, _ = hf.driver_open_raw()
    res = {"hog": len(hog), "first_open": first, "second_open": _name(err2)}
    res["count"] = hf.use_count()
    buf = hf.DeviceBuffer(4 * KiB)
    e = hf.buf_register_raw(buf.ptr, 4 * KiB, 0)
    res["buf_register"] = _name(e.err)
    buf.registered = not e.err
    fd = os.open(p["path"], os.O_RDONLY | os.O_DIRECT)
    e, fh = hf.handle_register_raw(fd)
    res["register"] = _name(e.err)
    if not e.err:
        res["read"] = _check_read(fh, buf, p["seed"])
        hf.handle_deregister(fh)
    os.close(fd)
    buf.close()
    return res


# --------------------------------------------------------------------------- HF-MC-07


def shared_file(p):  # noqa: C901
    path, size, chunk, threads = p["path"], int(p["size"]), int(p["chunk"]), int(p["threads"])
    seed, io, layout = p["seed"], p.get("io", "read"), p.get("layout", "interleaved")
    hip.init()
    hip.set_device(0)
    hf.driver_open()
    requests = size // chunk
    if layout == "interleaved":
        plan = [list(range(t, requests, threads)) for t in range(threads)]
    else:
        per = requests // threads
        plan = [list(range(t * per, (t + 1) * per)) for t in range(threads)]
    flags = os.O_RDWR | os.O_CREAT if io == "write" else os.O_RDONLY
    fd = os.open(path, flags | os.O_DIRECT, 0o600)
    if io == "write":
        os.ftruncate(fd, size)
    fh = hf.handle_register(fd)
    bufs = [hf.DeviceBuffer(chunk, register=True) for _ in range(threads)]
    outs = [{"requests": 0, "bytes": 0, "failed": [], "mismatches": 0} for _ in range(threads)]
    start = threading.Barrier(threads)
    errors = []

    def worker(t):
        try:
            hip.set_device(0)
            b, o = bufs[t], outs[t]
            # Odd threads of a mixed run trim one byte off each end of their ranges, which makes
            # every one of their requests unaligned (fallback) while the even threads stay aligned.
            trim = 1 if io == "mixed" and t % 2 else 0
            start.wait(timeout=120)
            for i in plan[t]:
                off, n = i * chunk + trim, chunk - 2 * trim
                if io == "write":
                    kernels.fill(b.ptr, n, off, seed)
                    hip.synchronize()
                    ret, err = hf.write_raw(fh, b.ptr, n, off, 0)
                else:
                    ret, err = hf.read_raw(fh, b.ptr, n, off, 0)
                o["requests"] += 1
                if ret != n:
                    o["failed"].append(dict(_ret(ret, err), offset=off))
                    continue
                o["bytes"] += ret
                if io != "write":
                    o["mismatches"] += kernels.verify(b.ptr, n, off, seed)[0]
        except Exception as e:  # re-raised by the main thread
            errors.append(f"thread {t}: {type(e).__name__}: {e}")
            start.abort()

    before = hf.path_summary()
    with workerlib.Measure() as m:
        ts = [threading.Thread(target=worker, args=(t,)) for t in range(threads)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    delta = workerlib.stats_delta(before, hf.path_summary())
    hf.handle_deregister(fh)
    if io == "write":
        os.fsync(fd)
    os.close(fd)
    for b in bufs:
        b.close()
    if errors:
        raise RuntimeError(f"a {io} thread stopped: {errors[0]}")
    res = {
        "threads": threads,
        "layout": layout,
        "io": io,
        "requests": sum(o["requests"] for o in outs),
        "bytes": sum(o["bytes"] for o in outs),
        "failed": [f for o in outs for f in o["failed"]][:10],
        "failed_count": sum(len(o["failed"]) for o in outs),
        "gpu_mismatches": sum(o["mismatches"] for o in outs),
        "per_thread_requests": [o["requests"] for o in outs],
        "wall_s": m.wall,
        "gbps": sum(o["bytes"] for o in outs) / m.wall / 1e9,
        "path_delta": delta,
    }
    if io == "write":
        res["file_mismatches"], res["file_first_bad"] = pattern.verify_file(path, size, seed)
    return res


# --------------------------------------------------------------------------- HF-MC-08


def driver(p):
    hip.init()
    hip.set_device(0)
    steps = []

    def note(what, **kw):
        steps.append(dict(step=what, count=hf.use_count(), **kw))

    note("start")
    b = hip.malloc(4 * KiB)
    note(
        "hipFileBufRegister without hipFileDriverOpen",
        err=_name(hf.buf_register_raw(b, 4 * KiB).err),
    )
    fd = os.open(p["path"], os.O_RDONLY | os.O_DIRECT)
    e, fh = hf.handle_register_raw(fd)
    note("hipFileHandleRegister", err=_name(e.err))
    note("hipFileDriverOpen", err=_name(hf.driver_open_raw()[0]))
    note("hipFileDriverClose", err=_name(hf.driver_close_raw()[0]))
    note("hipFileRead", **_ret(*hf.read_raw(fh, b, 4 * KiB, 0)))
    note("hipFileDriverClose (last reference)", err=_name(hf.driver_close_raw()[0]))
    note("hipFileRead after the last close", **_ret(*hf.read_raw(fh, b, 4 * KiB, 0)))
    note("hipFileBufDeregister after the last close", err=_name(hf.buf_deregister_raw(b).err))
    note("hipFileDriverClose with no reference", err=_name(hf.driver_close_raw()[0]))
    note("hipFileDriverOpen again", err=_name(hf.driver_open_raw()[0]))
    note("hipFileRead with the old handle", **_ret(*hf.read_raw(fh, b, 4 * KiB, 0)))
    note("hipFileBufDeregister of the old buffer", err=_name(hf.buf_deregister_raw(b).err))
    hf.handle_deregister(fh)
    note("hipFileHandleDeregister of the old handle")
    h = ctypes.c_void_p()
    note("hipFileBatchIOSetUp", err=_name(hf.lib.hipFileBatchIOSetUp(ctypes.byref(h), 4).err))
    note("hipFileDriverClose (last reference)", err=_name(hf.driver_close_raw()[0]))
    hf.lib.hipFileBatchIODestroy(h.value)
    note("hipFileBatchIODestroy after the last close")
    os.close(fd)
    hip.free(b)
    return {"steps": steps}


OPS = {
    "topology": topology,
    "attribution": attribution,
    "fd_limit": fd_limit,
    "fd_init": fd_init,
    "shared_file": shared_file,
    "driver": driver,
}


def main(p):
    return OPS[p["op"]](p)


if __name__ == "__main__":
    workerlib.run(main)
