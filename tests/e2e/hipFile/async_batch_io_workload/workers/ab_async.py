# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""hipFile async I/O on HIP streams (HF-AB-01 .. HF-AB-05).

params = {"device": 0, "op": <name>, ...}; ops:
  stream_probe    one HIP or hipFile call on a special stream handle (NULL, hipStreamLegacy,
                  hipStreamPerThread); the test runs each call in its own process
  default_stream  writes and reads queued on the NULL or per-thread stream behind a busy
                  kernel, ordered after fill kernels and before device copies, then completed
                  by a single hipStreamSynchronize
  multistream     S streams (some blocking, optionally registered) reading and writing
                  disjoint slices, submitted from T threads; guard bytes around every buffer
  binding         which size / file offset / buffer offset an operation uses when the caller
                  changes them after submission, per hipFileStreamRegister flag set
  pipeline        iterations of (async read, 100 ms kernel): host time spent enqueueing
  stream_perf     submission cost and throughput of registered vs unregistered streams
  regapi          hipFileStreamRegister / Deregister errors, driver close and device mismatch
  bufsize         HIPFILE_ASYNC_BUFFER_SIZE: pinned memory per stream, fallback chunk count
                  and throughput of unaligned async I/O, memory held by queued operations
  durability      dirty page-cache pages left by a completed async vs sync fallback write
  concurrency     wall time of K delayed fastpath calls issued from threads, streams, one
                  stream, streams on several GPUs and a batch (run under the fault shim)
  hostfn_control  the same measurement for plain HIP host functions, without hipFile
  throughput      large aligned reads from K files: sync, async and batch at 1 and K
  request         one read and one write through hipFileRead/Write or hipFileReadAsync/
                  WriteAsync, judged on the result and the data (HF-AB-10, HF-AB-11)
"""

import ctypes
import os
import threading
import time

from hftest import hip, hipfile as hf, kernels, workerlib

KiB, MiB = 1 << 10, 1 << 20
CANARY = 0xA5
NOT_READY = 600  # hipErrorNotReady
STREAMS = {"null": None, "per_thread": 2}  # hipStreamPerThread
D2D = hip.hipMemcpyDeviceToDevice

_cycles_per_ms = {}


def busy_ms(ms, stream):
    """Queue a kernel on `stream` (current device) that spins for about `ms` milliseconds."""
    dev = hip.get_device()
    if dev not in _cycles_per_ms:
        s = hip.stream_create()
        e0, e1 = hip.event_create(), hip.event_create()
        for _ in range(2):
            hip.event_record(e0, s)
            kernels.busy(20_000_000, 1, s)
            hip.event_record(e1, s)
            hip.stream_synchronize(s)
            _cycles_per_ms[dev] = 20_000_000 / max(hip.event_elapsed_ms(e0, e1), 1e-3)
        hip.event_destroy(e0)
        hip.event_destroy(e1)
        hip.stream_destroy(s)
    kernels.busy(int(_cycles_per_ms[dev] * ms), 1, stream)


def shmem_mib():
    """Resident shared memory of this process; hipHostMalloc's pinned pages are counted here."""
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("RssShmem:"):
                return int(line.split()[1]) / 1024
    return 0.0


def io_calls():
    """Read and write system calls made so far by every thread of this process."""
    with open("/proc/self/io") as f:
        d = dict(line.split(": ") for line in f.read().splitlines())
    return int(d["syscr"]), int(d["syscw"])


def settle(seconds=0.5):
    """Let hipFile's AsyncMonitor thread free completed operations before the next step."""
    time.sleep(seconds)


def ms_since(t0):
    return round((time.perf_counter() - t0) * 1e3, 3)


class File:
    def __init__(self, path, write=False, create=False, odirect=True):
        flags = os.O_RDWR if write else os.O_RDONLY
        flags |= os.O_DIRECT if odirect else 0
        flags |= os.O_CREAT if create else 0
        self.fd = os.open(path, flags, 0o600)
        try:
            self.fh = hf.handle_register(self.fd)
        except Exception:
            os.close(self.fd)
            raise

    def close(self):
        if self.fh:
            hf.handle_deregister(self.fh)
            self.fh = None
        os.close(self.fd)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _submit(fn, fh, ptr, size, foff, boff, stream):
    """(AsyncOp, None) or (None, error dict) for one async submission."""
    try:
        return fn(fh, ptr, size, foff, boff, stream), None
    except hf.HipFileError as e:
        return None, {"err": e.err, "name": hf.err_name(e.err), "at": foff}


def _verify(ptr, n, foff, seed):
    bad, first = kernels.verify(ptr, n, foff, seed)
    return {"mismatches": bad, "first_bad": foff + first} if bad else None


# --------------------------------------------------------------------------- HF-AB-01


def op_default_stream(p):
    stream = STREAMS[p["stream"]]
    n, c = p.get("n", 8), p.get("chunk", MiB)
    rs, ws = p["read_seed"], p["write_seed"]
    out = {"stream": p["stream"], "n": n, "chunk": c}
    with File(p["read_path"]) as r, File(p["write_path"], write=True, create=True) as w:
        a = hf.DeviceBuffer(2 * n * c, register=True)
        b = hf.DeviceBuffer(n * c)
        try:
            kernels.fill_const(a.ptr, a.size, 0)
            kernels.fill_const(b.ptr, b.size, 0)
            hip.synchronize()
            busy_ms(p.get("busy_ms", 300), stream)
            t0 = time.perf_counter()
            writes, reads, errors = [], [], []
            for i in range(n):
                kernels.fill(a.ptr + (n + i) * c, c, i * c, ws, stream)
                t = time.perf_counter()
                op, err = _submit(hf.write_async, w.fh, a.ptr, c, i * c, (n + i) * c, stream)
                if i == 0:
                    out["first_call"] = {
                        "call_ms": ms_since(t),
                        "result_at_return": op.result.value if op else None,
                        "stream_busy_at_return": hip.stream_query(stream) == NOT_READY,
                    }
                if op:
                    writes.append(op)
                else:
                    errors.append(err)
            for i in range(n):
                op, err = _submit(hf.read_async, r.fh, a.ptr, c, i * c, i * c, stream)
                if op:
                    reads.append(op)
                else:
                    errors.append(err)
                hip.memcpy_async(b.ptr + i * c, a.ptr + i * c, c, D2D, stream)
            out["enqueue_ms"] = ms_since(t0)
            out["final_before_sync"] = sum(o.result.value == c for o in reads + writes)
            t = time.perf_counter()
            hip.stream_synchronize(stream)
            out["sync_ms"] = ms_since(t)
            out["submit_errors"] = errors
            out["write_results"] = [o.result.value for o in writes]
            out["read_results"] = [o.result.value for o in reads]
            out["copy_mismatches"] = [
                dict(region=i, **v) for i in range(n) if (v := _verify(b.ptr + i * c, c, i * c, rs))
            ]
            out["read_mismatches"] = [
                dict(region=i, **v) for i in range(n) if (v := _verify(a.ptr + i * c, c, i * c, rs))
            ]
        finally:
            a.close()
            b.close()
        os.fsync(w.fd)
    return out


# --------------------------------------------------------------------------- HF-AB-02


def op_multistream(p):  # noqa: C901
    S, k, c, T = p["streams"], p["per_stream"], p["chunk"], p.get("threads", 1)  # noqa: N806
    rs, ws = p["read_seed"], p.get("write_seed")
    blocking_every = p.get("blocking_every", 0)
    guard = 64 * KiB
    r = File(p["read_path"])
    w = File(p["write_path"], write=True, create=True) if p.get("write_path") else None
    streams, errors = [], []
    try:
        for i in range(S):
            blocking = bool(blocking_every) and i % blocking_every == 0
            st = hip.stream_create(flags=hip.hipStreamDefault if blocking else hip.hipStreamNonBlocking)
            if p.get("register_streams"):
                hf.stream_register(st, 0)
            buf = hf.DeviceBuffer(guard + k * c + guard, register=True)
            kernels.fill_const(buf.ptr, buf.size, CANARY)
            writer = w is not None and i % 2 == 1
            if writer:
                for j in range(k):
                    kernels.fill(buf.ptr + guard + j * c, c, (i * k + j) * c, ws)
            streams.append({"i": i, "st": st, "buf": buf, "writer": writer, "blocking": blocking, "ops": []})
        hip.synchronize()
        barrier = threading.Barrier(T)

        def submit(t):
            mine = streams[t::T]
            barrier.wait()
            for j in range(k):
                for s in mine:
                    foff = (s["i"] * k + j) * c
                    fn, fh = (hf.write_async, w.fh) if s["writer"] else (hf.read_async, r.fh)
                    op, err = _submit(fn, fh, s["buf"].ptr, c, foff, guard + j * c, s["st"])
                    if op:
                        s["ops"].append(op)
                    else:
                        errors.append(dict(stream=s["i"], **err))
            for s in mine:
                hip.stream_synchronize(s["st"])

        threads = [threading.Thread(target=submit, args=(t,)) for t in range(T)]
        t0 = time.perf_counter()
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        wall = time.perf_counter() - t0
        bad = []
        for s in streams:
            res = [o.result.value for o in s["ops"]]
            entry = {"stream": s["i"], "writer": s["writer"], "blocking": s["blocking"]}
            if len(res) != k or any(v != c for v in res):
                entry["results"] = res
            seed = ws if s["writer"] else rs
            wrong = []
            for j in range(k):
                v = _verify(s["buf"].ptr + guard + j * c, c, (s["i"] * k + j) * c, seed)
                if v:
                    wrong.append(dict(slice=j, **v))
            if wrong:
                entry["mismatches"] = wrong
            g = kernels.count_not_const(s["buf"].ptr, guard, CANARY) + kernels.count_not_const(
                s["buf"].ptr + guard + k * c, guard, CANARY
            )
            if g:
                entry["guard_bytes_changed"] = g
            if len(entry) > 3:
                bad.append(entry)
        if w:
            os.fsync(w.fd)
        return {
            "streams": S,
            "threads": T,
            "bytes": S * k * c,
            "wall_s": wall,
            "gbps": S * k * c / wall / 1e9,
            "submit_errors": errors,
            "bad_streams": bad,
            "writers": [s["i"] for s in streams if s["writer"]],
        }
    finally:
        for s in streams:
            if p.get("register_streams"):
                hf.stream_deregister(s["st"])
            hip.stream_destroy(s["st"])
            s["buf"].close()
        r.close()
        if w:
            w.close()


# --------------------------------------------------------------------------- HF-AB-03

SUBMITTED = {"size": MiB, "file_offset": 0, "buf_offset": 0}
CHANGED = {"size": 512 * KiB, "file_offset": 8 * MiB, "buf_offset": 2 * MiB}


def op_binding(p):
    seed, out = p["seed"], []
    with File(p["path"]) as f:
        buf = hf.DeviceBuffer(4 * MiB, register=True)
        try:
            for flags in p["cases"]:
                st = hip.stream_create()
                if flags is not None:
                    hf.stream_register(st, flags)
                kernels.fill_const(buf.ptr, buf.size, 0)
                hip.synchronize()
                settle()
                busy_ms(p.get("busy_ms", 500), st)
                t = time.perf_counter()
                op = hf.read_async(f.fh, buf.ptr, MiB, 0, 0, st)
                submit_ms = ms_since(t)
                op.size.value = CHANGED["size"]
                op.file_offset.value = CHANGED["file_offset"]
                op.buf_offset.value = CHANGED["buf_offset"]
                pending = op.result.value == 0 and hip.stream_query(st) == NOT_READY
                hip.stream_synchronize(st)
                used = {"size": op.result.value, "file_offset": None, "buf_offset": None}
                for boff in (0, CHANGED["buf_offset"]):
                    if not kernels.count_not_const(buf.ptr + boff, 512 * KiB, 0):
                        continue
                    used["buf_offset"] = boff
                    for foff in (0, CHANGED["file_offset"]):
                        if not kernels.verify(buf.ptr + boff, 512 * KiB, foff, seed)[0]:
                            used["file_offset"] = foff
                    if kernels.count_not_const(buf.ptr + boff + 512 * KiB, 512 * KiB, 0):
                        used["bytes_written_to_buffer"] = MiB
                    else:
                        used["bytes_written_to_buffer"] = 512 * KiB
                if flags is not None:
                    hf.stream_deregister(st)
                hip.stream_destroy(st)
                out.append(
                    {
                        "flags": flags,
                        "submit_ms": submit_ms,
                        "changed_while_pending": pending,
                        "used": used,
                    }
                )
        finally:
            buf.close()
    return {"cases": out, "submitted": SUBMITTED, "changed": CHANGED}


def op_pipeline(p):
    n, kms, c = p.get("iters", 8), p.get("kernel_ms", 100), p.get("chunk", MiB)
    out = []
    with File(p["path"]) as f:
        buf = hf.DeviceBuffer(n * c, register=True)
        try:
            for _ in range(p.get("rounds", 2)):
                for v in p["variants"]:
                    settle()
                    a, b = hip.stream_create(), hip.stream_create()
                    kstream = a if v["kernel_stream"] == "same" else b
                    if v["registered"]:
                        hf.stream_register(a, 0)
                    e0, e1 = hip.event_create(), hip.event_create()
                    hip.event_record(e0, kstream)
                    ops, submit, launch = [], [], []
                    t0 = time.perf_counter()
                    for i in range(n):
                        t = time.perf_counter()
                        ops.append(hf.read_async(f.fh, buf.ptr, c, i * c, i * c, a))
                        submit.append(ms_since(t))
                        t = time.perf_counter()
                        busy_ms(kms, kstream)
                        launch.append(ms_since(t))
                    enqueue = ms_since(t0)
                    hip.event_record(e1, kstream)
                    hip.stream_synchronize(a)
                    hip.stream_synchronize(b)
                    total = ms_since(t0)
                    gpu = hip.event_elapsed_ms(e0, e1)
                    out.append(
                        dict(
                            v,
                            enqueue_ms=enqueue,
                            total_ms=total,
                            kernel_gpu_ms=round(gpu, 3),
                            submit_ms=submit,
                            launch_ms=launch,
                            results_ok=all(o.result.value == c for o in ops),
                            mismatched_reads=sum(1 for i in range(n) if _verify(buf.ptr + i * c, c, i * c, p["seed"])),
                        )
                    )
                    if v["registered"]:
                        hf.stream_deregister(a)
                    for x in (e0, e1):
                        hip.event_destroy(x)
                    hip.stream_destroy(a)
                    hip.stream_destroy(b)
        finally:
            buf.close()
    return {"runs": out, "iters": n, "kernel_ms": kms}


def op_stream_perf(p):  # noqa: C901
    K, seed, out = p.get("streams", 4), p["seed"], []  # noqa: N806
    with File(p["path"]) as f:
        for size, m in p["sizes"]:
            bufs = [hf.DeviceBuffer(m * size, register=True) for _ in range(K)]
            try:
                for rnd in range(p.get("rounds", 3)):
                    for flags in p["variants"]:
                        settle()
                        sts = [hip.stream_create() for _ in range(K)]
                        if flags is not None:
                            for s in sts:
                                hf.stream_register(s, flags)
                        ops, submit = [], []
                        t0 = time.perf_counter()
                        for j in range(m):
                            for i, s in enumerate(sts):
                                t = time.perf_counter()
                                ops.append(
                                    (
                                        i,
                                        j,
                                        hf.read_async(f.fh, bufs[i].ptr, size, (i * m + j) * size, j * size, s),
                                    )
                                )
                                submit.append(time.perf_counter() - t)
                        for s in sts:
                            hip.stream_synchronize(s)
                        wall = time.perf_counter() - t0
                        bad = sum(1 for _, _, o in ops if o.result.value != size)
                        wrong = sum(
                            1 for i, j, _ in ops if _verify(bufs[i].ptr + j * size, size, (i * m + j) * size, seed)
                        )
                        if flags is not None:
                            for s in sts:
                                hf.stream_deregister(s)
                        for s in sts:
                            hip.stream_destroy(s)
                        lat = workerlib.lat_summary(submit, "submit")
                        out.append(
                            {
                                "size": size,
                                "requests": K * m,
                                "flags": flags,
                                "round": rnd,
                                "wall_s": wall,
                                "gbps": K * m * size / wall / 1e9,
                                "submit_p50_ms": lat["submit_p50_ms"],
                                "submit_max_ms": lat["submit_max_ms"],
                                "submit_total_ms": sum(submit) * 1e3,
                                "bad_results": bad,
                                "mismatched_reads": wrong,
                            }
                        )
            finally:
                for b in bufs:
                    b.close()
    return {"runs": out, "streams": K}


def _reg(stream, flags=0):
    return hf.lib.hipFileStreamRegister(stream, flags).err


def _dereg(stream):
    return hf.lib.hipFileStreamDeregister(stream).err


def op_regapi(p):
    out = {}
    s = hip.stream_create()
    out["register"] = _reg(s)
    out["register_again"] = _reg(s)
    out["deregister"] = _dereg(s)
    out["deregister_again"] = _dereg(s)
    out["flags"] = {}
    for flags in (0x1, 0x2, 0x4, 0x8, 0xF, 0x10, 0x80000000):
        err = _reg(s, flags)
        out["flags"][hex(flags)] = err
        if not err:
            _dereg(s)
    seed = p["seed"]
    with File(p["path"]) as f, hf.DeviceBuffer(MiB, register=True) as buf:
        # the NULL stream can be registered like any other stream
        out["register_null"] = _reg(None)
        if not out["register_null"]:
            kernels.fill_const(buf.ptr, MiB, 0)
            hip.synchronize()
            op, err = _submit(hf.read_async, f.fh, buf.ptr, MiB, 0, 0, None)
            hip.stream_synchronize(None)
            out["null_registered_io"] = {
                "submit_error": err,
                "result": op.result.value if op else None,
                "mismatch": _verify(buf.ptr, MiB, 0, seed),
            }
            out["deregister_null"] = _dereg(None)
        # a deregistered stream keeps working as an unregistered one
        _reg(s)
        _dereg(s)
        kernels.fill_const(buf.ptr, MiB, 0)
        hip.synchronize()
        op, err = _submit(hf.read_async, f.fh, buf.ptr, MiB, 0, 0, s)
        hip.stream_synchronize(s)
        out["io_after_deregister"] = {
            "submit_error": err,
            "result": op.result.value if op else None,
            "mismatch": _verify(buf.ptr, MiB, 0, seed),
        }
        # a stream on another GPU than the buffer
        peer = p.get("peer_device")
        if peer is not None:
            hip.set_device(peer)
            ps = hip.stream_create()
            hip.set_device(p.get("device", 0))
            res = {}
            for label, register in (("unregistered", False), ("registered", True)):
                if register:
                    res["register_err"] = _reg(ps)
                kernels.fill_const(buf.ptr, MiB, 0)
                hip.synchronize()
                op, err = _submit(hf.read_async, f.fh, buf.ptr, MiB, 0, 0, ps)
                hip.stream_synchronize(ps)
                hip.synchronize()
                res[label] = {
                    "submit_error": err,
                    "result": op.result.value if op else None,
                    "buffer_bytes_changed": kernels.count_not_const(buf.ptr, MiB, 0),
                }
            _dereg(ps)
            hip.stream_destroy(ps)
            out["peer_device_stream"] = dict(res, stream_device=peer, buffer_device=p.get("device", 0))
    # registration across the last hipFileDriverClose
    s2 = hip.stream_create()
    hip.stream_synchronize(s2)
    settle()
    base = shmem_mib()
    life = {"register": _reg(s2)}
    life["pinned_mib_registered"] = round(shmem_mib() - base, 1)
    life["use_count_before_close"] = hf.use_count()
    e = hf.lib.hipFileDriverClose()
    life["driver_close"] = e.err
    life["use_count_after_close"] = hf.use_count()
    settle()
    life["pinned_mib_after_close"] = round(shmem_mib() - base, 1)
    e = hf.lib.hipFileDriverOpen()
    life["driver_open"] = e.err
    life["register_after_reopen"] = _reg(s2)
    life["deregister_after_reopen"] = _dereg(s2)
    life["deregister_again"] = _dereg(s2)
    settle()
    life["pinned_mib_end"] = round(shmem_mib() - base, 1)
    hip.stream_destroy(s2)
    out["driver_close"] = life
    hip.stream_destroy(s)
    return out


# --------------------------------------------------------------------------- HF-AB-05


def op_bufsize(p):
    setting = os.environ.get("HIPFILE_ASYNC_BUFFER_SIZE")
    S, size, foff, seed = p.get("streams", 4), p["size"], p["file_offset"], p["seed"]  # noqa: N806
    out = {"setting": setting}
    created = [hip.stream_create() for _ in range(S)]
    for st in created:
        hip.stream_synchronize(st)
    settle()
    base = shmem_mib()
    streams, reg_err = [], None
    for st in created:
        e = hf.lib.hipFileStreamRegister(st, 0)
        if e.err:
            reg_err = {"err": e.err, "name": hf.err_name(e.err), "hip_err": e.hip_drv_err}
            break
        streams.append(st)
    # reading the HIP last-error also clears it, so later kernel launches here are not affected
    out["hip_last_error_after_register"] = hip.last_error()
    nreg = len(streams)
    for st in created[nreg:]:
        hip.stream_destroy(st)
    out["register_error"] = reg_err
    out["registered"] = len(streams)
    out["pinned_mib_per_stream"] = round((shmem_mib() - base) / len(streams), 3) if streams else None
    with File(p["read_path"]) as r, File(p["write_path"], write=True, create=True) as w:
        buf = hf.DeviceBuffer(size + 64 * KiB, register=True)
        st = streams[0] if streams else hip.stream_create()
        try:
            for kind, fobj in (("read", r), ("write", w)):
                if kind == "write":
                    kernels.fill(buf.ptr, size, foff, seed)
                    hip.synchronize()
                c0 = io_calls()
                t = time.perf_counter()
                fn = hf.read_async if kind == "read" else hf.write_async
                op, err = _submit(fn, fobj.fh, buf.ptr, size, foff, 0, st)
                last = hip.last_error()
                hip.stream_synchronize(st)
                wall = time.perf_counter() - t
                c1 = io_calls()
                res = {
                    "submit_error": err,
                    "hip_last_error_after_submit": last,
                    "result": op.result.value if op else None,
                    "syscalls": c1[0] - c0[0] if kind == "read" else c1[1] - c0[1],
                    "wall_s": wall,
                }
                if op and op.result.value == size:
                    res["gbps"] = size / wall / 1e9
                    if kind == "read":
                        res["mismatch"] = _verify(buf.ptr, size, foff, seed)
                out[kind] = res
            os.fsync(w.fd)
        finally:
            if not streams:
                hip.stream_destroy(st)
            buf.close()
        for st in streams:
            hf.stream_deregister(st)
            hip.stream_destroy(st)
        # operations queued on an unregistered stream each hold their own buffer
        q = p.get("queued", 8)
        qbuf = hf.DeviceBuffer(q * MiB, register=True)
        st = hip.stream_create()
        try:
            settle()
            before = shmem_mib()
            busy_ms(800, st)
            ops = [_submit(hf.read_async, r.fh, qbuf.ptr, MiB, i * MiB, i * MiB, st) for i in range(q)]
            peak = shmem_mib() - before
            hip.last_error()
            hip.stream_synchronize(st)
            settle(1.0)
            out["queued_unregistered"] = {
                "ops": q,
                "pinned_mib_while_queued": round(peak, 1),
                "pinned_mib_after": round(shmem_mib() - before, 1),
                "submit_errors": [e for _, e in ops if e],
                "results_ok": all(o and o.result.value == MiB for o, _ in ops),
            }
        finally:
            hip.stream_destroy(st)
            qbuf.close()
    return out


class _CacheStatRange(ctypes.Structure):
    _fields_ = [("off", ctypes.c_uint64), ("len", ctypes.c_uint64)]


class _CacheStat(ctypes.Structure):
    _fields_ = [
        (n, ctypes.c_uint64) for n in ("nr_cache", "nr_dirty", "nr_writeback", "nr_evicted", "nr_recently_evicted")
    ]


_libc = ctypes.CDLL(None, use_errno=True)
SYS_cachestat = 451  # x86_64, Linux 6.5+


def cachestat(fd, length):
    rng, cs = _CacheStatRange(0, length), _CacheStat()
    if _libc.syscall(SYS_cachestat, fd, ctypes.byref(rng), ctypes.byref(cs), 0) != 0:
        return {"error": os.strerror(ctypes.get_errno())}
    return {n: getattr(cs, n) for n, _ in _CacheStat._fields_}


def op_durability(p):
    size, seed, out = p["size"], p["seed"], {}
    buf = hf.DeviceBuffer(size, register=True)
    st = hip.stream_create()
    hf.stream_register(st, 0)
    try:
        kernels.fill(buf.ptr, size, 0, seed)
        hip.synchronize()
        for kind in ("async", "sync"):
            with File(p[f"{kind}_path"], write=True, create=True) as f:
                t = time.perf_counter()
                if kind == "async":
                    op = hf.write_async(f.fh, buf.ptr, size, 0, 0, st)
                    hip.stream_synchronize(st)
                    n = op.result.value
                else:
                    n = hf.write(f.fh, buf.ptr, size, 0)
                out[kind] = {"bytes": n, "wall_s": time.perf_counter() - t, **cachestat(f.fd, size)}
    finally:
        hf.stream_deregister(st)
        hip.stream_destroy(st)
        buf.close()
    out["page_size"] = os.sysconf("SC_PAGE_SIZE")
    return out


# --------------------------------------------------------------------------- HF-AB-04


def op_concurrency(p):  # noqa: C901
    """Every fastpath call sleeps `delay_ms` in the shim; wall / delay counts serialized calls."""
    K, q, out = p["k"], 4 * KiB, {}  # noqa: N806
    dev0 = p.get("device", 0)
    devices = p.get("devices") or [dev0]
    with File(p["path"]) as f:
        bufs = {}
        for d in devices:
            hip.set_device(d)
            bufs[d] = hf.DeviceBuffer(K * q, register=True)
        hip.set_device(dev0)
        try:
            for _rnd in range(p.get("rounds", 2)):
                runs = {}
                # sync hipFileRead from K threads
                barrier = threading.Barrier(K + 1)
                res = [None] * K

                def reader(i):
                    hip.set_device(dev0)
                    barrier.wait()  # noqa: B023
                    res[i] = hf.read_raw(f.fh, bufs[dev0].ptr, q, i * q, i * q)[0]  # noqa: B023

                ths = [threading.Thread(target=reader, args=(i,)) for i in range(K)]
                for th in ths:
                    th.start()
                barrier.wait()
                t0 = time.perf_counter()
                for th in ths:
                    th.join()
                runs["sync_threads"] = {
                    "calls": K,
                    "wall_s": time.perf_counter() - t0,
                    "ok": res.count(q),
                }
                # K streams on one GPU, one read each
                for label, nstreams in (("async_streams", K), ("async_one_stream", 1)):
                    sts = [hip.stream_create() for _ in range(nstreams)]
                    for s in sts:
                        hf.stream_register(s, 0)
                    t0 = time.perf_counter()
                    ops = [hf.read_async(f.fh, bufs[dev0].ptr, q, i * q, i * q, sts[i % nstreams]) for i in range(K)]
                    for s in sts:
                        hip.stream_synchronize(s)
                    runs[label] = {
                        "calls": K,
                        "streams": nstreams,
                        "wall_s": time.perf_counter() - t0,
                        "ok": sum(o.result.value == q for o in ops),
                    }
                    for s in sts:
                        hf.stream_deregister(s)
                        hip.stream_destroy(s)
                # one stream per GPU
                if len(devices) > 1:
                    sts = []
                    for d in devices:
                        hip.set_device(d)
                        s = hip.stream_create()
                        hf.stream_register(s, 0)
                        sts.append((d, s))
                    hip.set_device(dev0)
                    t0 = time.perf_counter()
                    ops = []
                    for i, (d, s) in enumerate(sts):
                        hip.set_device(d)
                        ops.append(hf.read_async(f.fh, bufs[d].ptr, q, i * q, 0, s))
                    for d, s in sts:
                        hip.set_device(d)
                        hip.stream_synchronize(s)
                    runs["async_stream_per_gpu"] = {
                        "calls": len(sts),
                        "gpus": len(sts),
                        "wall_s": time.perf_counter() - t0,
                        "ok": sum(o.result.value == q for o in ops),
                    }
                    for d, s in sts:
                        hip.set_device(d)
                        hf.stream_deregister(s)
                        hip.stream_destroy(s)
                    hip.set_device(dev0)
                # one batch of K requests
                batch = hf.Batch(K)
                try:
                    t0 = time.perf_counter()
                    arr = batch.submit([(hf.BatchRead, f.fh, bufs[dev0].ptr, i * q, i * q, q) for i in range(K)])
                    evs = batch.wait_all(K, timeout_s=60 + 4 * K * p["delay_ms"] / 1e3)
                    del arr
                    runs["batch"] = {
                        "calls": K,
                        "wall_s": time.perf_counter() - t0,
                        "ok": sum(1 for _, st_, ret in evs if st_ == hf.StatusComplete and ret == q),
                    }
                finally:
                    batch.destroy()
                for name, r_ in runs.items():
                    r_["serialized_calls"] = round(r_["wall_s"] / (p["delay_ms"] / 1e3), 2)
                    prev = out.get(name)
                    if prev is None or r_["wall_s"] < prev["wall_s"]:
                        out[name] = r_
        finally:
            for d, b in bufs.items():
                hip.set_device(d)
                b.close()
            hip.set_device(dev0)
    return {"runs": out, "k": K, "delay_ms": p["delay_ms"], "devices": devices}


def op_hostfn_control(p):
    """No hipFile: `k` HIP host functions that each run libc usleep(delay) directly, on k
    streams of one GPU and on one stream per GPU; wall / delay counts serialized calls."""
    K, delay_us, dev0 = p["k"], int(p["delay_ms"] * 1000), p.get("device", 0)  # noqa: N806
    usleep = ctypes.cast(ctypes.CDLL(None).usleep, ctypes.c_void_p)
    layouts = {"streams_one_gpu": [dev0] * K}
    if len(p.get("devices") or []) > 1:
        layouts["stream_per_gpu"] = list(p["devices"])
    out = {}
    for name, devs in layouts.items():
        sts = []
        for d in devs:
            hip.set_device(d)
            sts.append((d, hip.stream_create()))
        t0 = time.perf_counter()
        for d, s in sts:
            hip.set_device(d)
            err = hip.raw("hipLaunchHostFunc", ctypes.c_void_p(s), usleep, ctypes.c_void_p(delay_us))
            hip.check("hipLaunchHostFunc", err)
        for d, s in sts:
            hip.set_device(d)
            hip.stream_synchronize(s)
        wall = time.perf_counter() - t0
        for d, s in sts:
            hip.set_device(d)
            hip.stream_destroy(s)
        out[name] = {
            "host_functions": len(sts),
            "gpus": len(set(devs)),
            "wall_s": wall,
            "serialized_calls": round(wall / (delay_us / 1e6), 2),
        }
    hip.set_device(dev0)
    return {"runs": out, "delay_ms": p["delay_ms"]}


def op_throughput(p):  # noqa: C901
    files, R = p["files"], p["chunk"]  # noqa: N806
    per_file = p["bytes_per_file"]
    nreq = per_file // R
    K = len(files)  # noqa: N806
    handles = [File(x["path"]) for x in files]
    rings = [hf.DeviceBuffer(2 * R, register=True) for _ in range(K)]
    qdepth = min(hf.MAX_BATCH, p.get("batch_per_file", 4) * K)
    slots = hf.DeviceBuffer(qdepth * R, register=True)
    out = []

    def check_last(j, ptr, off):
        return _verify(ptr, R, off, files[j]["seed"])

    try:
        for rnd in range(p.get("rounds", 3)):
            for v in p["variants"]:
                wrong = []
                t0 = time.perf_counter()
                if v == "sync_1":
                    for i in range(nreq):
                        for j in range(K):
                            hf.read(handles[j].fh, rings[j].ptr, R, i * R, (i % 2) * R)
                elif v == "sync_k":
                    errs = []

                    def run(j):
                        try:
                            for i in range(nreq):
                                hf.read(handles[j].fh, rings[j].ptr, R, i * R, (i % 2) * R)
                        except Exception as e:
                            errs.append(str(e))  # noqa: B023

                    ths = [threading.Thread(target=run, args=(j,)) for j in range(K)]
                    for th in ths:
                        th.start()
                    for th in ths:
                        th.join()
                    if errs:
                        raise RuntimeError(errs[0])
                elif v in ("async_1", "async_k"):
                    sts = [hip.stream_create() for _ in range(1 if v == "async_1" else K)]
                    for s in sts:
                        hf.stream_register(s, 0)
                    ops = []
                    for i in range(nreq):
                        for j in range(K):
                            s = sts[0 if v == "async_1" else j]
                            ops.append(hf.read_async(handles[j].fh, rings[j].ptr, R, i * R, (i % 2) * R, s))
                    for s in sts:
                        hip.stream_synchronize(s)
                    short = sum(o.result.value != R for o in ops)
                    for s in sts:
                        hf.stream_deregister(s)
                        hip.stream_destroy(s)
                    if short:
                        raise RuntimeError(f"{short} async reads returned short")
                elif v == "batch_k":
                    batch = hf.Batch(qdepth)
                    try:
                        todo = [(j, i) for i in range(nreq) for j in range(K)]
                        free = list(range(qdepth))
                        inflight = {}
                        arrays = []
                        while todo or inflight:
                            group = []
                            while todo and free:
                                j, i = todo.pop(0)
                                slot = free.pop()
                                group.append((j, i, slot))
                            if group:
                                ios = [
                                    (hf.BatchRead, handles[j].fh, slots.ptr, slot * R, i * R, R) for j, i, slot in group
                                ]
                                arr = hf.Batch.params(ios)
                                for n_, (j, i, slot) in enumerate(group):
                                    arr[n_].cookie = (slot << 32) | (j << 20) | i | (1 << 62)
                                    inflight[arr[n_].cookie] = (j, i, slot)
                                err = hf.lib.hipFileBatchIOSubmit(batch.handle, len(ios), arr, 0).err
                                if err:
                                    raise hf.HipFileError("hipFileBatchIOSubmit", err)
                                arrays.append(arr)
                            for ck, st_, ret in batch.status(1, qdepth, timeout_s=30):
                                j, i, slot = inflight.pop(ck)
                                if st_ != hf.StatusComplete or ret != R:
                                    raise RuntimeError(f"batch read {j}/{i}: status {st_} ret {ret}")
                                free.append(slot)
                                if i == nreq - 1:
                                    v_ = check_last(j, slots.ptr + slot * R, i * R)
                                    if v_:
                                        wrong.append(dict(file=j, **v_))
                    finally:
                        batch.destroy()
                wall = time.perf_counter() - t0
                if v != "batch_k":
                    for j in range(K):
                        v_ = check_last(j, rings[j].ptr + ((nreq - 1) % 2) * R, (nreq - 1) * R)
                        if v_:
                            wrong.append(dict(file=j, **v_))
                out.append(
                    {
                        "variant": v,
                        "round": rnd,
                        "bytes": K * nreq * R,
                        "wall_s": wall,
                        "gbps": K * nreq * R / wall / 1e9,
                        "mismatches": wrong,
                    }
                )
    finally:
        slots.close()
        for b in rings:
            b.close()
        for h in handles:
            h.close()
    return {"runs": out, "files": K, "chunk": R, "requests_per_file": nreq, "batch_depth": qdepth}


def op_stream_probe(p):
    """One call on a special stream handle; the test runs every call in its own process."""
    handle, call = p["handle"], p["call"]
    if call == "hipStreamGetDevice":
        dev = ctypes.c_int(-1)
        err = hip.raw("hipStreamGetDevice", ctypes.c_void_p(handle), ctypes.byref(dev))
        return {"err": err, "device": dev.value}
    if call == "hipStreamSynchronize":
        return {"err": hip.raw("hipStreamSynchronize", ctypes.c_void_p(handle))}
    if call == "hipFileStreamRegister":
        e = hf.lib.hipFileStreamRegister(handle, 0)
        if not e.err:
            hf.stream_deregister(handle)
        return {"err": e.err, "hip_err": e.hip_drv_err}
    with File(p["path"]) as f:
        buf = hf.DeviceBuffer(MiB, register=True)
        try:
            op, err = _submit(hf.read_async, f.fh, buf.ptr, MiB, 0, 0, handle)
            hip.stream_synchronize(handle)
            return {
                "submit_error": err,
                "result": op.result.value if op else None,
                "mismatch": _verify(buf.ptr, MiB, 0, p["seed"]) if op else None,
            }
        finally:
            buf.close()


# --------------------------------------------------------------------------- HF-AB-10 / 11


def _one(kind, fh, ptr, size, foff, boff, stream, async_fn, raw):
    """One request of `kind`: did it report that it moved `size` bytes, and what exactly."""
    if kind == "sync":
        ret, err = raw(fh, ptr, size, foff, boff)
        return {"claimed": ret == size, "ret": ret, "errno": err}
    op, err = _submit(async_fn, fh, ptr, size, foff, boff, stream)
    if op:
        hip.stream_synchronize(stream)
    return {
        "claimed": bool(op) and op.result.value == size,
        "submit_error": err,
        "result": op.result.value if op else None,
    }


def op_request(p):
    """One read and one write of `size` bytes at `file_offset` (buffer offset `buf_offset`),
    through hipFileRead / hipFileWrite (kind "sync") or hipFileReadAsync / hipFileWriteAsync on
    a registered stream (kind "async"): what each call reported, whether the data read matches
    the pattern and whether a read that moved nothing left the destination buffer untouched.
    The test checks the file written."""
    kind, size = p["kind"], p["size"]
    foff, boff = p["file_offset"], p.get("buf_offset", 0)
    span = -(-(boff + size) // (4 * KiB)) * 4 * KiB
    out = {"kind": kind, "size": size, "file_offset": foff, "buf_offset": boff}
    stream = hip.stream_create() if kind == "async" else None
    registered = False
    try:
        if stream is not None:
            hf.stream_register(stream, 0)
            registered = True
        with File(p["read_path"]) as r, File(p["write_path"], write=True, create=True) as w:
            a = hf.DeviceBuffer(span, register=True)
            b = hf.DeviceBuffer(span, register=True)
            try:
                kernels.fill_const(a.ptr, a.size, CANARY)
                kernels.fill(b.ptr + boff, size, foff, p["write_seed"])
                hip.synchronize()
                out["read"] = _one(kind, r.fh, a.ptr, size, foff, boff, stream, hf.read_async, hf.read_raw)
                out["write"] = _one(kind, w.fh, b.ptr, size, foff, boff, stream, hf.write_async, hf.write_raw)
                out["read"]["mismatch"] = _verify(a.ptr + boff, size, foff, p["read_seed"])
                out["read"]["not_canary"] = kernels.count_not_const(a.ptr, a.size, CANARY)
                os.fsync(w.fd)
            finally:
                a.close()
                b.close()
    finally:
        if registered:
            hf.stream_deregister(stream)
        if stream is not None:
            hip.stream_destroy(stream)
    return out


OPS = {
    "stream_probe": op_stream_probe,
    "default_stream": op_default_stream,
    "multistream": op_multistream,
    "binding": op_binding,
    "pipeline": op_pipeline,
    "stream_perf": op_stream_perf,
    "regapi": op_regapi,
    "bufsize": op_bufsize,
    "durability": op_durability,
    "concurrency": op_concurrency,
    "hostfn_control": op_hostfn_control,
    "throughput": op_throughput,
    "request": op_request,
}


def main(p):
    hip.init()
    hip.set_device(p.get("device", 0))
    hf.driver_open()
    before = hf.path_summary()
    res = OPS[p["op"]](p)
    if hf.use_count() > 0:
        res["path_delta"] = workerlib.stats_delta(before, hf.path_summary())
    res["pid"] = os.getpid()
    return res


if __name__ == "__main__":
    workerlib.run(main)
