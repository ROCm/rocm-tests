# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""hipFile I/O with a known byte count per path, and the statistics hipFile reports for it.

params = {"device": 0, "scratch": DIR, "ctl": DIR, "file_mib": 16, "phases": [phase, ...]}
phase kinds:
  {"dev": D, "sync_mib": N, "batch_mib": N, "async_mib": N, "unaligned": N, "current": C,
   "threads": T}
      I/O into GPU D's buffer with GPU C (default D) the calling thread's active device:
      sync    N x 1 MiB hipFileWrite then N x 1 MiB hipFileRead (fastpath); with "threads": T the
              N requests are split over T threads (N <= file_mib, so no two threads share an
              offset), each with GPU C current
      batch   N x 1 MiB reads through hipFileBatchIOSubmit (fastpath)
      async   N x 1 MiB hipFileReadAsync on a registered stream (fastpath)
      unaligned N reads of UNALIGNED_SIZE bytes at an unaligned offset (POSIX fallback)
  {"hold": NAME}
      write ctl/NAME.pid (this process id) and the statistics so far to ctl/NAME.json, then wait
      for ctl/NAME.go, so the test can attach ais-stats to a process that is still running
"hold_before_open": NAME holds the same way before the first hipFile call (library loaded only).

The result holds what this process moved itself (the "application-reported" bytes, per GPU and
per API) next to every field of hipFileGetStatsL1/L2/L3 at the end, and each GPU's PCI address
and HIP UUID read straight from the HIP runtime.
"""

import contextlib
import json
import os
import sys
import threading
import time

from _common import hf, hip, init, pattern, workerlib

MiB = 1 << 20
UNALIGNED_SIZE = 2302
UNALIGNED_OFFSET = 1000
SEED = 13


def dump():
    """Every field of the three statistics levels."""
    s1, s2, s3 = hf.stats_l1(), hf.stats_l2(), hf.stats_l3()
    slots = {}
    for i in range(hf.MAX_GPUS):
        g = s3.per_gpu_stats[i]
        d = {f: getattr(g, f) for f in hf.GPU_FIELDS}
        d["uuid"] = bytes(g.uuid).hex()
        slots[i] = d
    return {
        "l1": hf.l1_dict(s1),
        "l2_basic": hf.l1_dict(s2.basic),
        "l2_read_hist": list(s2.read_size_kb_hist),
        "l2_write_hist": list(s2.write_size_kb_hist),
        "l3_basic": hf.l1_dict(s3.detailed.basic),
        "l3_num_gpus": s3.num_gpus,
        "l3": slots,
    }


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.rename(tmp, path)


def _hold(ctl, name, timeout, stats=True):
    # Before the first hipFile call there must be no stats call either: it would start the
    # library (and its statistics server).
    _write_json(os.path.join(ctl, name + ".json"), dump() if stats else {})
    with open(os.path.join(ctl, name + ".pid.tmp"), "w") as f:
        f.write(str(os.getpid()))
    os.rename(os.path.join(ctl, name + ".pid.tmp"), os.path.join(ctl, name + ".pid"))
    go, deadline = os.path.join(ctl, name + ".go"), time.monotonic() + timeout
    while not os.path.exists(go):
        if time.monotonic() > deadline:
            raise TimeoutError(f"hold {name}: no release after {timeout}s")
        time.sleep(0.02)


class Gpu:
    """One registered device buffer per GPU, allocated with that GPU active."""

    def __init__(self, dev):
        self.dev = dev
        hip.set_device(dev)
        self.buf = hf.DeviceBuffer(MiB, register=True)
        self.stream = None

    def close(self):
        hip.set_device(self.dev)
        if self.stream is not None:
            with contextlib.suppress(Exception):
                hf.stream_deregister(self.stream)
            hip.stream_destroy(self.stream)
        self.buf.close()


def _sync_threads(fh, ptr, n, file_mib, threads, current):
    """n x 1 MiB writes then n x 1 MiB reads, split over `threads` threads. The active HIP device is
    per thread, so each thread sets it first. All threads share one registered buffer: only the
    statistics are checked, not the data."""
    errors = []

    def run(k):
        try:
            hip.set_device(current)
            for i in range(k, n, threads):
                hf.write(fh, ptr, MiB, (i % file_mib) * MiB)
            for i in range(k, n, threads):
                hf.read(fh, ptr, MiB, (i % file_mib) * MiB)
        except BaseException as e:
            errors.append(e)

    pool = [threading.Thread(target=run, args=(k,)) for k in range(threads)]
    for t in pool:
        t.start()
    for t in pool:
        t.join()
    if errors:
        raise errors[0]


def _batch_reads(fh, ptr, n, file_mib):
    if not n:
        return 0
    done = 0
    batch = hf.Batch(capacity=min(n, hf.MAX_BATCH))
    try:
        ops = [(hf.BatchRead, fh, ptr, 0, (i % file_mib) * MiB, MiB) for i in range(n)]
        for k in range(0, n, batch.capacity):
            chunk = ops[k : k + batch.capacity]
            # The params array must outlive the requests, so keep it until they complete.
            params = batch.submit(chunk)
            events = batch.wait_all(len(chunk))
            assert len(params) == len(events)
            for _cookie, status, ret in events:
                if status != hf.StatusComplete or ret != MiB:
                    raise RuntimeError(f"batch read status {status} ret {ret}")
                done += ret
    finally:
        batch.destroy()
    return done


def _async_reads(fh, gpu, n, file_mib, current):
    if not n:
        return 0
    if gpu.stream is None:
        # The stream belongs to the buffer's GPU even when another GPU is current.
        hip.set_device(gpu.dev)
        gpu.stream = hip.stream_create()
        hf.stream_register(gpu.stream, 0)
        hip.set_device(current)
    ops = [hf.read_async(fh, gpu.buf.ptr, MiB, (i % file_mib) * MiB, 0, gpu.stream) for i in range(n)]
    hip.stream_synchronize(gpu.stream)
    for op in ops:
        if op.result.value != MiB:
            raise RuntimeError(f"async read returned {op.result.value}")
    return n * MiB


def _unaligned_reads(fh, ptr, n, file_mib):
    for i in range(n):
        ret, err = hf.read_raw(fh, ptr, UNALIGNED_SIZE, (i % file_mib) * MiB + UNALIGNED_OFFSET)
        if ret != UNALIGNED_SIZE:
            raise RuntimeError(f"unaligned read returned {ret} (errno {err})")
    return n * UNALIGNED_SIZE


def _phase(fh, gpu, ph, file_mib):
    current = int(ph.get("current", gpu.dev))
    hip.set_device(current)
    ptr = gpu.buf.ptr
    sync, batch, async_, unaligned = (int(ph.get(k, 0)) for k in ("sync_mib", "batch_mib", "async_mib", "unaligned"))
    threads = max(1, int(ph.get("threads", 1)))
    out = {"dev": gpu.dev, "threads": threads}
    start = time.perf_counter()
    if threads == 1:
        for i in range(sync):
            hf.write(fh, ptr, MiB, (i % file_mib) * MiB)
        for i in range(sync):
            hf.read(fh, ptr, MiB, (i % file_mib) * MiB)
    else:
        _sync_threads(fh, ptr, sync, file_mib, threads, current)
    out["sync_seconds"] = time.perf_counter() - start
    out["sync_write_bytes"] = out["sync_read_bytes"] = sync * MiB
    out["sync_ops"] = sync
    out["batch_read_bytes"], out["batch_ops"] = _batch_reads(fh, ptr, batch, file_mib), batch
    out["async_read_bytes"], out["async_ops"] = _async_reads(fh, gpu, async_, file_mib, current), async_
    out["unaligned_read_bytes"] = _unaligned_reads(fh, ptr, unaligned, file_mib)
    out["unaligned_ops"] = unaligned
    out["seconds"] = time.perf_counter() - start
    return out


def main(p):
    device = int(p.get("device", 0))
    file_mib = int(p.get("file_mib", 16))
    if p.get("hold_before_open"):
        _hold(p["ctl"], p["hold_before_open"], 300, stats=False)
    init(device, open_driver=True)
    path = os.path.join(p["scratch"], f"obs-{os.getpid()}.bin")
    pattern.write_pattern_file(path, file_mib * MiB, SEED)
    fd = os.open(path, os.O_RDWR | os.O_DIRECT)
    fh = hf.handle_register(fd)
    gpus, phases = {}, []
    try:
        for ph in p["phases"]:
            if "hold" in ph:
                _hold(p["ctl"], ph["hold"], float(ph.get("timeout", 300)))
                continue
            dev = int(ph["dev"])
            if dev not in gpus:
                gpus[dev] = Gpu(dev)
            phases.append(_phase(fh, gpus[dev], ph, file_mib))
        stats = dump()
        identity = {str(d): {"bdf": hip.pci_bus_id(d), "uuid": hip.device_uuid(d).hex()} for d in sorted(gpus)}
    finally:
        for g in gpus.values():
            g.close()
        hf.handle_deregister(fh)
        os.close(fd)
        with contextlib.suppress(OSError):
            os.unlink(path)
    _EXIT[0] = int(p.get("exit_code", 0))
    return {
        "pid": os.getpid(),
        "phases": phases,
        "stats": stats,
        "identity": identity,
        "device_count": hip.device_count(),
        "exit_code": _EXIT[0],
    }


# A launched application's own exit status, to check whether ais-stats passes it on.
_EXIT = [0]

if __name__ == "__main__":
    workerlib.run(main)
    sys.exit(_EXIT[0])
