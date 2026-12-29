# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Exercise every public hipFile API once so a profiler can be checked for full coverage.

params = {"device": 0, "scratch": DIR}

Each entry point is invoked at least once, including the stubbed driver / parameter calls and
the async and batch paths. Return values are ignored on purpose: the dispatch shim records the
call whatever it returns, so this worker's job is only to reach every symbol. The worker reports
the API names it called so the test can assert the trace contains all of them.
"""

from collections import Counter
import contextlib
import os

from _common import hf, hip, init, workerlib

MiB = 1 << 20


def main(p):
    dev = int(p.get("device", 0))
    init(dev, open_driver=False)
    called = []

    def call(name, fn):
        called.append(name)
        with contextlib.suppress(Exception):
            fn()

    # Driver lifecycle and the stubbed driver setters (they return errors, but still dispatch).
    call("hipFileGetVersion", hf.version)
    call("hipFileDriverOpen", hf.driver_open)
    call("hipFileUseCount", hf.use_count)
    call("hipFileDriverGetProperties", hf.driver_properties_raw)
    call("hipFileDriverSetPollMode", lambda: hf.raw_call("hipFileDriverSetPollMode", True, 0))
    call(
        "hipFileDriverSetMaxDirectIOSize",
        lambda: hf.raw_call("hipFileDriverSetMaxDirectIOSize", MiB),
    )
    call("hipFileDriverSetMaxCacheSize", lambda: hf.raw_call("hipFileDriverSetMaxCacheSize", MiB))
    call(
        "hipFileDriverSetMaxPinnedMemSize",
        lambda: hf.raw_call("hipFileDriverSetMaxPinnedMemSize", MiB),
    )

    # Parameter getters and setters (also stubbed to errors).
    call("hipFileGetParameterSizeT", lambda: hf.get_param_size_t("ProfileStats"))
    call("hipFileGetParameterBool", lambda: hf.get_param_bool("ForceCompatMode"))
    call("hipFileGetParameterString", lambda: hf.get_param_string("LoggingLevel"))
    call("hipFileSetParameterSizeT", lambda: hf.raw_call("hipFileSetParameterSizeT", 0, 0))
    call("hipFileSetParameterBool", lambda: hf.raw_call("hipFileSetParameterBool", 2, False))
    call("hipFileSetParameterString", lambda: hf.raw_call("hipFileSetParameterString", 0, b"info"))
    call("hipFileGetOpErrorString", lambda: hf.error_string(0))

    path = os.path.join(p["scratch"], "census.bin")
    with open(path, "wb") as f:
        f.write(b"\0" * (8 * MiB))
    fd = os.open(path, os.O_RDWR | os.O_DIRECT)
    buf = hf.DeviceBuffer(MiB, register=False)
    fh = stream = None
    try:
        # Handle and buffer registration.
        _err, fh = hf.handle_register_raw(fd)
        called.append("hipFileHandleRegister")
        call("hipFileBufRegister", lambda: hf.buf_register(buf.ptr, buf.size))

        # Synchronous read and write.
        call("hipFileWrite", lambda: hf.write(fh, buf.ptr, MiB, 0))
        call("hipFileRead", lambda: hf.read(fh, buf.ptr, MiB, 0))

        # Batch set up / submit / status / cancel / destroy.
        batch = hf.Batch(capacity=4)
        called += ["hipFileBatchIOSetUp"]
        with contextlib.suppress(Exception):
            arr = batch.submit([(hf.BatchRead, fh, buf.ptr, 0, 0, MiB)])
            called.append("hipFileBatchIOSubmit")
            batch.wait_all(1)
            called.append("hipFileBatchIOGetStatus")
            del arr
        call("hipFileBatchIOCancel", batch.cancel)
        call("hipFileBatchIODestroy", batch.destroy)

        # Async read / write with a registered stream.
        stream = hip.stream_create()
        call("hipFileStreamRegister", lambda: hf.stream_register(stream, 0))
        with contextlib.suppress(Exception):
            op = hf.write_async(fh, buf.ptr, MiB, 0, 0, stream)
            called.append("hipFileWriteAsync")
            op2 = hf.read_async(fh, buf.ptr, MiB, 0, 0, stream)
            called.append("hipFileReadAsync")
            hip.stream_synchronize(stream)
            del op, op2
        call("hipFileStreamDeregister", lambda: hf.stream_deregister(stream))

        # Statistics at every level.
        call("hipFileGetStatsL1", hf.stats_l1)
        call("hipFileGetStatsL2", hf.stats_l2)
        call("hipFileGetStatsL3", hf.stats_l3)

        call("hipFileBufDeregister", lambda: hf.buf_deregister(buf.ptr))
    finally:
        if stream is not None:
            hip.stream_destroy(stream)
        if fh is not None:
            call("hipFileHandleDeregister", lambda: hf.handle_deregister(fh))
        buf.close()
        os.close(fd)
        with contextlib.suppress(Exception):
            os.unlink(path)
    call("hipFileDriverClose", hf.driver_close)

    counts = dict(Counter(called))
    # Preserve order but drop duplicates.
    seen, order = set(), []
    for n in called:
        if n not in seen:
            seen.add(n)
            order.append(n)
    return {"called": order, "counts": counts, "pid": os.getpid()}


if __name__ == "__main__":
    workerlib.run(main)
