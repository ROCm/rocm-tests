# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Reads one file into one GPU with several threads (HF-MC-01 and HF-MC-03).

params = {"device": 0, "path": ..., "size": ..., "chunk": ..., "threads": 4, "rounds": 3,
          "seed": ..., "barrier": path prefix or None, "parties": N}

The file is split into ``chunk``-sized requests that the threads take in turn (request i goes to
thread i % threads), each thread reading into its own registered buffer. Round 0 verifies every
request on the GPU; rounds 1..rounds are timed and not verified. With a barrier, every process
of a parallel run waits for the others before each round, so they measure the same interval.
Per round: CLOCK_MONOTONIC start and end, GB/s of the bytes read, completed and failed requests,
mismatches, and for the timed rounds the completion time and size of every request. Also the L3
path delta and the CPUs the process may run on. A reader thread that raises fails the worker.
"""

import os
import threading
import time

from hftest import hip, hipfile as hf, kernels, workerlib


def main(p):  # noqa: C901
    dev = p.get("device", 0)
    hip.init()
    hip.set_device(dev)
    hf.driver_open()
    size, chunk, threads = int(p["size"]), int(p["chunk"]), int(p.get("threads", 4))
    seed, rounds = int(p["seed"]), int(p.get("rounds", 3))
    requests = (size + chunk - 1) // chunk
    bufs = [hf.DeviceBuffer(chunk, register=True) for _ in range(threads)]
    fd = os.open(p["path"], os.O_RDONLY | os.O_DIRECT)
    fh = hf.handle_register(fd)
    before = hf.path_summary()

    def reader(t, verify, out):
        try:
            hip.set_device(dev)
            b = bufs[t]
            for i in range(t, requests, threads):
                off = i * chunk
                n = min(chunk, size - off)
                ret, err = hf.read_raw(fh, b.ptr, n, off, 0)
                if ret != n:
                    out["failed"] += 1
                    if out["first_error"] is None:
                        out["first_error"] = {"offset": off, "ret": ret, "errno": err}
                        if ret < -1:
                            out["first_error"]["name"] = hf.err_name(-ret)
                    continue
                out["done"].append((time.monotonic(), n))
                if verify:
                    bad, first = kernels.verify(b.ptr, n, off, seed)
                    if bad:
                        out["mismatches"] += bad
                        if out["first_bad"] is None:
                            out["first_bad"] = off + first
        except Exception as e:  # re-raised by the main thread
            out["error"] = f"{type(e).__name__}: {e}"

    res = {"rounds": [], "requests": requests, "cpus": len(os.sched_getaffinity(0))}
    try:
        for r in range(rounds + 1):
            if p.get("barrier"):
                workerlib.Barrier(f"{p['barrier']}.{r}", int(p["parties"])).wait(timeout=600)
            outs = [
                {
                    "failed": 0,
                    "mismatches": 0,
                    "first_error": None,
                    "first_bad": None,
                    "done": [],
                    "error": None,
                }
                for _ in range(threads)
            ]
            ts = [threading.Thread(target=reader, args=(t, r == 0, outs[t])) for t in range(threads)]
            t0 = time.monotonic()
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            t1 = time.monotonic()
            errors = [o["error"] for o in outs if o["error"]]
            if errors:
                raise RuntimeError(f"round {r}: a reader thread stopped: {errors[0]}")
            done = sorted(x for o in outs for x in o["done"])
            res["rounds"].append(
                {
                    "round": r,
                    "verified": r == 0,
                    "start": t0,
                    "end": t1,
                    "gbps": sum(n for _, n in done) / (t1 - t0) / 1e9,
                    "completed": len(done),
                    "done": [[round(t, 6), n] for t, n in done] if r else [],
                    "failed": sum(o["failed"] for o in outs),
                    "mismatches": sum(o["mismatches"] for o in outs),
                    "first_error": next((o["first_error"] for o in outs if o["first_error"]), None),
                    "first_bad": min((o["first_bad"] for o in outs if o["first_bad"] is not None), default=None),
                }
            )
    finally:
        hf.handle_deregister(fh)
        os.close(fd)
        for b in bufs:
            b.close()
    res["path_delta"] = workerlib.stats_delta(before, hf.path_summary())
    return res


if __name__ == "__main__":
    workerlib.run(main)
