# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""General-purpose hipFile I/O worker: runs a list of operations and reports per-op results.

params = {"device": 0, "open_driver": true, "ops": [op, ...]}
op kinds:
  write / read    hipFile I/O of `size` bytes in `chunk` pieces at `file_offset`
                  (keys: path, size, chunk, file_offset, buf_offset, seed, odirect,
                  register_buf, mem=device|managed|host, create, truncate, fsync, verify,
                  allow_short: an early EOF ends the op without an error)
  posix_write     host pattern write (buffered + fsync + fadvise DONTNEED)
  posix_verify    host buffered read + compare with the pattern
  hold            write `pid_file` and sleep `seconds` (for ais-stats attach)
Each op records bytes moved, wall time, the first error (hipFile code / errno) and the
fastpath / fallback counter deltas. Errors never abort the worker unless `fatal` is set.
"""

import os
import time

from _common import hf, hip, init, kernels, open_flags, pattern, workerlib


def _chunks(size, chunk):
    off = 0
    while off < size:
        n = min(chunk, size - off)
        yield off, n
        off += n


def _io(op, kind):  # noqa: C901
    size = int(op["size"])
    chunk = int(op.get("chunk") or size)
    foff = int(op.get("file_offset", 0))
    boff = int(op.get("buf_offset", 0))
    seed = op.get("seed")
    write = kind == "write"
    flags = open_flags(
        write=write,
        odirect=op.get("odirect", True),
        create=op.get("create", write),
        truncate=op.get("truncate", False),
    )
    res = {"bytes": 0, "error": None}
    fd = os.open(op["path"], flags, 0o644)
    fh = None
    try:
        e, fh = hf.handle_register_raw(fd)
        if e.err:
            fh = None
            res["error"] = {
                "where": "hipFileHandleRegister",
                "err": e.err,
                "name": hf.err_name(e.err),
            }
            return res
        buf = hf.DeviceBuffer(boff + chunk, register=op.get("register_buf", True), kind=op.get("mem", "device"))
        try:
            t0 = time.perf_counter()
            for off, n in _chunks(size, chunk):
                if write and seed is not None:
                    kernels.fill(buf.ptr + boff, n, foff + off, seed)
                    hip.synchronize()
                raw = hf.write_raw if write else hf.read_raw
                done = 0
                while done < n:
                    ret, err = raw(fh, buf.ptr, n - done, foff + off + done, boff + done)
                    if ret < 0:
                        code = -ret if ret != -1 else -1
                        res["error"] = {
                            "where": "hipFileWrite" if write else "hipFileRead",
                            "ret": ret,
                            "err": code,
                            "name": hf.err_name(code) if code != -1 else "errno",
                            "errno": err,
                            "at": foff + off + done,
                        }
                        break
                    if ret == 0:
                        res["short_at"] = foff + off + done
                        if not op.get("allow_short"):
                            res["error"] = {
                                "where": "hipFileWrite" if write else "hipFileRead",
                                "ret": 0,
                                "err": None,
                                "name": "short_transfer",
                                "errno": 0,
                                "at": foff + off + done,
                                "missing": n - done,
                            }
                        break
                    done += ret
                res["bytes"] += done
                if not write and seed is not None and op.get("verify", True) and done:
                    bad, first = kernels.verify(buf.ptr + boff, done, foff + off, seed)
                    if bad:
                        res["mismatches"] = res.get("mismatches", 0) + bad
                        res.setdefault("first_bad", foff + off + first)
                if res["error"] or done < n:
                    break
            res["wall_s"] = time.perf_counter() - t0
            if write and op.get("fsync", True):
                os.fsync(fd)
        finally:
            buf.close()
    finally:
        # hipFile keys registrations by fd number, so a leaked one blocks the next open.
        if fh:
            hf.handle_deregister(fh)
        os.close(fd)
    if res.get("wall_s"):
        res["gbps"] = res["bytes"] / res["wall_s"] / 1e9
    return res


def main(p):
    init(p.get("device", 0), p.get("open_driver", True))
    results = []
    for op in p["ops"]:
        kind = op["op"]
        before = hf.path_summary()
        t0 = time.perf_counter()
        try:
            if kind in ("read", "write"):
                r = _io(op, kind)
            elif kind == "posix_write":
                pattern.write_pattern_file(op["path"], int(op["size"]), op["seed"], int(op.get("file_offset", 0)))
                r = {"bytes": int(op["size"])}
            elif kind == "posix_verify":
                bad, first = pattern.verify_file(op["path"], int(op["size"]), op["seed"], int(op.get("file_offset", 0)))
                r = {"mismatches": bad, "first_bad": first}
            elif kind == "hold":
                with open(op["pid_file"], "w") as f:
                    f.write(str(os.getpid()))
                time.sleep(float(op.get("seconds", 5)))
                r = {}
            else:
                raise ValueError(f"unknown op {kind}")
        except Exception as e:
            if op.get("fatal"):
                raise
            r = {"error": {"where": kind, "exception": f"{type(e).__name__}: {e}"}}
        r["op"] = kind
        r["elapsed_s"] = time.perf_counter() - t0
        r["path_delta"] = workerlib.stats_delta(before, hf.path_summary())
        results.append(r)
    return {"ops": results, "l1": hf.l1_dict(), "pid": os.getpid()}


if __name__ == "__main__":
    workerlib.run(main)
