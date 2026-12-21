# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""hipFile batch I/O (HF-AB-06 .. HF-AB-09).

params = {"device": 0, "op": <name>, ...}; ops:
  window   keep `capacity` requests in flight over a file, refilling one slot per completion
           event, for a read phase and then a write phase (as batch-roundtrip does); the same
           requests through hipFileRead on one thread are the baseline
  limits   argument and capacity handling of SetUp / Submit / GetStatus / Cancel / Destroy,
           and whether a rejected submit leaves the batch and the file untouched
  mixed    one batch interleaving reads and writes over several files with 64-bit cookies and
           a short read at end of file, polled with min_nr and a timeout
  cancel   pending vs running requests under hipFileBatchIOCancel, GetStatus timeouts, reuse
           after cancel and destroy with requests in flight; run under the fault shim's delay
           so that requests stay running and the thread pool's queue fills up
  request  one read and one write in a two-request batch, judged on the events and the
           data (HF-AB-10, HF-AB-11)
  handle_probe
           one Submit / GetStatus / Cancel / Destroy call on a destroyed or a NULL batch
           handle; one call per process, so a crash or a hang is the result of that probe
  idle_status
           GetStatus with min_nr 1 and a NULL timeout on an idle batch, in its own process,
           so a call that blocks never overlaps a destroy
"""

from collections import Counter
import ctypes
import itertools
import os
import time

from hftest import hip, hipfile as hf, kernels, workerlib

KiB, MiB = 1 << 10, 1 << 20
COOKIE_TAG = 0xFEED << 48
CANARY = 0xA5


def setup(capacity):
    h = ctypes.c_void_p()
    e = hf.lib.hipFileBatchIOSetUp(ctypes.byref(h), capacity)
    return e.err, h.value


def make(reqs):
    """hipFileIOParams_t array; each req: opcode, fh, ptr, buf_off, file_off, size, cookie."""
    arr = (hf.IOParams * len(reqs))()
    for i, r in enumerate(reqs):
        p = arr[i]
        p.mode = r.get("mode", 1)
        p.u.batch.devPtr_base = r["ptr"]
        p.u.batch.devPtr_offset = r["buf_off"]
        p.u.batch.file_offset = r["file_off"]
        p.u.batch.size = r["size"]
        p.fh = r["fh"]
        p.opcode = r["opcode"]
        p.cookie = r["cookie"]
    return arr


_submitted = []


def submit(h, arr, n=None, flags=0):
    # hipfile.h does not say that Submit copies the requests, so the array outlives them
    _submitted.append(arr)
    return hf.lib.hipFileBatchIOSubmit(h, len(arr) if n is None else n, arr, flags).err


def cancel(h):
    return hf.lib.hipFileBatchIOCancel(h).err


def status(h, min_nr, nr, timeout=None, events=True):
    """(err, [(cookie, status, ret)], seconds); timeout: seconds, (sec, nsec) or None."""
    ev = (hf.IOEvents * max(nr, 1))() if events else None
    n = ctypes.c_uint(nr)
    ts = None
    if isinstance(timeout, tuple):
        ts = hf.Timespec(*timeout)
    elif timeout is not None:
        ts = hf.Timespec(int(timeout), min(round((timeout % 1) * 1e9), 999_999_999))
    t0 = time.perf_counter()
    e = hf.lib.hipFileBatchIOGetStatus(h, min_nr, ctypes.byref(n), ev, ctypes.byref(ts) if ts is not None else None)
    elapsed = time.perf_counter() - t0
    out = []
    if events and not e.err:
        out = [(ev[i].cookie or 0, ev[i].status, ctypes.c_ssize_t(ev[i].ret).value) for i in range(n.value)]
    return e.err, out, elapsed


def names(evs):
    return dict(Counter(hf.STATUS.get(s, str(s)) for _, s, _ in evs))


def _verify(ptr, n, foff, seed):
    bad, first = kernels.verify(ptr, n, foff, seed)
    return {"mismatches": bad, "first_bad": foff + first} if bad else None


def _open(path, write=False, truncate=False):
    flags = (os.O_RDWR | os.O_CREAT if write else os.O_RDONLY) | os.O_DIRECT
    flags |= os.O_TRUNC if truncate else 0
    fd = os.open(path, flags, 0o600)
    try:
        return fd, hf.handle_register(fd)
    except Exception:
        os.close(fd)
        raise


def _close(fd, fh):
    hf.handle_deregister(fh)
    os.close(fd)


# --------------------------------------------------------------------------- HF-AB-06


def op_window(p):  # noqa: C901
    size, q, cap, seed = p["size"], p["request"], p["capacity"], p["seed"]
    n = -(-size // q)
    out = {"requests": n, "capacity": cap, "request": q, "size": size}
    buf = hf.DeviceBuffer(n * q, register=True)
    try:
        kernels.fill_const(buf.ptr, n * q, 0)
        hip.synchronize()
        for phase in ("read", "write"):
            read = phase == "read"
            path = p["read_path"] if read else p["write_path"]
            fd, fh = _open(path, write=not read, truncate=not read)
            opcode = hf.BatchRead if read else hf.BatchWrite
            err, h = setup(cap)
            if err:
                _close(fd, fh)
                out[phase] = {"setup_err": err}
                continue

            def req(i, opcode=opcode, fh=fh):
                return {
                    "opcode": opcode,
                    "fh": fh,
                    "ptr": buf.ptr,
                    "buf_off": i * q,
                    "file_off": i * q,
                    "size": q,
                    "cookie": i + 1,
                }

            def expected(i, read=read):
                return min(q, size - i * q) if read else q

            inflight, done, problems, fatal = set(), set(), [], None
            hist, max_in, late, highest, calls, idle = Counter(), 0, 0, 0, 0, 0
            t0 = time.perf_counter()
            first = [req(i) for i in range(min(cap, n))]
            nxt = len(first)
            e = submit(h, make(first))
            if e:
                fatal = {"where": "hipFileBatchIOSubmit", "err": e}
            else:
                inflight |= {r["cookie"] for r in first}
            while len(done) < n and not fatal:
                max_in = max(max_in, len(inflight))
                err, evs, _ = status(h, 1, cap, timeout=10.0)
                calls += 1
                if err:
                    fatal = {"where": "hipFileBatchIOGetStatus", "err": err}
                    break
                if not evs:
                    idle += 1
                    if idle >= 3:
                        fatal = {"where": "no events for 30 s", "in_flight": len(inflight)}
                    continue
                idle = 0
                hist[len(evs)] += 1
                refill = []
                for ck, st, ret in evs:
                    if ck not in inflight:
                        problems.append({"unexpected_cookie": ck, "duplicate": ck in done})
                        continue
                    inflight.discard(ck)
                    done.add(ck)
                    late += ck < highest
                    highest = max(highest, ck)
                    if st != hf.StatusComplete or ret != expected(ck - 1):
                        problems.append(
                            {
                                "cookie": ck,
                                "status": hf.STATUS.get(st, st),
                                "ret": ret,
                                "expected": expected(ck - 1),
                            }
                        )
                    if nxt < n:
                        refill.append(req(nxt))
                        nxt += 1
                if refill:
                    e = submit(h, make(refill))
                    if e:
                        fatal = {"where": "hipFileBatchIOSubmit (refill)", "err": e}
                        break
                    inflight |= {r["cookie"] for r in refill}
            wall = time.perf_counter() - t0
            hf.lib.hipFileBatchIODestroy(h)
            if not read:
                os.ftruncate(fd, size)
                os.fsync(fd)
            _close(fd, fh)
            res = {
                "completed": len(done),
                "wall_s": wall,
                "gbps": size / wall / 1e9 if wall else None,
                "get_status_calls": calls,
                "events_per_call": dict(sorted(hist.items())),
                "max_in_flight": max_in,
                "completed_out_of_order": late,
                "fatal": fatal,
                "problems": problems[:20],
                "problem_count": len(problems),
            }
            if read:
                res["mismatch"] = _verify(buf.ptr, size, 0, seed)
            out[phase] = res
        fd, fh = _open(p["read_path"])
        try:
            t0 = time.perf_counter()
            short = 0
            for i in range(n):
                ret, _ = hf.read_raw(fh, buf.ptr, q, i * q, i * q)
                short += ret != min(q, size - i * q)
            wall = time.perf_counter() - t0
            out["sync_baseline"] = {
                "wall_s": wall,
                "gbps": size / wall / 1e9,
                "wrong_returns": short,
            }
        finally:
            _close(fd, fh)
    finally:
        buf.close()
    return out


# --------------------------------------------------------------------------- HF-AB-07


def _changed_outside(allocs, tgt, size):
    """Bytes of the (ptr, length) allocations outside [tgt, tgt + size) that are not CANARY."""
    changed = 0
    for a, n in allocs:
        before = (a, min(a + n, max(a, tgt)))
        after = (max(a, min(a + n, tgt + size)), a + n)
        for lo, hi in (before, after):
            if hi > lo:
                changed += kernels.count_not_const(lo, hi - lo, CANARY)
    return changed


def _wait_events(h, n, timeout_s=30.0, cap=128):
    got, deadline = [], time.monotonic() + timeout_s
    while len(got) < n and time.monotonic() < deadline:
        err, evs, _ = status(h, 1, cap, timeout=min(5.0, max(deadline - time.monotonic(), 0.01)))
        if err:
            break
        got += evs
    return got


def op_limits(p):
    q, seed, out = 4 * KiB, p["seed"], {}
    out["setup"] = {}
    for cap in (0, 1, 128, 129, 1024, 0xFFFFFFFF):
        err, h = setup(cap)
        out["setup"][str(cap)] = err
        if not err:
            hf.lib.hipFileBatchIODestroy(h)
    fd, fh = _open(p["path"], write=True)
    buf = hf.DeviceBuffer(256 * q, register=True)
    plain = hf.DeviceBuffer(16 * q)
    wseed = seed + 1

    def r(i, opcode=hf.BatchRead, **kw):
        d = {
            "opcode": opcode,
            "fh": fh,
            "ptr": buf.ptr,
            "buf_off": i * q,
            "file_off": i * q,
            "size": q,
            "cookie": COOKIE_TAG | (i + 1),
        }
        d.update(kw)
        return d

    try:
        kernels.fill(buf.ptr, 256 * q, 0, wseed)
        hip.synchronize()
        # capacity
        err, h = setup(4)
        full = {"submit_5_writes_into_4": submit(h, make([r(i, hf.BatchWrite) for i in range(5)]))}
        time.sleep(0.3)
        full["submit_4"] = submit(h, make([r(i) for i in range(4)]))
        full["submit_1_more_while_full"] = submit(h, make([r(4)]))
        time.sleep(0.5)
        full["submit_1_after_completion_before_reaping"] = submit(h, make([r(5)]))
        got = _wait_events(h, 4, cap=4)
        full["reaped"] = len(got)
        full["submit_1_after_reaping"] = submit(h, make([r(6)]))
        full["reaped_last"] = len(_wait_events(h, 1, cap=4))
        hf.lib.hipFileBatchIODestroy(h)
        err, h = setup(128)
        full["submit_128_in_one_call"] = submit(h, make([r(i) for i in range(128)]))
        full["submit_129th"] = submit(h, make([r(128)]))
        got = _wait_events(h, 128)
        full["reaped_128"] = len(got)
        full["statuses_128"] = names(got)
        hf.lib.hipFileBatchIODestroy(h)
        out["capacity"] = full
        # one invalid entry rejects the whole submission
        err, h = setup(8)
        mixed = [r(10, hf.BatchWrite), r(11, hf.BatchWrite), r(12, 7), r(13, hf.BatchWrite)]
        atom = {"submit_with_bad_opcode_entry": submit(h, make(mixed))}
        time.sleep(0.3)
        atom["events_after_rejected_submit"] = len(status(h, 0, 8, timeout=0.0)[1])
        atom["submit_8_after"] = submit(h, make([r(20 + i) for i in range(8)]))
        atom["reaped_8"] = len(_wait_events(h, 8, cap=8))
        out["atomic"] = atom
        # invalid parameters, one per submission
        bad = {}
        cases = {
            "mode_0": r(30, mode=0),
            "opcode_2": r(30, opcode=2),
            "opcode_minus_1": r(30, opcode=-1),
            "negative_file_offset": r(30, file_off=-q),
            "negative_buffer_offset": r(30, buf_off=-q),
            "buffer_offset_at_end": r(30, buf_off=256 * q),
            "size_past_buffer_end": r(30, buf_off=255 * q, size=2 * q),
            "interior_buffer_pointer": r(30, ptr=buf.ptr + q, buf_off=0),
            "unregistered_device_buffer": r(0, ptr=plain.ptr, buf_off=0),
            "zero_size": r(31, size=0),
        }
        allocs = ((buf.ptr, 256 * q), (plain.ptr, 16 * q))
        for name, req in cases.items():
            for a, n in allocs:
                kernels.fill_const(a, n, CANARY)
            hip.synchronize()
            e = submit(h, make([req]))
            entry = {"err": e}
            if not e:
                evs = _wait_events(h, 1, timeout_s=10, cap=8)
                entry["events"] = [(hf.STATUS.get(s, s), ret) for _, s, ret in evs]
                # where the bytes of an accepted read landed
                tgt, size = req["ptr"] + req["buf_off"], req["size"]
                entry["landing"] = {
                    "target_mismatch": _verify(tgt, size, req["file_off"], seed) if size else None,
                    "bytes_changed_outside_target": _changed_outside(allocs, tgt, size),
                }
            bad[name] = entry
        bad["nr_0"] = {"err": submit(h, make([r(30)]), n=0)}
        bad["null_params"] = {"err": hf.lib.hipFileBatchIOSubmit(h, 1, None, 0).err}
        bad["flags_1"] = {"err": submit(h, make([r(32)]), flags=1)}
        if not bad["flags_1"]["err"]:
            _wait_events(h, 1, cap=8)
        sfd, sfh = _open(p["path"])
        hf.handle_deregister(sfh)
        bad["deregistered_file_handle"] = {"err": submit(h, make([r(33, fh=sfh)]))}
        os.close(sfd)
        out["invalid_params"] = bad
        # GetStatus arguments
        st = {
            "nr_0": status(h, 0, 0)[0],
            "min_nr_above_nr": status(h, 5, 4, timeout=0.0)[0],
            "min_nr_above_capacity": status(h, 9, 16, timeout=0.0)[0],
            "null_events": status(h, 0, 8, timeout=0.0, events=False)[0],
            "tv_nsec_1e9": status(h, 0, 8, timeout=(0, 1_000_000_000))[0],
            "tv_nsec_negative": status(h, 0, 8, timeout=(0, -1))[0],
            "tv_sec_negative": status(h, 0, 8, timeout=(-1, 0))[0],
        }
        st["cancel_idle"] = cancel(h)
        out["get_status"] = st
        hf.lib.hipFileBatchIODestroy(h)
        os.fsync(fd)
    finally:
        plain.close()
        buf.close()
        _close(fd, fh)
    return out


# --------------------------------------------------------------------------- HF-AB-08


def op_mixed(p):  # noqa: C901
    files, n = p["files"], p.get("requests", 127)
    sizes = [4 * KiB, 64 * KiB, MiB, 128 * KiB, 8 * KiB, 512 * KiB, 16 * KiB, 256 * KiB]
    unaligned = p.get("unaligned", False)
    F = len(files)  # noqa: N806
    opened = [_open(f["path"], write=True) for f in files]
    plan, rcur, wcur, bcur = [], [0] * F, [], [0] * F
    for f in files:
        wcur.append(f["size"] // 2)
    for i in range(n):
        f = i % F
        write = (i // F) % 2 == 1
        size = sizes[(i // F) % len(sizes)]
        off = wcur[f] if write else rcur[f]
        if unaligned and i % 5 == 3:
            size += 123
            off += 77
        plan.append(
            {
                "i": i,
                "file": f,
                "write": write,
                "file_off": off,
                "size": size,
                "buf_off": bcur[f],
                "cookie": COOKIE_TAG | (i << 16) | f,
                "expected": size,
            }
        )
        if write:
            wcur[f] = -(-(off + size) // (4 * KiB)) * 4 * KiB
        else:
            rcur[f] = -(-(off + size) // (4 * KiB)) * 4 * KiB
        bcur[f] += -(-size // (4 * KiB)) * 4 * KiB
    plan.append(
        {
            "i": n,
            "file": 0,
            "write": False,
            "file_off": files[0]["size"] - 8 * KiB,
            "size": 64 * KiB,
            "buf_off": bcur[0],
            "cookie": COOKIE_TAG | (n << 16),
            "expected": 8 * KiB,
        }
    )
    bcur[0] += 64 * KiB
    for f in range(F):
        limit = files[f]["size"] - MiB
        if wcur[f] > limit or rcur[f] > files[f]["size"] // 2:
            raise ValueError(f"file {f} is too small for the request plan")
    bufs = [hf.DeviceBuffer(max(bcur[f], 4 * KiB), register=True) for f in range(F)]
    out = {"requests": len(plan), "files": F, "unaligned": unaligned}
    try:
        for b in bufs:
            kernels.fill_const(b.ptr, b.size, 0)
        for r in plan:
            if r["write"]:
                seed = files[r["file"]]["seed"] + 1000
                kernels.fill(bufs[r["file"]].ptr + r["buf_off"], r["size"], r["file_off"], seed)
        hip.synchronize()
        err, h = setup(hf.MAX_BATCH)

        def to_req(r):
            _fd, fh = opened[r["file"]]
            return {
                "opcode": hf.BatchWrite if r["write"] else hf.BatchRead,
                "fh": fh,
                "ptr": bufs[r["file"]].ptr,
                "buf_off": r["buf_off"],
                "file_off": r["file_off"],
                "size": r["size"],
                "cookie": r["cookie"],
            }

        by_cookie = {r["cookie"]: r for r in plan}
        cuts = [0, 50, 100, len(plan)]
        out["submits"] = [submit(h, make([to_req(r) for r in plan[a:b]])) for a, b in itertools.pairwise(cuts)]
        min_nr, tmo = p.get("min_nr", 8), p.get("poll_timeout_s", 0.02)
        polls, events, deadline = [], [], time.monotonic() + 120
        while len(events) < len(plan) and time.monotonic() < deadline:
            left = len(plan) - len(events)
            want = min(min_nr, left)
            err, evs, el = status(h, want, hf.MAX_BATCH, timeout=tmo)
            polls.append({"err": err, "min_nr": want, "events": len(evs), "s": round(el, 4)})
            if err:
                break
            events += evs
        hf.lib.hipFileBatchIODestroy(h)
        seen, problems = Counter(), []
        for ck, st, ret in events:
            seen[ck] += 1
            r = by_cookie.get(ck)
            if r is None:
                problems.append({"unknown_cookie": hex(ck)})
                continue
            if st != hf.StatusComplete or ret != r["expected"]:
                problems.append(
                    {
                        "cookie": hex(ck),
                        "write": r["write"],
                        "file": r["file"],
                        "file_off": r["file_off"],
                        "size": r["size"],
                        "status": hf.STATUS.get(st, st),
                        "ret": ret,
                        "expected": r["expected"],
                    }
                )
                continue
            if not r["write"]:
                v = _verify(bufs[r["file"]].ptr + r["buf_off"], ret, r["file_off"], files[r["file"]]["seed"])
                if v:
                    problems.append(dict(cookie=hex(ck), file=r["file"], file_off=r["file_off"], **v))
        dup = [hex(c) for c, k in seen.items() if k > 1]
        missing = [hex(r["cookie"]) for r in plan if r["cookie"] not in seen]
        short_polls = [x for x in polls if x["events"] < x["min_nr"]]
        out.update(
            {
                "events": len(events),
                "duplicates": dup,
                "missing": missing[:20],
                "missing_count": len(missing),
                "problems": problems[:30],
                "problem_count": len(problems),
                "polls": len(polls),
                "poll_timeouts": len(short_polls),
                "max_poll_s": max((x["s"] for x in polls), default=0),
                "short_poll_max_s": max((x["s"] for x in short_polls), default=0),
                "poll_errors": [x for x in polls if x["err"]],
                "statuses": names(events),
                "writes": [
                    {"file": r["file"], "file_off": r["file_off"], "size": r["size"]} for r in plan if r["write"]
                ],
            }
        )
        for fd, _ in opened:
            os.fsync(fd)
    finally:
        for b in bufs:
            b.close()
        for fd, fh in opened:
            _close(fd, fh)
    return out


# --------------------------------------------------------------------------- HF-AB-09


def op_cancel(p):
    q, seed, delay = 4 * KiB, p["seed"], p["delay_s"]
    ncpu = os.cpu_count() or 1
    nblock = -(-ncpu // hf.MAX_BATCH)
    regions = (nblock + 3) * hf.MAX_BATCH
    out = {"cpus": ncpu, "blocking_batches": nblock, "delay_s": delay}
    fd, fh = _open(p["path"])
    buf = hf.DeviceBuffer(regions * q, register=True)
    blocks, victim = [], None

    def reads(base, count):
        return make(
            [
                {
                    "opcode": hf.BatchRead,
                    "fh": fh,
                    "ptr": buf.ptr,
                    "buf_off": (base + i) * q,
                    "file_off": (base + i) * q,
                    "size": q,
                    "cookie": base + i + 1,
                }
                for i in range(count)
            ]
        )

    def check(evs):
        wrong = 0
        for ck, st, ret in evs:
            if st == hf.StatusComplete and (ret != q or _verify(buf.ptr + (ck - 1) * q, q, (ck - 1) * q, seed)):
                wrong += 1
        return wrong

    try:
        kernels.fill_const(buf.ptr, buf.size, 0)
        hip.synchronize()
        t_start = time.perf_counter()
        errs = []
        for b in range(nblock):
            err, h = setup(hf.MAX_BATCH)
            blocks.append(h)
            errs.append(err or submit(h, reads(b * hf.MAX_BATCH, hf.MAX_BATCH)))
        out["blocking_submit_errors"] = errs
        time.sleep(p.get("ramp_s", 0.5))
        err, victim = setup(hf.MAX_BATCH)
        vsub = submit(victim, reads(nblock * hf.MAX_BATCH, hf.MAX_BATCH))
        t = time.perf_counter()
        verr = cancel(victim)
        cancel_s = time.perf_counter() - t
        # canceled requests are reported at once; a request that was already running finishes
        err, vevs, el = status(victim, 1, hf.MAX_BATCH, timeout=2.0)
        first = {"err": err, "events": len(vevs), "statuses": names(vevs), "elapsed_s": el}
        first["since_start_s"] = time.perf_counter() - t_start
        # the blocking requests are still running here
        err, evs, el = status(blocks[0], 16, hf.MAX_BATCH, timeout=0.2)
        out["timeout_poll"] = {
            "err": err,
            "events": len(evs),
            "elapsed_s": el,
            "min_nr": 16,
            "timeout_s": 0.2,
        }
        early = evs
        err, evs, el = status(blocks[0], 1, hf.MAX_BATCH, timeout=0.0)
        out["zero_timeout_poll"] = {"err": err, "events": len(evs), "elapsed_s": el}
        early += evs
        out["cancel_running_batch_err"] = cancel(blocks[-1])
        late = _wait_events(victim, hf.MAX_BATCH - len(vevs), timeout_s=3 * delay + 30)
        vevs += late
        out["victim"] = {
            "submit_err": vsub,
            "cancel_err": verr,
            "cancel_s": cancel_s,
            "first_poll": first,
            "events": len(vevs),
            "unique_cookies": len({ck for ck, _, _ in vevs}),
            "statuses": names(vevs),
            "late_statuses": names(late),
            "canceled_rets": dict(Counter(ret for _, s, ret in vevs if s == hf.StatusCanceled)),
            "wrong_data": check(vevs),
        }
        out["blocking"] = []
        for b, h in enumerate(blocks):
            got = (early if b == 0 else []) + _wait_events(
                h, hf.MAX_BATCH - (len(early) if b == 0 else 0), timeout_s=3 * delay + 60
            )
            out["blocking"].append(
                {
                    "batch": b,
                    "cancel_requested": b == nblock - 1,
                    "events": len(got),
                    "unique_cookies": len({ck for ck, _, _ in got}),
                    "statuses": names(got),
                    "wrong_data": check(got),
                }
            )
        out["blocking_done_s"] = time.perf_counter() - t_start
        out["victim_stray_events"] = len(status(victim, 0, hf.MAX_BATCH, timeout=0.0)[1])
        base = (nblock + 1) * hf.MAX_BATCH
        rsub = submit(victim, reads(base, 16))
        got = _wait_events(victim, 16, timeout_s=3 * delay + 30)
        out["reuse_after_cancel"] = {
            "submit_err": rsub,
            "events": len(got),
            "foreign_cookies": sum(not base < ck <= base + 16 for ck, _, _ in got),
            "statuses": names(got),
            "wrong_data": check(got),
        }
        err, h2 = setup(16)
        dsub = submit(h2, reads((nblock + 2) * hf.MAX_BATCH, 16))
        time.sleep(0.3)
        t = time.perf_counter()
        hf.lib.hipFileBatchIODestroy(h2)
        out["destroy_in_flight"] = {
            "submit_err": dsub,
            "destroy_s": time.perf_counter() - t,
            "status_after": status(h2, 0, 16, timeout=0.0)[0],
            "cancel_after": cancel(h2),
            "submit_after": submit(h2, reads(0, 1)),
        }
    finally:
        for h in blocks + ([victim] if victim else []):
            hf.lib.hipFileBatchIODestroy(h)
        buf.close()
        _close(fd, fh)
    return out


# --------------------------------------------------------------------------- HF-AB-10 / 11


def op_request(p):
    """One read and one write of `size` bytes at `file_offset` (buffer offset `buf_offset`) in a
    two-request batch: the status and byte count of each event, whether the data read matches
    the pattern and whether a read that moved nothing left the destination buffer untouched.
    The test checks the file written."""
    size, foff, boff = p["size"], p["file_offset"], p.get("buf_offset", 0)
    span = -(-(boff + size) // (4 * KiB)) * 4 * KiB
    out = {"kind": "batch", "size": size, "file_offset": foff, "buf_offset": boff}
    rfd, rfh = _open(p["read_path"])
    wfd, wfh = _open(p["write_path"], write=True)
    a = hf.DeviceBuffer(span, register=True)
    b = hf.DeviceBuffer(span, register=True)
    h = None
    try:
        kernels.fill_const(a.ptr, a.size, CANARY)
        kernels.fill(b.ptr + boff, size, foff, p["write_seed"])
        hip.synchronize()
        out["setup"], h = setup(4)
        reqs = [
            dict(
                opcode=hf.BatchRead,
                fh=rfh,
                ptr=a.ptr,
                buf_off=boff,
                file_off=foff,
                size=size,
                cookie=COOKIE_TAG | 1,
            ),
            dict(
                opcode=hf.BatchWrite,
                fh=wfh,
                ptr=b.ptr,
                buf_off=boff,
                file_off=foff,
                size=size,
                cookie=COOKIE_TAG | 2,
            ),
        ]
        arr = make(reqs)
        out["submit"] = submit(h, arr) if h else None
        events = _wait_events(h, 2, timeout_s=60.0) if h and not out["submit"] else []
        by = {cookie & 0xFFFF: (st, ret) for cookie, st, ret in events}
        for name, key in (("read", 1), ("write", 2)):
            st, ret = by.get(key, (None, None))
            out[name] = {
                "claimed": st == hf.StatusComplete and ret == size,
                "status": hf.STATUS.get(st, st),
                "ret": ret,
            }
        out["read"]["mismatch"] = _verify(a.ptr + boff, size, foff, p["read_seed"])
        out["read"]["not_canary"] = kernels.count_not_const(a.ptr, a.size, CANARY)
        os.fsync(wfd)
    finally:
        if h:
            hf.lib.hipFileBatchIODestroy(h)
        a.close()
        b.close()
        _close(rfd, rfh)
        _close(wfd, wfh)
    return out


# --------------------------------------------------------------------------- handle probes


def op_handle_probe(p):
    """One call on a destroyed or a NULL batch handle. The test runs every call in its own
    process, so a crash or a hang is the result of that probe and the other results are kept."""
    q, call, h = 4 * KiB, p["call"], None
    if p["handle"] == "destroyed":
        err, h = setup(4)
        if err:
            return {"setup_err": err}
        hf.lib.hipFileBatchIODestroy(h)
    if call == "destroy":
        # Destroy returns nothing: the probe's result is that this process is still alive
        hf.lib.hipFileBatchIODestroy(h)
        return {}
    if call == "cancel":
        return {"err": cancel(h)}
    if call == "get_status":
        return {"err": status(h, 0, 4, timeout=0.0)[0]}
    fd, fh = _open(p["path"])
    buf = hf.DeviceBuffer(q, register=True)
    try:
        req = {
            "opcode": hf.BatchRead,
            "fh": fh,
            "ptr": buf.ptr,
            "buf_off": 0,
            "file_off": 0,
            "size": q,
            "cookie": COOKIE_TAG | 1,
        }
        err = submit(h, make([req]))
        if not err:
            # accepted against the expectation: let the read finish before the buffer goes away
            _wait_events(h, 1, timeout_s=10, cap=4)
        return {"err": err}
    finally:
        buf.close()
        _close(fd, fh)


def op_idle_status(p):
    """GetStatus(min_nr=1, timeout=NULL) on an idle batch, called on the main thread. The batch
    tutorial says the call blocks until min_nr events are available; when it does, the test ends
    this process, so nothing is left waiting on a batch that is being destroyed."""
    capacity = p.get("capacity", 8)
    err, h = setup(capacity)
    if err:
        return {"setup_err": err}
    err, evs, elapsed = status(h, 1, capacity, timeout=None)
    hf.lib.hipFileBatchIODestroy(h)
    return {"err": err, "events": len(evs), "elapsed_s": elapsed}


OPS = {
    "window": op_window,
    "limits": op_limits,
    "mixed": op_mixed,
    "cancel": op_cancel,
    "request": op_request,
    "handle_probe": op_handle_probe,
    "idle_status": op_idle_status,
}


def main(p):
    hip.init()
    hip.set_device(p.get("device", 0))
    hf.driver_open()
    before = hf.path_summary()
    res = OPS[p["op"]](p)
    res["path_delta"] = workerlib.stats_delta(before, hf.path_summary())
    res["pid"] = os.getpid()
    return res


if __name__ == "__main__":
    workerlib.run(main)
