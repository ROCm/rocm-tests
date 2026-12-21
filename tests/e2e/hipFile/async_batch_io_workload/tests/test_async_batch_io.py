# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""hipFile Async and Batch Workloads (HF-AB-01 .. HF-AB-11).

The async scenarios queue ``hipFileReadAsync`` / ``hipFileWriteAsync`` on HIP streams (the NULL,
legacy and per-thread default streams, created streams, registered streams) behind and in front
of GPU kernels; the batch scenarios drive ``hipFileBatchIO*`` with sliding windows, mixed
multi-file batches, invalid arguments and cancellation. The shipped async and batch examples
run in default, strict (``HIPFILE_ALLOW_COMPAT_MODE=false``) and forced compat mode.

Every read is verified on the GPU and every write by reading the file back on the host; the
LD_PRELOAD shim (``hftest.fault``) counts the fastpath calls, and its delay mode holds every
fastpath call for a fixed time so that concurrency and cancellation can be measured.

Regressions (test fails):

- wrong data, a transfer that should succeed failing, a crash, or bytes outside the target
  region changing in the file or in device memory;
- stream ordering broken (an async request running before the work queued ahead of it, or
  work queued behind it not seeing its data);
- a FIXED stream-registration flag not pinning its parameter at submission, or an unpinned
  parameter not being read at execution time (async tutorial);
- an async call blocking the calling thread or unrelated HIP calls for a large part of the GPU
  work queued behind it (the async API reference promises non-blocking requests);
- a batch limit (capacity 1..128, BatchFull, argument validation) not enforced, a rejected
  submission changing the file, cancel losing or duplicating events, a canceled request
  still moving data, or GetStatus ignoring its timeout;
- library state that outlives the last ``hipFileDriverClose``, or a hipFile failure leaving a
  stale HIP error behind for the application's next ``hipGetLastError``;
- a fastpath failure with ENODEV or EREMOTEIO not retried on the fallback, any other errno
  retried or reported as success, or a request the fastpath cannot take (unaligned) succeeding
  in strict mode, for sync, async and batch requests (HF-AB-10, HF-AB-11);
- behaviour that contradicts the hipFile documentation or the examples shipped with it.

The serialized async fastpath (HF-AB-04) is a known issue and gaps between a scenario and
what hipFile documents are findings, as are timing and memory observations. A test whose only
problem is a product defect that already has a ticket is reported as xfailed, with the defect description.

Ported from:   private source withheld
Upstream ref:  private source withheld; approval recorded
Ported on:     2026-12-14
OSS license:   not applicable (no third-party code is included or fetched)

Validates:
    1. Async requests on the NULL, legacy, per-thread, created and registered streams keep stream
       order, complete with the right data and do not block the caller.
    2. The batch API enforces its limits, rejects invalid arguments without side effects, and
       cancels and times out as documented.
    3. The shipped async and batch examples pass in default, strict and forced compat mode.
    4. A fastpath failure is retried on the fallback only for ENODEV and EREMOTEIO, and a request
       the fastpath cannot take fails in strict mode, for sync, async and batch requests.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/hipFile/:
    hw.gpu, layer.runtime, ci.weekly, e2e.stack, os.linux

Explicit markers:
    runtime.fast
    ci.nightly on the p1 tests; the p2 and p3 tests keep the ci.weekly of the profile
"""

import contextlib
import errno
import json
import os
import shutil
import signal
import statistics
import time

import pytest

try:
    from hftest import examples, fault, hip, hipfile as hf, pattern, runner, storage
    from hftest.plugin import sudo_ok
except (ImportError, OSError, RuntimeError, AttributeError) as exc:
    _HARNESS_ERROR = f"hipFile harness unavailable on this host: {exc}"
else:
    _HARNESS_ERROR = ""

pytestmark = [pytest.mark.skipif(bool(_HARNESS_ERROR), reason=_HARNESS_ERROR)]

KiB, MiB, GiB = 1 << 10, 1 << 20, 1 << 30
SRC_SEED = 21
MODES = ("auto", "fastpath_strict", "compat")
STRICT = pytest.param("fastpath_strict", marks=pytest.mark.needs_fastpath)
BATCH_FULL, INVALID = "BatchFull", "InvalidValue"
NULL_DOC = (
    "the async API reference documents the stream argument of hipFileReadAsync / "
    'hipFileWriteAsync as "The stream used for async I/O requests. If NULL, this request will '
    'be synchronous"'
)
CONCURRENT_DOC = (
    "the async multi-stream tutorial says the example's streams 'run concurrently', that reads "
    "on separate streams 'can run concurrently' and that 'Increasing NUM_STREAMS adds more "
    "concurrent slices'"
)
CLOSE_DOC = (
    'hipfile.h: "If a call to hipFileDriverClose() results in the reference count transitioning '
    "from one to zero, the library's state will be destroyed.\""
)


# --------------------------------------------------------------------------- helpers


def _note(name, data):
    path = os.path.join(runner.log_dir(), f"{name}-{time.monotonic_ns()}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=1, default=str)
    return path


def _run(worker, params, mode="auto", env=None, timeout=900, gpu=None):
    """Run an ab_* worker; it must finish cleanly (per-request errors are in the results)."""
    res = runner.run(worker, params, mode=mode, env=env, gpu=gpu, timeout=timeout, expect_ok=False)
    if not res.get("ok") or res.get("returncode"):
        raise runner.WorkerError(
            f"{worker} {params.get('op')} [{mode}] did not finish cleanly (exit "
            f"{res.get('returncode')}): {res.get('error')}\n{res.get('traceback', '')}\n" + runner.tail(res["log"])
        )
    return res


def _src(d, size=256 * MiB, seed=SRC_SEED, name="src.bin"):
    path = os.path.join(d, name)
    pattern.write_pattern_file(path, size, seed)
    return path


def _shim_log(d, name="calls"):
    path = os.path.join(d, f"{name}.jsonl")
    with contextlib.suppress(FileNotFoundError):
        os.unlink(path)
    return path


def _calls(log):
    t = fault.totals(log)
    return t["read_calls"], t["write_calls"]


def _err(e):
    if not e:
        return "no error"
    if isinstance(e, dict):
        return f"{e.get('name') or hf.err_name(e.get('err', 0))} ({e.get('err')})"
    return str(e)


def _name(code):
    return hf.err_name(code) if code else "success"


def _rm(*paths):
    for p in paths:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(p)


def _xfail_known_defect(rec, reason):
    """Report the test as xfailed for a ticketed product defect, recorded as a finding, when the
    test recorded no other regression; a crash, a hang or any other regression still fails it."""
    if not [r for r in rec.data["regressions"] if not r.startswith("KPI")]:
        pytest.xfail(reason)


def _same_file(a, b, size):
    return os.path.exists(b) and os.path.getsize(b) == size and pattern.file_sha256(a) == pattern.file_sha256(b)


def _nonzero(path, off, n):
    with open(path, "rb") as f:
        f.seek(off)
        data = f.read(n)
    return len(data) - data.count(0)


def _example_modes(rec, name, args, size, defines, scratch, modes=MODES):
    """Run one example in each mode; the output must equal the input and the fastpath must be
    used in strict mode and avoided in forced compat mode."""
    rows = []
    for mode in modes:
        log = _shim_log(scratch, f"{name}-{mode}")
        t0 = time.perf_counter()
        r = examples.run(name, args, mode=mode, env=fault.env("off", log=log), defines=defines)
        wall = time.perf_counter() - t0
        reads, writes = _calls(log)
        same = r["ok"] and _same_file(args[0], args[1], size)
        rows.append(
            {
                "example": name,
                "defines": defines,
                "mode": mode,
                "rc": r["rc"],
                "output_matches_input": same,
                "fastpath_reads": reads,
                "fastpath_writes": writes,
                "wall_s": round(wall, 3),
                "stdout": r["stdout"].strip()[-200:],
            }
        )
        what = f"{name} {defines or ''} in {mode} mode".replace("  ", " ")
        if not r["ok"]:
            tail = (r["stdout"] + r["stderr"]).strip()[-300:]
            rec.regression(f"{what} failed (exit {r['rc']}): {tail}")
        elif not same:
            rec.regression(f"{what} passed, but the output file differs from the input")
        if mode == "compat" and reads + writes:
            rec.regression(f"{what} made {reads + writes} fastpath calls")
        if mode == "fastpath_strict" and r["ok"] and not (reads and writes):
            rec.regression(f"{what} passed with {reads} fastpath reads and {writes} writes")
        _rm(args[1])
    return rows


# --------------------------------------------------------------------------- HF-AB-01

ROUNDTRIP = (
    ("roundtrip-async", None),
    ("roundtrip-async", {"RV_SIZE": "268435456UL"}),
    ("roundtrip-async-nonblocking-stream", None),
    ("roundtrip-async-nonblocking-stream", {"RV_SIZE": "268435456UL"}),
)


@pytest.mark.scenario("HF-AB-01")
@pytest.mark.p1
@pytest.mark.needs_fastpath
@pytest.mark.parametrize(("name", "defines"), ROUNDTRIP, ids=[f"{n}-{'256m' if d else '1m'}" for n, d in ROUNDTRIP])
@pytest.mark.ci.nightly
@pytest.mark.runtime.fast
def test_async_roundtrip_example(name, defines, scratch, rec):
    """roundtrip-async (NULL stream) and roundtrip-async-nonblocking-stream at the default
    1 MiB and at 256 MiB, in default, strict and forced compat mode."""
    size = int(defines["RV_SIZE"].rstrip("UL")) if defines else MiB
    a, b = os.path.join(scratch, "in.bin"), os.path.join(scratch, "out.bin")
    rec.info("runs", _example_modes(rec, name, [a, b], size, defines, scratch))


@pytest.mark.scenario("HF-AB-01")
@pytest.mark.p1
@pytest.mark.parametrize("mode", [STRICT, "compat"])
@pytest.mark.parametrize("stream", ["null", "per_thread"])
@pytest.mark.ci.nightly
@pytest.mark.runtime.fast
def test_default_stream_ordering(stream, mode, scratch, rec):
    """Eight writes and eight reads queued on a default stream behind a 300 ms kernel: each
    write sees the fill kernel queued ahead of it, each device copy queued behind a read sees
    its data, and one hipStreamSynchronize completes everything."""
    src, out = _src(scratch), os.path.join(scratch, "out.bin")
    n, c = 8, MiB
    res = _run(
        "ab_async",
        {
            "op": "default_stream",
            "stream": stream,
            "n": n,
            "chunk": c,
            "read_path": src,
            "read_seed": SRC_SEED,
            "write_path": out,
            "write_seed": 22,
        },
        mode,
    )
    rec.info("run", {k: v for k, v in res.items() if k not in ("log", "pid")})
    what = f"{stream} stream, {mode} mode"
    for e in res["submit_errors"]:
        rec.regression(f"{what}: an async request failed at submission: {_err(e)}")
    for kind in ("write", "read"):
        got = res[f"{kind}_results"]
        if [v for v in got if v != c]:
            rec.regression(f"{what}: {kind} results after hipStreamSynchronize: {got}")
    if res["read_mismatches"]:
        rec.regression(f"{what}: reads returned wrong data: {res['read_mismatches'][:3]}")
    if res["copy_mismatches"]:
        rec.regression(
            f"{what}: device copies queued behind the reads did not see the read data: " f"{res['copy_mismatches'][:3]}"
        )
    bad, first = pattern.verify_file(out, n * c, 22, 0)
    if bad:
        rec.regression(
            f"{what}: the file holds {bad} wrong bytes (first at {first}): a write did not see "
            "the fill kernel queued ahead of it"
        )
    rec.kpi(f"ab01_{stream}_{mode}_enqueue_ms", res["enqueue_ms"], "ms", better="lower")


@pytest.mark.scenario("HF-AB-01")
@pytest.mark.p1
@pytest.mark.needs_fastpath
@pytest.mark.ci.nightly
@pytest.mark.runtime.fast
def test_null_stream_request_is_queued(scratch, rec):
    """The API reference says an async request on the NULL stream is synchronous; check what a
    request queued behind a busy kernel on the NULL stream reports when the call returns."""
    src = _src(scratch, 16 * MiB)
    res = _run(
        "ab_async",
        {
            "op": "default_stream",
            "stream": "null",
            "n": 1,
            "read_path": src,
            "read_seed": SRC_SEED,
            "write_path": os.path.join(scratch, "out.bin"),
            "write_seed": 22,
            "busy_ms": 500,
        },
        "fastpath_strict",
    )
    first = res["first_call"]
    rec.info("first_call", first)
    for e in res["submit_errors"]:
        rec.regression(f"a NULL-stream request behind a busy kernel failed at submission: {_err(e)}")
    if first["result_at_return"] == 0 and first["stream_busy_at_return"]:
        rec.regression(
            f"{NULL_DOC}, but a NULL-stream hipFileWriteAsync returned after "
            f"{first['call_ms']} ms with bytes_written still 0 while the kernel queued ahead of "
            "it was running: the request is queued on the legacy default stream and completes "
            "at hipStreamSynchronize, as the shipped roundtrip-async example assumes. An "
            "application that follows the reference and reads the result right away gets 0."
        )


SPECIAL_STREAMS = {"NULL": 0, "hipStreamLegacy": 1, "hipStreamPerThread": 2}
PROBES = ("hipStreamSynchronize", "hipStreamGetDevice", "hipFileStreamRegister", "hipFileReadAsync")
PROBE_TIMEOUT = 120


def _spawn_probe(worker, params, mode="auto", timeout=PROBE_TIMEOUT):
    """One call per process: a crash or a hang must not take the other probes down. A worker
    that reports its result and then dies while the process exits counts as crashed too."""
    p = runner.spawn(worker, params, mode=mode)
    t0 = time.monotonic()
    try:
        res = runner.collect(p, timeout)
    except runner.WorkerError:
        # collect() also raises when it kills a worker that outlived the timeout
        if time.monotonic() - t0 >= timeout:
            return {"crashed": False, "hung": True}
        rc = p.returncode
        return {
            "crashed": True,
            "hung": False,
            "returncode": rc,
            "signal": -rc if rc and rc < 0 else None,
        }
    out = {k: v for k, v in res.items() if k not in ("log", "pid", "ok", "path_delta")}
    rc = res.get("returncode")
    # a worker that caught an error exits 1 with ok false: the caller reports its error
    if res.get("ok") and rc:
        return dict(out, crashed=True, hung=False, signal=-rc if rc < 0 else None)
    return dict(out, crashed=False, hung=False)


def _probe(handle, call, path):
    return _spawn_probe(
        "ab_async",
        {"op": "stream_probe", "handle": handle, "call": call, "path": path, "seed": SRC_SEED},
    )


LEGACY_CRASH = "hipStreamLegacy crashes hipFileStreamRegister and hipFileReadAsync (SIGSEGV)"


@pytest.mark.scenario("HF-AB-01")
@pytest.mark.p1
@pytest.mark.ci.nightly
@pytest.mark.runtime.fast
def test_special_stream_handles(scratch, rec):
    """The three default-stream handles HIP defines (NULL, hipStreamLegacy, hipStreamPerThread)
    with plain HIP stream calls and with hipFile's stream registration and async read."""
    src = _src(scratch, 4 * MiB)
    rows = {}
    for label, handle in SPECIAL_STREAMS.items():
        rows[label] = {call: _probe(handle, call, src) for call in PROBES}
    rec.info("probes", rows)
    known = False
    for label, calls in rows.items():
        sync = calls["hipStreamSynchronize"]
        if sync["hung"]:
            rec.finding(
                f"hipStreamSynchronize({label}) did not return within {PROBE_TIMEOUT} s without "
                "hipFile, so the hipFile calls on this handle were not judged"
            )
            continue
        if sync["crashed"] or sync.get("err"):
            continue  # HIP itself refuses the handle
        hipfile_calls = ("hipFileStreamRegister", "hipFileReadAsync")
        hung = [c for c in hipfile_calls if calls[c]["hung"]]
        if hung:
            rec.regression(
                f"{' and '.join(hung)} on {label} did not return within {PROBE_TIMEOUT} s; "
                "hipStreamSynchronize accepts the handle"
            )
        crashed = [c for c in hipfile_calls if calls[c]["crashed"]]
        if crashed:
            gd = calls["hipStreamGetDevice"]
            cause = (
                f"hipStreamGetDevice({label}) also crashes without hipFile (signal {gd['signal']})"
                " and hipFile calls it for every async request and stream registration"
                if gd["crashed"]
                else f"hipStreamGetDevice({label}) "
                + ("hangs" if gd["hung"] else f"returns {gd.get('err')}")
                + " without hipFile"
            )
            msg = (
                f"{' and '.join(crashed)} on {label} kill the process "
                f"(signal {calls[crashed[0]].get('signal')}); hipStreamSynchronize accepts the "
                f"handle. {cause}."
            )
            if label == "hipStreamLegacy" and all(calls[c].get("signal") == signal.SIGSEGV for c in crashed):
                known = True
                rec.finding(f"Known defect {LEGACY_CRASH}: {msg}")
            else:
                rec.regression(msg)
        r = calls["hipFileReadAsync"]
        if r["crashed"] or r["hung"]:
            continue
        if r.get("submit_error") or r.get("result") != MiB:
            rec.regression(f"hipFileReadAsync on {label}: {_err(r.get('submit_error'))}, " f"result {r.get('result')}")
        elif r.get("mismatch"):
            rec.regression(f"hipFileReadAsync on {label} returned wrong data: {r['mismatch']}")
    if known:
        _xfail_known_defect(rec, LEGACY_CRASH)


# --------------------------------------------------------------------------- HF-AB-02

MULTI = (
    ("roundtrip-async-multi-stream", None, 4 * MiB),
    ("roundtrip-async-multi-stream", {"NUM_STREAMS": "16", "SLICE_SIZE": "4194304UL"}, 64 * MiB),
)


@pytest.mark.scenario("HF-AB-02")
@pytest.mark.p1
@pytest.mark.needs_fastpath
@pytest.mark.parametrize(("name", "defines", "size"), MULTI, ids=["4x1m", "16x4m"])
@pytest.mark.ci.nightly
@pytest.mark.runtime.fast
def test_multi_stream_example(name, defines, size, scratch, rec):
    """roundtrip-async-multi-stream with its defaults (4 streams x 1 MiB) and with 16 streams x
    4 MiB, in default, strict and forced compat mode."""
    a, b = os.path.join(scratch, "in.bin"), os.path.join(scratch, "out.bin")
    rec.info("runs", _example_modes(rec, name, [a, b], size, defines, scratch))


CONCURRENT = (
    # streams, threads, registered
    (8, 1, False),
    (32, 4, False),
    (32, 4, True),
)


@pytest.mark.scenario("HF-AB-02")
@pytest.mark.p1
@pytest.mark.parametrize("mode", [STRICT, "compat"])
@pytest.mark.ci.nightly
@pytest.mark.runtime.fast
def test_concurrent_streams(mode, scratch, rec):
    """8 and 32 streams (every fourth one blocking) reading and writing disjoint slices from 1
    and 4 threads, unregistered and registered: every slice is correct, the guard bytes around
    each buffer and the slices of other streams in the file stay untouched."""
    src = _src(scratch)
    k, c, rows = 4, MiB, []
    for S, T, reg in CONCURRENT:  # noqa: N806
        out = os.path.join(scratch, f"out-{S}-{T}-{int(reg)}.bin")
        res = _run(
            "ab_async",
            {
                "op": "multistream",
                "streams": S,
                "per_stream": k,
                "chunk": c,
                "threads": T,
                "blocking_every": 4,
                "register_streams": reg,
                "read_path": src,
                "read_seed": SRC_SEED,
                "write_path": out,
                "write_seed": 23,
            },
            mode,
        )
        what = f"{S} {'registered' if reg else 'unregistered'} streams from {T} threads ({mode})"
        for e in res["submit_errors"][:5]:
            rec.regression(f"{what}: stream {e['stream']} refused a request: {_err(e)}")
        for b in res["bad_streams"][:8]:
            rec.regression(f"{what}: {b}")
        wrong = 0
        for i in range(S):
            off = i * k * c
            if i in res["writers"]:
                wrong += pattern.verify_file(out, k * c, 23, off)[0]
            elif off < os.path.getsize(out):
                wrong += _nonzero(out, off, k * c)
        if wrong:
            rec.regression(f"{what}: {wrong} wrong bytes in the written file")
        rows.append({"streams": S, "threads": T, "registered": reg, "gbps": round(res["gbps"], 3)})
        _rm(out)
    rec.info("runs", rows)
    for r in rows:
        rec.kpi(
            f"ab02_{mode}_{r['streams']}s_{r['threads']}t_"
            f"{'registered' if r['registered'] else 'unregistered'}_gbps",
            r["gbps"],
            "GB/s",
            better="higher",
        )


# --------------------------------------------------------------------------- HF-AB-03


def _stream_flags():
    """Stream registration flag combinations; empty when the harness is unavailable (tests skip)."""
    if _HARNESS_ERROR:
        return {}
    all_fixed = hf.STREAM_FIXED_BUF_OFFSET | hf.STREAM_FIXED_FILE_OFFSET | hf.STREAM_FIXED_FILE_SIZE
    return {
        "unregistered": None,
        "0": 0,
        "FIXED_BUF_OFFSET": hf.STREAM_FIXED_BUF_OFFSET,
        "FIXED_FILE_OFFSET": hf.STREAM_FIXED_FILE_OFFSET,
        "FIXED_FILE_SIZE": hf.STREAM_FIXED_FILE_SIZE,
        "all_FIXED": all_fixed,
        "PAGE_ALIGNED_INPUTS": hf.STREAM_PAGE_ALIGNED_INPUTS,
        "0xf": all_fixed | hf.STREAM_PAGE_ALIGNED_INPUTS,
    }


FLAGS = _stream_flags()


@pytest.mark.scenario("HF-AB-03")
@pytest.mark.p2
@pytest.mark.needs_fastpath
@pytest.mark.parametrize(
    ("defines", "size"),
    [(None, 4 * MiB), ({"NUM_STREAMS": "16", "SLICE_SIZE": "4194304UL"}, 64 * MiB)],
    ids=["4x1m", "16x4m"],
)
@pytest.mark.runtime.fast
def test_registered_stream_example(defines, size, scratch, rec):
    """roundtrip-async-multi-stream-registered (streams registered with flags 0xf) with its
    defaults and with 16 streams x 4 MiB, in default, strict and forced compat mode."""
    a, b = os.path.join(scratch, "in.bin"), os.path.join(scratch, "out.bin")
    name = "roundtrip-async-multi-stream-registered"
    rec.info("runs", _example_modes(rec, name, [a, b], size, defines, scratch))


@pytest.mark.scenario("HF-AB-03")
@pytest.mark.p2
@pytest.mark.parametrize("mode", [STRICT, "compat"])
@pytest.mark.runtime.fast
def test_parameter_binding(mode, scratch, rec):
    """Submit a 1 MiB read at file offset 0 into buffer offset 0, then change the size, file
    offset and buffer offset before the request runs: parameters pinned by a FIXED flag keep
    the submitted value, the others are read when the request executes (async tutorial: 'reads
    those values by pointer and dereferences them at completion time')."""
    src = _src(scratch, 16 * MiB)
    res = _run(
        "ab_async",
        {"op": "binding", "path": src, "seed": SRC_SEED, "cases": list(FLAGS.values())},
        mode,
    )
    sub, chg = res["submitted"], res["changed"]
    rows, checked = [], 0
    for (label, flags), case in zip(FLAGS.items(), res["cases"], strict=False):
        f = flags or 0
        want = {
            "size": sub["size"] if f & hf.STREAM_FIXED_FILE_SIZE else chg["size"],
            "file_offset": (sub["file_offset"] if f & hf.STREAM_FIXED_FILE_OFFSET else chg["file_offset"]),
            "buf_offset": (sub["buf_offset"] if f & hf.STREAM_FIXED_BUF_OFFSET else chg["buf_offset"]),
        }
        used = case["used"]
        got = {k: used.get(k) for k in want}
        rows.append({"flags": label, "expected": want, "used": used, **case})
        if not case["changed_while_pending"]:
            rec.finding(f"flags {label}: the request ran before the parameters were changed")
            continue
        checked += 1
        if got != want or used.get("bytes_written_to_buffer") != want["size"]:
            rec.regression(
                f"{mode} mode, stream flags {label}: the request used {used} after the caller "
                f"changed {sub} to {chg} (expected {want})"
            )
    rec.info("cases", rows)
    if not checked:
        pytest.fail(
            f"{mode} mode: no request was still pending when its parameters were changed, so no " "flag set was checked"
        )


@pytest.mark.scenario("HF-AB-03")
@pytest.mark.p2
@pytest.mark.needs_fastpath
@pytest.mark.runtime.fast
def test_registered_vs_unregistered_throughput(scratch, rec):
    """64 KiB and 4 MiB reads on four streams, unregistered and registered with flags 0 and
    0xf: data is correct and registered streams are at least as fast."""
    src = _src(scratch)
    res = _run(
        "ab_async",
        {
            "op": "stream_perf",
            "path": src,
            "seed": SRC_SEED,
            "streams": 4,
            "rounds": 3,
            "sizes": [[64 * KiB, 64], [4 * MiB, 16]],
            "variants": [None, 0, 15],
        },
        "fastpath_strict",
    )
    runs = res["runs"]
    rec.info("runs", runs)
    for r in runs:
        if r["bad_results"] or r["mismatched_reads"]:
            rec.regression(
                f"{r['size']} B reads, flags {r['flags']}: {r['bad_results']} wrong results, "
                f"{r['mismatched_reads']} reads with wrong data"
            )
    med, cost = {}, {}
    for r in runs:
        key = (r["size"], r["flags"])
        med.setdefault(key, []).append(r["gbps"])
        cost.setdefault(key, []).append(r["submit_p50_ms"])
    summary = {}
    for size in sorted({k[0] for k in med}):
        base = statistics.median(med[(size, None)])
        row = {"unregistered_gbps": round(base, 3)}
        for flags in (0, 15):
            g = statistics.median(med[(size, flags)])
            row[f"flags_{flags}_gbps"] = round(g, 3)
            row[f"flags_{flags}_vs_unregistered"] = round(g / base, 2) if base else None
            if g < 0.9 * base:
                rec.regression(
                    f"{size} B reads: a stream registered with flags {flags} reaches {g:.3f} "
                    f"GB/s, below the {base:.3f} GB/s of an unregistered stream"
                )
            rec.kpi(f"ab03_{size >> 10}k_flags{flags}_gbps", round(g, 3), "GB/s", better="higher")
        row["submit_p50_ms"] = {str(f): round(statistics.median(cost[(size, f)]), 3) for f in (None, 0, 15)}
        summary[f"{size >> 20} MiB" if size >= MiB else f"{size >> 10} KiB"] = row
        rec.kpi(f"ab03_{size >> 10}k_unregistered_gbps", round(base, 3), "GB/s", better="higher")
    rec.info("summary", summary)
    rec.finding(
        "Submitting a request on an unregistered stream takes "
        + " and ".join(f"{v['submit_p50_ms']['None']:.3f} ms ({s})" for s, v in summary.items())
        + " (median), versus "
        + " and ".join(f"{v['submit_p50_ms']['0']:.3f} ms" for v in summary.values())
        + " on a registered stream. Reading on 4 streams: "
        + "; ".join(
            f"{s} requests {v['unregistered_gbps']} GB/s unregistered, {v['flags_0_gbps']} GB/s "
            f"registered ({v['flags_0_vs_unregistered']} x)"
            for s, v in summary.items()
        )
    )


@pytest.mark.scenario("HF-AB-03")
@pytest.mark.p2
@pytest.mark.needs_fastpath
@pytest.mark.runtime.fast
def test_async_pipeline_host_blocking(scratch, rec):
    """Eight iterations of (async read, 100 ms kernel), with the kernel on the read's stream
    and on a second stream: how long the host spends enqueueing 800 ms of GPU work."""
    src = _src(scratch, 16 * MiB)
    variants = [{"registered": reg, "kernel_stream": ks} for reg in (False, True) for ks in ("same", "other")]
    res = _run(
        "ab_async",
        {"op": "pipeline", "path": src, "seed": SRC_SEED, "rounds": 2, "variants": variants},
        "fastpath_strict",
    )
    rows = []
    for r in res["runs"]:
        share = r["enqueue_ms"] / r["kernel_gpu_ms"] if r["kernel_gpu_ms"] else None
        rows.append(
            dict(
                {k: r[k] for k in ("registered", "kernel_stream", "enqueue_ms", "kernel_gpu_ms")},
                enqueue_share=round(share, 3) if share is not None else None,
                max_submit_ms=max(r["submit_ms"]),
                max_kernel_launch_ms=max(r["launch_ms"]),
            )
        )
        if not r["results_ok"] or r["mismatched_reads"]:
            rec.regression(
                f"pipeline ({r['kernel_stream']} stream, registered={r['registered']}): "
                f"{r['mismatched_reads']} wrong reads, results ok: {r['results_ok']}"
            )
    rec.info("runs", rows)
    reg = [x for x in rows if x["registered"]]
    unreg = [x for x in rows if not x["registered"]]

    def layout(ks):
        xs = [x for x in unreg if x["kernel_stream"] == ks]
        where = "on the read's stream" if ks == "same" else "on a second stream"
        return (
            f"{min(x['enqueue_ms'] for x in xs):.0f}-{max(x['enqueue_ms'] for x in xs):.0f} ms "
            f"with the kernels {where} (single hipFileReadAsync calls up to "
            f"{max(x['max_submit_ms'] for x in xs):.0f} ms, single kernel launches up to "
            f"{max(x['max_kernel_launch_ms'] for x in xs):.0f} ms)"
        )

    gpu = statistics.median(x["kernel_gpu_ms"] for x in rows)
    if max(x["enqueue_share"] or 0 for x in unreg) > 0.25:
        rec.regression(
            "async requests on unregistered streams block the host: enqueueing 8 x (read, "
            f"100 ms kernel), about {gpu:.0f} ms of GPU work, took {layout('same')} and "
            f"{layout('other')}, versus "
            f"{max(x['enqueue_ms'] for x in reg):.1f} ms on a registered stream; the async API "
            "reference describes the calls as non-blocking. (On hipFile 0.6.0 the cause was a "
            "pinned bounce buffer for every request, freed with hipHostFree, which synchronizes "
            "the device.)"
        )
    if max(x["enqueue_share"] or 0 for x in reg) > 0.25:
        rec.regression(
            "async requests on registered streams block the host: enqueueing 8 x (read, 100 ms "
            f"kernel), about {gpu:.0f} ms of GPU work, took up to "
            f"{max(x['enqueue_ms'] for x in reg):.0f} ms; the async API reference describes the "
            "calls as non-blocking."
        )
    for x in rows:
        tag = f"{'reg' if x['registered'] else 'unreg'}_{x['kernel_stream']}"
        rec.kpi(f"ab03_pipeline_enqueue_ms_{tag}", x["enqueue_ms"], "ms", better="lower")


CLOSE_SURVIVES = "hipFile keeps stream registration state after the last hipFileDriverClose"


@pytest.mark.scenario("HF-AB-03")
@pytest.mark.p2
@pytest.mark.runtime.fast
def test_stream_registration_api(scratch, gpus, rec):  # noqa: C901
    """hipFileStreamRegister / Deregister: repeated calls, flag validation, the NULL stream,
    I/O after deregistering, a stream on another GPU than the buffer, and a registered stream
    across the last hipFileDriverClose."""
    src = _src(scratch, 4 * MiB)
    params = {"op": "regapi", "path": src, "seed": SRC_SEED}
    if len(gpus) > 1:
        params["peer_device"] = 1
    res = _run("ab_async", params, "auto")
    rec.info("result", {k: v for k, v in res.items() if k not in ("log", "pid")})
    if res["register"] or res["deregister"]:
        rec.regression(
            f"register / deregister of a new stream: {_name(res['register'])} / " f"{_name(res['deregister'])}"
        )
    for f in ("0x1", "0x2", "0x4", "0x8", "0xf"):
        if res["flags"][f]:
            rec.regression(f"hipFileStreamRegister refused flags {f}: {_name(res['flags'][f])}")
    for f in ("0x10", "0x80000000"):
        if not res["flags"][f]:
            rec.regression(f"hipFileStreamRegister accepted the undefined flag bits {f}")
    if res["register_null"]:
        rec.regression(
            "hipFileStreamRegister(NULL) returned "
            f"{_name(res['register_null'])}; hipfile.h says registering the default stream "
            "does nothing and returns success"
        )
    elif res["deregister_null"]:
        rec.regression(f"hipFileStreamDeregister(NULL) returned {_name(res['deregister_null'])}")
    for key in ("null_registered_io", "io_after_deregister"):
        r = res.get(key)
        if r and (r["submit_error"] or r["result"] != MiB or r["mismatch"]):
            rec.regression(f"{key}: {_err(r['submit_error'])}, result {r['result']}, {r['mismatch']}")
    peer = res.get("peer_device_stream")
    if peer:
        for label in ("unregistered", "registered"):
            r = peer[label]
            if not r["submit_error"] and r["result"] == MiB:
                rec.finding(f"a {label} stream on GPU 1 accepted a read into a GPU 0 buffer")
            if r["buffer_bytes_changed"] and r["submit_error"]:
                rec.regression(
                    f"a refused read on a {label} stream of another GPU changed "
                    f"{r['buffer_bytes_changed']} bytes of the buffer"
                )
    life = res["driver_close"]
    survives = []
    if life["use_count_after_close"] != 0:
        rec.finding(
            f"hipFileDriverClose took the use count from {life['use_count_before_close']} to "
            f"{life['use_count_after_close']}, not to 0, so whether the library state ends with "
            "the last close was not checked"
        )
    else:
        if life["pinned_mib_after_close"] >= 1:
            survives.append(
                f"its {life['pinned_mib_after_close']:.0f} MiB pinned buffer stays allocated "
                f"until hipFileStreamDeregister ({life['pinned_mib_end']:.0f} MiB left after it)"
            )
        if life["register_after_reopen"]:
            survives.append(
                "registering the stream again after hipFileDriverOpen fails with "
                f"{_name(life['register_after_reopen'])}"
            )
        if survives:
            rec.finding(
                f"Known defect {CLOSE_SURVIVES}: {CLOSE_DOC} After the last hipFileDriverClose "
                f"(use count {life['use_count_before_close']} -> 0) the stream registration "
                f"survives: {'; '.join(survives)}."
            )
    rec.info(
        "repeated_calls",
        {
            "register_again": _name(res["register_again"]),
            "deregister_again": _name(res["deregister_again"]),
        },
    )
    if survives:
        _xfail_known_defect(rec, CLOSE_SURVIVES)


# --------------------------------------------------------------------------- HF-AB-04


@pytest.mark.scenario("HF-AB-04")
@pytest.mark.p2
@pytest.mark.needs_fastpath
@pytest.mark.runtime.fast
def test_async_concurrency(scratch, gpus, rec):
    """Every fastpath call held for 100 ms by the shim: 8 calls from 8 threads, on 8 streams,
    on one stream, on one stream per GPU and in one batch; wall time / 100 ms counts the calls
    that ran one after another. A plain-HIP control does the same with host functions."""
    src = _src(scratch, 16 * MiB)
    k, delay = 8, 100
    log = _shim_log(scratch)
    devices = gpus[:k]
    res = _run(
        "ab_async",
        {"op": "concurrency", "path": src, "k": k, "delay_ms": delay, "devices": devices},
        "fastpath_strict",
        env=fault.env("delay", delay_us=delay * 1000, log=log),
    )
    ctl = _run("ab_async", {"op": "hostfn_control", "k": k, "delay_ms": delay, "devices": devices})
    runs, control = res["runs"], ctl["runs"]
    rec.info("runs", runs)
    rec.info("hip_host_function_control", control)
    rec.info("shim", fault.totals(log))
    for name, r in runs.items():
        if r["ok"] != r["calls"]:
            rec.regression(f"{name}: {r['ok']} of {r['calls']} delayed reads completed correctly")
        rec.kpi(f"ab04_{name}_serialized_calls", r["serialized_calls"], "calls", better="lower")
    for name in ("sync_threads", "batch"):
        if runs[name]["serialized_calls"] > 2:
            rec.regression(
                f"{name}: {k} delayed fastpath calls took {runs[name]['wall_s']:.2f} s "
                f"({runs[name]['serialized_calls']} x the delay): they no longer run concurrently"
            )
    serial = {n: runs[n]["serialized_calls"] for n in ("async_streams", "async_stream_per_gpu") if n in runs}
    measured = f"{k} async fastpath reads on {k} streams take {serial['async_streams']} x the per-call " "delay"
    if "async_stream_per_gpu" in serial:
        measured += f" and {k} reads on one stream per GPU ({len(devices)} GPUs) " f"{serial['async_stream_per_gpu']} x"
    same = " and ".join(
        f"{c['host_functions']} on "
        + (
            f"{c['host_functions']} streams of one GPU"
            if name == "streams_one_gpu"
            else f"one stream on each of {c['gpus']} GPUs"
        )
        + f" take {c['serialized_calls']} x the sleep"
        for name, c in control.items()
    )
    if all(v >= 0.75 * k for v in serial.values()):
        if all(c["serialized_calls"] >= 0.75 * c["host_functions"] for c in control.values()):
            cause = (
                "hipFile runs each async fastpath call in a HIP host function and the ROCm "
                "runtime runs host functions one at a time per process: host functions that only "
                f"sleep for the same {delay} ms behave alike ({same})"
            )
        else:
            cause = (
                f"plain HIP host functions that only sleep for {delay} ms do not serialize "
                f"({same}), so the serialization is in hipFile"
            )
        rec.finding(
            f"Known issue reproduced: {measured}, while {k} sync reads from threads take "
            f"{runs['sync_threads']['serialized_calls']} x and a batch "
            f"{runs['batch']['serialized_calls']} x; {cause}. The issue is in neither "
            f"known-issues.rst nor the changelog, and {CONCURRENT_DOC}."
        )
    else:
        rec.finding(f"Async fastpath calls no longer run one after another: {measured} ({k} x if they " "did)")


def _ab04_pool(cfg, request):
    """(pool, None), or (None, why the drive comparison is emulated)."""
    if not (request.config.getoption("--hf-allow-destructive") and cfg.nvme_devices):
        return None, "no NVMe namespace was cleared for destructive use"
    if not sudo_ok():
        return None, "--hf-allow-destructive needs passwordless sudo, which is not available"
    return storage.Pool(cfg.nvme_devices), None


def _ab04_claim(cfg, pool):
    """Call inside the try whose finally releases `pool`: claim() can fail after it has locked
    some namespaces. Returns why the drive comparison is emulated, or None."""
    pool.claim(want=max(1, cfg.config.getoption("--hf-ab-drives", default=6)))
    _note(
        "pool-claim",
        {
            "claimed": pool.devices,
            "identities": {n: storage.ns_identity(n) for n in pool.devices},
            "refused": pool.refused,
        },
    )
    if not pool.devices:
        return "no listed NVMe namespace passed the storage safety gate (see pool-claim log)"
    return None


@pytest.mark.scenario("HF-AB-04")
@pytest.mark.p2
@pytest.mark.needs_fastpath
@pytest.mark.runtime.fast
def test_multi_drive_throughput(cfg, request, scratch, gpus, rec):  # noqa: C901
    """Large aligned reads from one file per NVMe namespace (one filesystem each): sync from one
    thread and from one thread per file, async on one stream and on one registered stream per
    file, and one batch keeping four requests per file in flight."""
    pool, why = _ab04_pool(cfg, request)
    stack, teardown = storage.Stack(tag="ab04"), []
    try:
        if pool:
            why = _ab04_claim(cfg, pool)
        if not why:
            fs, size = (
                cfg.config.getoption("--hf-ab-fs", default="xfs"),
                cfg.config.getoption("--hf-ab-file-gib", default=2) * GiB,
            )
            roots = []
            for name in pool.devices:
                storage.sudo(["wipefs", "--all", "--force", f"/dev/{name}"], check=False)
                storage.sudo(["blkdiscard", "--force", f"/dev/{name}"], timeout=3600)
                stack.mkfs(f"/dev/{name}", fs)
                roots.append(stack.mount(f"/dev/{name}", fstype=fs))
            what = f"{len(roots)} NVMe namespaces, one {fs} filesystem and one file each"
        else:
            size, roots = 256 * MiB, [scratch] * 4
            what = "4 files on the scratch filesystem"
            rec.emulated(
                f"{why}: the files share the scratch filesystem, so the comparison shows API "
                "overhead rather than drive scaling"
            )
        files = [{"path": os.path.join(r, f"tp{i}.bin"), "seed": 60 + i} for i, r in enumerate(roots)]
        jobs = [
            dict(
                worker="hfio",
                params={
                    "device": 0,
                    "ops": [
                        {
                            "op": "write",
                            "path": f["path"],
                            "size": size,
                            "chunk": 64 * MiB,
                            "seed": f["seed"],
                            "create": True,
                        }
                    ],
                },
                mode="auto",
                gpu=gpus[i % len(gpus)],
            )
            for i, f in enumerate(files)
        ]
        results, errors = runner.run_parallel(jobs, timeout=3600)
        for e in errors:
            rec.regression(f"writing a source file failed: {e[:300]}")
        for f, r in zip(files, results, strict=False):
            o = (r.get("ops") or [{}])[0]
            if o.get("error") or o.get("bytes") != size:
                rec.regression(f"writing {f['path']}: {o.get('bytes')} bytes, {o.get('error')}")
        rec.info("files", {"where": what, "files": len(files), "bytes_each": size})
        chunk = 4 * MiB
        res = _run(
            "ab_async",
            {
                "op": "throughput",
                "files": files,
                "chunk": chunk,
                "bytes_per_file": size,
                "rounds": 3,
                "batch_per_file": 4,
                "variants": ["sync_1", "sync_k", "async_1", "async_k", "batch_k"],
            },
            "fastpath_strict",
            timeout=3 * 3600,
        )
        med = {}
        for r in res["runs"]:
            med.setdefault(r["variant"], []).append(r["gbps"])
            for m in r["mismatches"]:
                rec.regression(f"{r['variant']} round {r['round']}: wrong data {m}")
        gbps = {v: round(statistics.median(x), 3) for v, x in med.items()}
        rec.info("runs", res["runs"])
        rec.info("median_gbps", gbps)
        for v, g in gbps.items():
            rec.kpi(f"ab04_{v}_gbps", g, "GB/s", better="higher")
        K = len(files)  # noqa: N806
        rec.finding(
            f"Reading {K} files ({what}) in {chunk >> 20} MiB requests: sync from one thread "
            f"{gbps['sync_1']} GB/s, sync from {K} threads {gbps['sync_k']} GB/s, async on one "
            f"stream {gbps['async_1']} GB/s, async on {K} registered streams {gbps['async_k']} "
            f"GB/s, one batch {gbps['batch_k']} GB/s; async on {K} streams reaches "
            f"{gbps['async_k'] / gbps['sync_k']:.2f} x of sync from {K} threads"
        )
    finally:
        if stack.undo or stack.log:
            teardown = stack.teardown()
            _note("stack-ab04", {"commands": stack.log, "teardown_errors": teardown})
        if pool:
            _note("pool-release", pool.release())
    if teardown:
        pytest.fail(f"block stack teardown failed: {teardown}")


# --------------------------------------------------------------------------- HF-AB-05

OUT_OF_RANGE = "99999999999999999999"
BUFSIZE = (
    # setting, bounce-buffer sizes a build that reads the variable may use; there an
    # out-of-range value may instead make registration fail (reported as a finding)
    (None, (16 * MiB,)),
    ("0", (16 * MiB,)),
    ("1048576", (MiB,)),
    ("67108864", (64 * MiB,)),
    ("4096", (4 * KiB,)),
    ("1M", (16 * MiB, MiB)),
    (OUT_OF_RANGE, (16 * MiB,)),
)
UNALIGNED_SIZE, UNALIGNED_OFF = 40 * MiB + 1234, 777


@pytest.fixture(scope="session")
def bufsize_removed(cfg):
    """True when the installed hipFile no longer reads HIPFILE_ASYNC_BUFFER_SIZE. With the
    variable unset, a registered stream then pins no bounce buffer at all (the 0.6.x build pins
    16 MiB per stream). The probe opens its files with O_DIRECT, so it runs in the --hf-scratch
    directory like the tests do."""
    d = os.path.join(cfg.scratch_root, "bufsize-probe")
    os.makedirs(d, exist_ok=True)
    try:
        res = _run(
            "ab_async",
            {
                "op": "bufsize",
                "streams": 2,
                "size": MiB,
                "file_offset": 0,
                "seed": SRC_SEED,
                "read_path": _src(d, 4 * MiB),
                "write_path": os.path.join(d, "out.bin"),
                "queued": 1,
            },
            "auto",
            env={},
        )
    finally:
        shutil.rmtree(d, ignore_errors=True)
    return (res["pinned_mib_per_stream"] or 0) < 1


@pytest.mark.scenario("HF-AB-05")
@pytest.mark.p3
@pytest.mark.parametrize("mode", ["compat", "auto"])
@pytest.mark.parametrize(("setting", "sizes"), BUFSIZE, ids=[str(s) for s, _ in BUFSIZE])
@pytest.mark.runtime.fast
def test_async_buffer_size(setting, sizes, mode, scratch, rec, bufsize_removed):  # noqa: C901
    """Unaligned 40 MiB async read and write (fallback path) on registered streams for each
    HIPFILE_ASYNC_BUFFER_SIZE: pinned memory per stream, number of fallback chunks, data, and
    the pinned memory held by eight requests queued on an unregistered stream.

    On a build that no longer reads the variable (bufsize_removed) every value must register,
    pin nothing per stream and move the data correctly. The fallback chunk count is not a
    contract there, so it is only recorded."""
    if bufsize_removed:
        sizes = (0,)
    src, out = _src(scratch, 64 * MiB), os.path.join(scratch, "out.bin")
    env = {} if setting is None else {"HIPFILE_ASYNC_BUFFER_SIZE": setting}
    res = _run(
        "ab_async",
        {
            "op": "bufsize",
            "streams": 4,
            "size": UNALIGNED_SIZE,
            "file_offset": UNALIGNED_OFF,
            "seed": SRC_SEED,
            "read_path": src,
            "write_path": out,
            "queued": 8,
        },
        mode,
        env=env,
    )
    rec.info("result", {k: v for k, v in res.items() if k not in ("log", "pid")})
    label = f"HIPFILE_ASYNC_BUFFER_SIZE={setting!r} ({mode})"
    stale = [
        (where, v)
        for where, v in (
            ("hipFileStreamRegister", res["hip_last_error_after_register"]),
            ("hipFileReadAsync", res["read"]["hip_last_error_after_submit"]),
            ("hipFileWriteAsync", res["write"]["hip_last_error_after_submit"]),
        )
        if v
    ]
    if stale:
        code = stale[0][1]
        rec.regression(
            f"{label}: after failing, {', '.join(w for w, _ in stale)} leave HIP error "
            f"{code} ({hip.error_string(code)}) as the thread's last HIP error, so the "
            "application's next hipGetLastError() - the usual check after its own kernel launch - "
            "reports a failure that did not happen"
        )
    if res["register_error"]:
        if setting == OUT_OF_RANGE and not bufsize_removed:
            rec.finding(
                f"{label}: hipFileStreamRegister fails with {res['register_error']['name']} "
                f"(HIP error {res['register_error']['hip_err']}) and every async request fails "
                f"with {_err(res['read']['submit_error'])}: hipFile turns an out-of-range value "
                "into SIZE_MAX instead of rejecting it, so the bounce buffer can never be allocated"
            )
        else:
            rec.regression(f"{label}: hipFileStreamRegister failed: {res['register_error']}")
        return
    per = res["pinned_mib_per_stream"] * MiB
    expected = min(sizes, key=lambda s: abs(per - s))
    if abs(per - expected) > max(0.05 * expected, 64 * KiB):
        rec.regression(
            f"{label}: a registered stream pins {per / MiB:.3f} MiB, expected "
            + " or ".join(f"{s / MiB:.3f} MiB" for s in sizes)
            + (" (this build allocates no per-stream bounce buffer)" if bufsize_removed else "")
        )
    chunks = -(-UNALIGNED_SIZE // expected) if expected else None
    for kind in ("read", "write"):
        r = res[kind]
        if r["submit_error"] or r["result"] != UNALIGNED_SIZE:
            rec.regression(f"{label}: {kind} {_err(r['submit_error'])}, result {r['result']}")
            continue
        if chunks is None:
            rec.info(f"{kind}_syscalls", r["syscalls"])
        else:
            lo, hi = (chunks, chunks) if kind == "write" else (chunks, chunks + 16)
            if not lo <= r["syscalls"] <= hi:
                rec.regression(
                    f"{label}: the {UNALIGNED_SIZE} B {kind} made {r['syscalls']} {kind} system "
                    f"calls; a {expected} B bounce buffer needs {chunks} chunks"
                )
        if r.get("mismatch"):
            rec.regression(f"{label}: the read returned wrong data: {r['mismatch']}")
        rec.kpi(f"ab05_{setting}_{mode}_{kind}_gbps", round(r.get("gbps") or 0, 3), "GB/s", "higher")
    if res["write"]["result"] == UNALIGNED_SIZE:
        bad, first = pattern.verify_file(out, UNALIGNED_SIZE, SRC_SEED, UNALIGNED_OFF)
        if bad:
            rec.regression(f"{label}: the written file holds {bad} wrong bytes (first at {first})")
        if _nonzero(out, 0, UNALIGNED_OFF):
            rec.regression(f"{label}: the write changed bytes before its file offset")
    q = res["queued_unregistered"]
    if not q["results_ok"] or q["submit_errors"]:
        rec.regression(f"{label}: queued unregistered requests failed: {q}")
    if q["pinned_mib_after"] > 1:
        msg = (
            f"{label}: {q['pinned_mib_after']} MiB stay pinned after {q['ops']} queued requests "
            "completed; they are released only when the stream is destroyed"
        )
        # compat mode holds the queued bounce buffers until stream destruction; reported as a
        # finding there, while auto mode must release them when the queue drains
        if mode == "compat":
            rec.finding(msg)
        else:
            rec.regression(msg)
    held = q["pinned_mib_while_queued"] * MiB
    rec.info("variable_read_by_library", not bufsize_removed)
    if setting == "1M" and expected == 16 * MiB:
        rec.finding(
            f"{label}: the value is silently ignored and the 16 MiB default is used "
            f"({res['pinned_mib_per_stream']} MiB per stream); the environment-variable reference "
            "gives no unit and does not say that suffixes are not accepted"
        )
    if setting is None and not bufsize_removed and held >= 0.9 * q["ops"] * expected:
        rec.finding(
            f"{q['ops']} 1 MiB requests queued on an unregistered stream hold "
            f"{q['pinned_mib_while_queued']:.0f} MiB of pinned host memory: every request "
            "allocates its own HIPFILE_ASYNC_BUFFER_SIZE bounce buffer"
        )


@pytest.mark.scenario("HF-AB-05")
@pytest.mark.p3
@pytest.mark.needs_fastpath
@pytest.mark.runtime.fast
def test_async_buffer_in_strict_mode(scratch, rec):
    """Aligned async I/O in strict mode, where the fallback is disabled: does hipFile still
    allocate the fallback bounce buffer for every stream and request?"""
    src, out = _src(scratch, 64 * MiB), os.path.join(scratch, "out.bin")
    size = 40 * MiB
    res = _run(
        "ab_async",
        {
            "op": "bufsize",
            "streams": 4,
            "size": size,
            "file_offset": 0,
            "seed": SRC_SEED,
            "read_path": src,
            "write_path": out,
            "queued": 8,
        },
        "fastpath_strict",
    )
    rec.info("result", {k: v for k, v in res.items() if k not in ("log", "pid")})
    for kind in ("read", "write"):
        r = res[kind]
        if r["submit_error"] or r["result"] != size or r.get("mismatch"):
            rec.regression(f"strict {kind}: {_err(r['submit_error'])}, result {r['result']}")
    if res["write"]["result"] == size and pattern.verify_file(out, size, SRC_SEED, 0)[0]:
        rec.regression("the strict-mode async write left wrong bytes in the file")
    q = res["queued_unregistered"]
    if (res["pinned_mib_per_stream"] or 0) >= 8:
        rec.finding(
            "With the fallback disabled (HIPFILE_ALLOW_COMPAT_MODE=false) every registered "
            f"stream still pins a {res['pinned_mib_per_stream']:.0f} MiB fallback bounce buffer "
            f"and {q['ops']} requests queued on an unregistered stream hold "
            f"{q['pinned_mib_while_queued']:.0f} MiB, although fastpath requests never use it"
        )


@pytest.mark.scenario("HF-AB-05")
@pytest.mark.p3
@pytest.mark.runtime.fast
def test_async_fallback_write_durability(scratch, rec):
    """Dirty page-cache pages left by a completed 64 MiB async fallback write and by the same
    write through hipFileWrite (Linux cachestat)."""
    res = _run(
        "ab_async",
        {
            "op": "durability",
            "size": 64 * MiB,
            "seed": 25,
            "async_path": os.path.join(scratch, "async.bin"),
            "sync_path": os.path.join(scratch, "sync.bin"),
        },
        "compat",
    )
    rec.info("result", {k: v for k, v in res.items() if k not in ("log", "pid")})
    for kind in ("async", "sync"):
        r = res[kind]
        if r["bytes"] != 64 * MiB:
            rec.regression(f"{kind} fallback write moved {r['bytes']} bytes")
        bad, first = pattern.verify_file(os.path.join(scratch, f"{kind}.bin"), 64 * MiB, 25, 0)
        if bad:
            rec.regression(f"{kind} fallback write: {bad} wrong bytes (first at {first})")
    a, s = res["async"], res["sync"]
    if "error" in a or "error" in s:
        rec.finding(f"cachestat is not available: {a.get('error') or s.get('error')}")
    elif a["nr_dirty"] > s["nr_dirty"]:
        rec.finding(
            f"A completed async fallback write leaves {a['nr_dirty']} of its {a['nr_cache']} "
            f"cached pages dirty, versus {s['nr_dirty']} after the same write through "
            "hipFileWrite, so data acknowledged by hipFileWriteAsync is not on the device yet "
            "(on hipFile 0.6.0 the sync fallback called fdatasync after every chunk and the "
            "async fallback did not)"
        )


# --------------------------------------------------------------------------- HF-AB-06

BATCH_CASES = (
    (MiB + 1, 128),
    (64 * MiB + 123, 128),
    (4 * MiB, 16),
    (12345, 1),
    (8 * MiB + 4095, 7),
)


@pytest.mark.scenario("HF-AB-06")
@pytest.mark.p1
@pytest.mark.needs_fastpath
@pytest.mark.parametrize(("size", "batch"), BATCH_CASES, ids=[f"{s}-{b}" for s, b in BATCH_CASES])
@pytest.mark.ci.nightly
@pytest.mark.runtime.fast
def test_batch_roundtrip_example(size, batch, scratch, rec):
    """batch-roundtrip keeps BATCH_SIZE 4 KiB requests in flight for a read phase and a write
    phase; files that are not a multiple of 4 KiB end with a short read and a padded write that
    is truncated. Every request must reach the fastpath in strict mode."""
    a, b = os.path.join(scratch, "in.bin"), os.path.join(scratch, "out.bin")
    n = -(-size // (4 * KiB))
    rows = []
    for mode in ("auto", "fastpath_strict", "compat"):
        log = _shim_log(scratch, mode)
        r = examples.run(
            "batch-roundtrip",
            [a, b, str(size), str(batch)],
            mode=mode,
            env=fault.env("off", log=log),
        )
        reads, writes = _calls(log)
        same = r["ok"] and _same_file(a, b, size)
        rows.append(
            {
                "mode": mode,
                "rc": r["rc"],
                "same": same,
                "fastpath_reads": reads,
                "fastpath_writes": writes,
                "stdout": r["stdout"].strip()[-160:],
            }
        )
        what = f"batch-roundtrip {size} B, BATCH_SIZE {batch}, {mode} mode"
        if not r["ok"]:
            rec.regression(f"{what} failed (exit {r['rc']}): {(r['stdout'] + r['stderr'])[-300:]}")
        elif not same:
            size_b = os.path.getsize(b) if os.path.exists(b) else None
            rec.regression(f"{what}: the output ({size_b} B) differs from the input")
        if mode == "compat" and reads + writes:
            rec.regression(f"{what}: {reads + writes} fastpath calls")
        if mode != "compat" and r["ok"] and (reads, writes) != (n, n):
            rec.regression(f"{what}: {reads} fastpath reads and {writes} writes for {n} + {n} requests")
        _rm(b)
    rec.info("runs", rows)


@pytest.mark.scenario("HF-AB-06")
@pytest.mark.p1
@pytest.mark.parametrize("mode", [STRICT, "compat"])
@pytest.mark.ci.nightly
@pytest.mark.runtime.fast
def test_batch_sliding_window(mode, scratch, rec):
    """4096 64 KiB requests through a 128-entry batch, refilling one slot per completion event,
    first reading a 256 MiB file and then writing it out (as batch-roundtrip does)."""
    size, req, cap = 256 * MiB, 64 * KiB, 128
    src, out = _src(scratch, size), os.path.join(scratch, "out.bin")
    res = _run(
        "ab_batch",
        {
            "op": "window",
            "size": size,
            "request": req,
            "capacity": cap,
            "seed": SRC_SEED,
            "read_path": src,
            "write_path": out,
        },
        mode,
    )
    n = size // req
    info = {}
    for phase in ("read", "write"):
        r = res[phase]
        info[phase] = {
            k: r[k]
            for k in (
                "completed",
                "gbps",
                "get_status_calls",
                "max_in_flight",
                "completed_out_of_order",
                "problem_count",
            )
        }
        if r["fatal"]:
            rec.regression(f"{phase} phase stopped: {r['fatal']}")
        if r["completed"] != n:
            rec.regression(f"{phase} phase completed {r['completed']} of {n} requests")
        for pr in r["problems"][:5]:
            rec.regression(f"{phase} phase: {pr}")
        if r["max_in_flight"] != cap:
            rec.regression(f"{phase} phase kept at most {r['max_in_flight']} of {cap} requests in flight")
        rec.kpi(f"ab06_window_{mode}_{phase}_gbps", round(r["gbps"], 3), "GB/s", better="higher")
    if res["read"].get("mismatch"):
        rec.regression(f"the batch reads returned wrong data: {res['read']['mismatch']}")
    if os.path.getsize(out) != size:
        rec.regression(f"the written file has {os.path.getsize(out)} of {size} bytes")
    bad, first = pattern.verify_file(out, size, SRC_SEED, 0)
    if bad:
        rec.regression(f"the batch writes left {bad} wrong bytes (first at {first})")
    info["sync_baseline"] = res["sync_baseline"]
    info["read_events_per_call"] = res["read"]["events_per_call"]
    rec.info("window", info)


# --------------------------------------------------------------------------- HF-AB-07

INVALID_PARAMS = (
    "mode_0",
    "opcode_2",
    "opcode_minus_1",
    "negative_file_offset",
    "negative_buffer_offset",
    "buffer_offset_at_end",
    "size_past_buffer_end",
    "nr_0",
    "null_params",
)
INVALID_STATUS = (
    "nr_0",
    "min_nr_above_nr",
    "min_nr_above_capacity",
    "null_events",
    "tv_nsec_1e9",
    "tv_nsec_negative",
    "tv_sec_negative",
)


BATCH_HANDLES = {"destroyed": "a destroyed batch handle", "null": "a NULL batch handle"}
BATCH_HANDLE_CALLS = {"submit": "Submit", "get_status": "GetStatus", "cancel": "Cancel", "destroy": "Destroy"}
IDLE_PROBE_TIMEOUT = 30


def _batch_handle_probes(path, rec):
    """Submit, GetStatus, Cancel and Destroy on a destroyed and on a NULL batch handle, one call
    per process. Destroy on a destroyed handle is a double destroy. Destroy returns nothing, so
    it is judged on the process surviving the call; the other calls must return InvalidValue."""
    rows = {}
    for kind, label in BATCH_HANDLES.items():
        rows[kind] = {}
        for call, name in BATCH_HANDLE_CALLS.items():
            r = _spawn_probe(
                "ab_batch",
                {"op": "handle_probe", "handle": kind, "call": call, "path": path},
                "fastpath_strict",
            )
            rows[kind][call] = r
            what = f"hipFileBatchIO{name} on {label}"
            if r["hung"]:
                rec.regression(f"{what} did not return within {PROBE_TIMEOUT} s")
            elif r["crashed"]:
                rec.regression(f"{what} killed the process (signal {r['signal']}, exit {r['returncode']})")
            elif r.get("error") or r.get("setup_err"):
                rec.regression(f"{what} could not be probed: {r.get('error') or _name(r['setup_err'])}")
            elif call != "destroy" and hf.err_name(r.get("err") or 0) != INVALID:
                rec.regression(f"{what} returned {_name(r.get('err'))}, expected {INVALID}")
    rec.info("handle_probes", rows)


def _idle_status_probe(rec):
    """GetStatus(min_nr=1, timeout=NULL) on an idle batch, in its own process: the tutorial says
    the call blocks, and a blocked call must not sit on a batch that the worker then destroys."""
    idle = _spawn_probe("ab_batch", {"op": "idle_status"}, "fastpath_strict", IDLE_PROBE_TIMEOUT)
    rec.info("idle_null_timeout", idle)
    if idle["hung"]:
        rec.finding(
            "GetStatus with a NULL timeout on an idle batch blocks (the probe process was ended "
            f"after {IDLE_PROBE_TIMEOUT} s)"
        )
    elif idle["crashed"] or "elapsed_s" not in idle:
        rec.regression(f"GetStatus with a NULL timeout on an idle batch did not finish cleanly: {idle}")
    elif idle["elapsed_s"] < 1:
        rec.finding(
            f"GetStatus(min_nr=1, timeout=NULL) on an idle batch returns {_name(idle['err'])} "
            f"with {idle['events']} events after {idle['elapsed_s'] * 1e3:.2f} ms; the batch "
            "tutorial says 'A nullptr timeout blocks until at least min_nr events are available'"
        )


@pytest.mark.scenario("HF-AB-07")
@pytest.mark.p2
@pytest.mark.needs_fastpath
@pytest.mark.runtime.fast
def test_batch_limits(scratch, rec):  # noqa: C901
    """Capacity limits, BatchFull, argument validation of Submit and GetStatus, a submission
    with one bad entry, and destroyed / NULL handles; the file must stay unchanged."""
    path = _src(scratch, 2 * MiB, seed=26)
    res = _run("ab_batch", {"op": "limits", "path": path, "seed": 26}, "fastpath_strict")
    rec.info("result", {k: v for k, v in res.items() if k not in ("log", "pid")})
    setup = res["setup"]
    for cap, want in (
        ("0", INVALID),
        ("1", None),
        ("128", None),
        ("129", INVALID),
        ("1024", INVALID),
        ("4294967295", INVALID),
    ):
        got = hf.err_name(setup[cap]) if setup[cap] else None
        if got != want:
            rec.regression(f"hipFileBatchIOSetUp({cap}) returned {got or 'success'}, expected {want or 'success'}")
    full = res["capacity"]
    expect = {
        "submit_5_writes_into_4": BATCH_FULL,
        "submit_4": None,
        "submit_1_more_while_full": BATCH_FULL,
        "submit_1_after_reaping": None,
        "submit_128_in_one_call": None,
        "submit_129th": BATCH_FULL,
    }
    for key, want in expect.items():
        got = hf.err_name(full[key]) if full[key] else None
        if got != want:
            rec.regression(f"capacity: {key} returned {got or 'success'}, expected {want or 'success'}")
    if full["reaped_128"] != 128 or full["statuses_128"] != {"Complete": 128}:
        rec.regression(f"128 requests in one batch: {full['reaped_128']} events {full['statuses_128']}")
    if full["submit_1_after_completion_before_reaping"]:
        rec.finding(
            "Completed requests keep their batch slot until GetStatus reaps them: with 4 of 4 "
            "requests finished but not reaped, one more submission fails with "
            f"{_name(full['submit_1_after_completion_before_reaping'])}; the batch tutorial "
            "describes the capacity as 'the maximum number of requests that can be in flight'"
        )
    atom = res["atomic"]
    if hf.err_name(atom["submit_with_bad_opcode_entry"] or 0) != INVALID:
        rec.regression(f"a submission with one bad opcode returned {_name(atom['submit_with_bad_opcode_entry'])}")
    if atom["events_after_rejected_submit"]:
        rec.regression(f"a rejected submission still produced {atom['events_after_rejected_submit']} events")
    if atom["submit_8_after"] or atom["reaped_8"] != 8:
        rec.regression(f"the batch did not recover after a rejected submission: {atom}")
    bad = res["invalid_params"]
    for key in INVALID_PARAMS:
        if hf.err_name(bad[key]["err"] or 0) != INVALID:
            rec.regression(f"Submit with {key} returned {_name(bad[key]['err'])}, expected {INVALID}")
    if hf.err_name(bad["deregistered_file_handle"]["err"] or 0) != "HandleNotRegistered":
        rec.regression(f"Submit with a deregistered file handle: {_name(bad['deregistered_file_handle']['err'])}")
    for key in ("interior_buffer_pointer", "unregistered_device_buffer", "zero_size"):
        e = bad[key]
        want = 0 if key == "zero_size" else 4 * KiB
        if e["err"]:
            rec.info(f"refused_{key}", _name(e["err"]))
            continue
        if e["events"] != [["Complete", want]]:
            rec.regression(f"accepted {key}: events {e['events']}")
        land = e["landing"]
        if land["target_mismatch"] or land["bytes_changed_outside_target"]:
            rec.regression(f"accepted {key}: the read landed wrongly: {land}")
    if bad["flags_1"]["err"]:
        rec.finding(f"Submit refuses flags=1 ({_name(bad['flags_1']['err'])}); hipfile.h says the flags are unused")
    st = res["get_status"]
    for key in INVALID_STATUS:
        if hf.err_name(st[key] or 0) != INVALID:
            rec.regression(f"GetStatus with {key} returned {_name(st[key])}, expected {INVALID}")
    _idle_status_probe(rec)
    _batch_handle_probes(path, rec)
    bad_bytes, first = pattern.verify_file(path, 2 * MiB, 26, 0)
    if bad_bytes or os.path.getsize(path) != 2 * MiB:
        rec.regression(
            f"rejected and refused submissions changed the file: {bad_bytes} wrong bytes "
            f"(first at {first}), size {os.path.getsize(path)}"
        )


# --------------------------------------------------------------------------- HF-AB-08


def _segments(size, regions):
    """Complement of the (offset, size) regions within [0, size)."""
    out, cur = [], 0
    for off, n in sorted(regions):
        if off > cur:
            out.append((cur, off - cur))
        cur = max(cur, off + n)
    if cur < size:
        out.append((cur, size - cur))
    return out


@pytest.mark.scenario("HF-AB-08")
@pytest.mark.p2
@pytest.mark.parametrize(
    ("mode", "unaligned"),
    [
        pytest.param("fastpath_strict", False, marks=pytest.mark.needs_fastpath),
        ("auto", True),
        ("compat", True),
    ],
)
@pytest.mark.runtime.fast
def test_batch_mixed_files(mode, unaligned, scratch, rec):  # noqa: C901
    """One batch of 127 reads and writes interleaved over 8 files with 4 KiB .. 1 MiB requests
    (every fifth one unaligned outside strict mode) and a short read at end of file, submitted in
    three calls and polled with min_nr 8 and a 20 ms timeout: every event carries its cookie and
    byte count, and every byte of every file is what it should be."""
    files = []
    for i in range(8):
        p = os.path.join(scratch, f"f{i}.bin")
        pattern.write_pattern_file(p, 16 * MiB, 40 + i)
        files.append({"path": p, "seed": 40 + i, "size": 16 * MiB})
    res = _run("ab_batch", {"op": "mixed", "files": files, "requests": 127, "unaligned": unaligned}, mode)
    keep = (
        "requests",
        "submits",
        "events",
        "duplicates",
        "missing_count",
        "problem_count",
        "polls",
        "poll_timeouts",
        "max_poll_s",
        "short_poll_max_s",
        "statuses",
    )
    rec.info("result", {k: res[k] for k in keep})
    for i, e in enumerate(res["submits"]):
        if e:
            rec.regression(f"submission {i + 1} of 3 failed: {_name(e)}")
    if res["events"] != res["requests"] or res["missing_count"] or res["duplicates"]:
        rec.regression(
            f"{res['events']} events for {res['requests']} requests; missing {res['missing'][:5]}, "
            f"duplicated {res['duplicates'][:5]}"
        )
    for pr in res["problems"][:8]:
        rec.regression(f"event: {pr}")
    for e in res["poll_errors"]:
        rec.regression(f"GetStatus failed while polling: {e}")
    wrong = []
    for i, f in enumerate(files):
        regions = [(w["file_off"], w["size"]) for w in res["writes"] if w["file"] == i]
        for off, n in regions:
            bad, first = pattern.verify_file(f["path"], n, f["seed"] + 1000, off)
            if bad:
                wrong.append(f"file {i}: write at {off} ({n} B): {bad} wrong bytes (first at {first})")
        for off, n in _segments(f["size"], regions):
            bad, first = pattern.verify_file(f["path"], n, f["seed"], off)
            if bad:
                wrong.append(f"file {i}: {bad} bytes outside the writes changed (first at {first})")
        if os.path.getsize(f["path"]) != f["size"]:
            wrong.append(f"file {i} is now {os.path.getsize(f['path'])} bytes")
    for w in wrong[:10]:
        rec.regression(w)


# --------------------------------------------------------------------------- HF-AB-09


@pytest.mark.scenario("HF-AB-09")
@pytest.mark.p2
@pytest.mark.needs_fastpath
@pytest.mark.runtime.fast
def test_batch_cancel_and_timeout(scratch, rec):  # noqa: C901
    """Every fastpath call held 3 s by the shim; batches of 128 reads fill hipFile's thread
    pool, then a 128-read victim batch is canceled while its requests wait for a worker: pending
    requests report Canceled, running ones finish, short GetStatus timeouts return fewer events
    without error, a canceled batch is reusable, and Destroy with requests in flight is safe."""
    delay = 3.0
    path = _src(scratch, 4 * MiB, seed=27)
    log = _shim_log(scratch)
    res = _run(
        "ab_batch",
        {"op": "cancel", "path": path, "seed": 27, "delay_s": delay},
        "fastpath_strict",
        env=fault.env("delay", delay_us=int(delay * 1e6), log=log),
        timeout=900,
    )
    shim = fault.totals(log)
    rec.info("result", {k: v for k, v in res.items() if k not in ("log", "pid")})
    rec.info("shim", shim)
    v = res["victim"]
    if any(res["blocking_submit_errors"]) or v["submit_err"] or v["cancel_err"]:
        rec.regression(
            f"setup failed: blocking submits {res['blocking_submit_errors']}, victim submit "
            f"{_name(v['submit_err'])}, cancel {_name(v['cancel_err'])}"
        )
    if v["events"] != 128 or v["unique_cookies"] != 128:
        rec.regression(
            f"the canceled batch reported {v['events']} events ({v['unique_cookies']} cookies) for 128 requests"
        )
    if set(v["statuses"]) - {"Canceled", "Complete"}:
        rec.regression(f"the canceled batch reported statuses {v['statuses']}")
    if not v["statuses"].get("Canceled"):
        rec.regression(f"no pending request was canceled: {v['statuses']}")
    if {int(r) for r in v["canceled_rets"]} - {0}:
        rec.regression(f"canceled requests report byte counts {v['canceled_rets']}")
    if v["wrong_data"]:
        rec.regression(f"{v['wrong_data']} completed requests of the canceled batch returned wrong data")
    if v["first_poll"]["elapsed_s"] > 0.5:
        rec.regression(f"canceled requests were reported only after {v['first_poll']['elapsed_s']:.2f} s")
    tp = res["timeout_poll"]
    if tp["err"] or tp["events"] >= tp["min_nr"] or not 0.15 <= tp["elapsed_s"] <= 1.5:
        rec.regression(
            f"GetStatus(min_nr={tp['min_nr']}, timeout={tp['timeout_s']} s) on running requests "
            f"returned {_name(tp['err'])} with {tp['events']} events after {tp['elapsed_s']:.3f} s"
        )
    zp = res["zero_timeout_poll"]
    if zp["err"] or zp["elapsed_s"] > 0.1:
        rec.regression(f"GetStatus with a zero timeout: {_name(zp['err'])} after {zp['elapsed_s']:.3f} s")
    if res["cancel_running_batch_err"]:
        rec.regression(f"canceling a running batch failed: {_name(res['cancel_running_batch_err'])}")
    for b in res["blocking"]:
        ok = b["events"] == 128 and b["unique_cookies"] == 128 and not b["wrong_data"]
        allowed = {"Complete", "Canceled"} if b["cancel_requested"] else {"Complete"}
        if not ok or set(b["statuses"]) - allowed:
            rec.regression(f"blocking batch {b['batch']}: {b}")
    if res["victim_stray_events"]:
        rec.regression(f"the canceled batch produced {res['victim_stray_events']} more events later")
    ru = res["reuse_after_cancel"]
    if (
        ru["submit_err"]
        or ru["events"] != 16
        or ru["foreign_cookies"]
        or ru["wrong_data"]
        or ru["statuses"] != {"Complete": 16}
    ):
        rec.regression(f"reusing the canceled batch: {ru}")
    d = res["destroy_in_flight"]
    if d["submit_err"]:
        rec.regression(f"submitting to the batch that was destroyed in flight failed: {_name(d['submit_err'])}")
    for call in ("status_after", "cancel_after", "submit_after"):
        if hf.err_name(d[call] or 0) != INVALID:
            rec.regression(f"{call.replace('_', ' ')} destroy returned {_name(d[call])}")
    completed = sum(b["statuses"].get("Complete", 0) for b in res["blocking"])
    completed += v["statuses"].get("Complete", 0) + ru["statuses"].get("Complete", 0)
    if not completed <= shim["read_calls"] <= completed + 16:
        rec.regression(
            f"{shim['read_calls']} fastpath reads ran for {completed} completed requests and 16 "
            "destroyed in flight: canceled requests still moved data"
        )
    rec.kpi("ab09_cancel_us", round(v["cancel_s"] * 1e6, 1), "us", better="lower")
    rec.kpi("ab09_destroy_in_flight_s", round(d["destroy_s"], 3), "s", better="lower")
    rec.info(
        "semantics",
        {
            "canceled_pending": v["statuses"].get("Canceled", 0),
            "finished_running": v["statuses"].get("Complete", 0),
            "destroy_waits_for_running_s": round(d["destroy_s"], 2),
            "timeout_status_seen": any("Timeout" in b["statuses"] for b in res["blocking"]),
        },
    )


# --------------------------------------------------------------------------- HF-AB-10 / HF-AB-11
# The hipFile documentation says a fastpath runtime error of ENODEV or EREMOTEIO is retried on
# the fallback for sync, batch and async requests and that other errors fail immediately, and a
# request the fastpath cannot take fails in strict mode. Both are checked for the three request
# kinds with the same single-request worker.

KINDS = ("sync", "async", "batch")
REQ_SEED, REQ_WSEED = 31, 32
FAILOVER = (
    ()
    if _HARNESS_ERROR
    else tuple((e, e in fault.FALLBACK_ELIGIBLE) for e in (fault.ENODEV, fault.EREMOTEIO, fault.EIO, fault.EINVAL))
)
ALIGNMENT = (
    ("offset", {"file_offset": 777}),
    ("size", {"size": MiB + 1234}),
)


def _request(kind, scratch, mode, env, size=MiB, file_offset=0):
    """One read and one write of `kind` in a fresh worker process: the worker result and, per
    direction, whether the call reported success, whether the data is right (read: matches the
    pattern; write: the file holds the pattern) and whether nothing changed (read: buffer still
    holds its canary; write: the file is still empty)."""
    dst = os.path.join(scratch, f"req-{kind}.bin")
    _rm(dst)
    res = _run(
        "ab_batch" if kind == "batch" else "ab_async",
        {
            "op": "request",
            "kind": kind,
            "read_path": os.path.join(scratch, "req-src.bin"),
            "write_path": dst,
            "read_seed": REQ_SEED,
            "write_seed": REQ_WSEED,
            "size": size,
            "file_offset": file_offset,
        },
        mode,
        env=env,
        timeout=300,
    )
    r, w = res["read"], res["write"]
    exists = os.path.exists(dst)
    w_ok = (
        exists
        and os.path.getsize(dst) >= file_offset + size
        and pattern.verify_file(dst, size, REQ_WSEED, file_offset)[0] == 0
    )
    judged = {
        "read": {
            "claimed": r["claimed"],
            "ok": r["claimed"] and r["mismatch"] is None,
            "untouched": r["not_canary"] == 0,
        },
        "write": {
            "claimed": w["claimed"],
            "ok": w["claimed"] and w_ok,
            "untouched": not exists or os.path.getsize(dst) == 0,
        },
    }
    _rm(dst)
    return res, judged


def _brief(res, direction):
    return {k: v for k, v in res[direction].items() if k not in ("mismatch", "not_canary")}


@pytest.mark.scenario("HF-AB-10")
@pytest.mark.p2
@pytest.mark.needs_fastpath
@pytest.mark.parametrize(("errno_", "retried"), FAILOVER, ids=[errno.errorcode[e] for e, _ in FAILOVER])
@pytest.mark.runtime.fast
def test_fastpath_failover(errno_, retried, scratch, rec):
    """Every fastpath call fails with `errno_` (the shim's status mode): one read and one write
    per request kind, in the default mode. ENODEV and EREMOTEIO must be retried on the fallback
    and complete with the right data; any other errno must fail the request at once."""
    _src(scratch, 4 * MiB, REQ_SEED, name="req-src.bin")
    name = errno.errorcode[errno_]
    rows = []
    for kind in KINDS:
        log = _shim_log(scratch, f"failover-{kind}")
        res, j = _request(kind, scratch, "auto", fault.env("status", errno_=errno_, log=log))
        t = fault.totals(log)
        rows.append(
            {
                "kind": kind,
                "errno": name,
                "shim": t,
                "read": _brief(res, "read"),
                "write": _brief(res, "write"),
                "judged": j,
            }
        )
        label = f"{kind} request, every fastpath call failing with {name}"
        if not (t["read_injected"] and t["write_injected"]):
            rec.regression(
                f"{label}: the shim injected {t['read_injected']} read and "
                f"{t['write_injected']} write errors, so the request never reached the fastpath"
            )
            continue
        for d in ("read", "write"):
            if retried and not j[d]["ok"]:
                rec.regression(
                    f"{label}: the {d} was not retried on the fallback ({_brief(res, d)}); "
                    "hipFile retries ENODEV and EREMOTEIO on the fallback for sync, batch and "
                    "async requests"
                )
            if not retried and j[d]["claimed"]:
                rec.regression(
                    f"{label}: the {d} reported success although the fastpath failed with "
                    f"{name} ({_brief(res, d)}); only ENODEV and EREMOTEIO are retried on the "
                    "fallback, other errors fail immediately"
                )
            if not retried and not j[d]["claimed"] and not j[d]["untouched"]:
                rec.regression(
                    f"{label}: the {d} failed but changed the " f"{'destination buffer' if d == 'read' else 'file'}"
                )
        if not retried and kind == "async" and res["read"].get("result") == -5030:
            rec.finding(
                f"{label}: the async request reports the failure as {res['read']['result']} "
                f"({hf.err_name(5030)}) and loses the cause, while hipFileRead reports errno "
                f"{name} and the batch event reports -{errno_}"
            )
        if t["read_calls"] > 1 or t["write_calls"] > 1:
            rec.finding(
                f"{label}: the fastpath was called {t['read_calls']} times for the read and "
                f"{t['write_calls']} for the write, so a failed request was tried on the "
                "fastpath again"
            )
    rec.info("runs", rows)


@pytest.mark.scenario("HF-AB-11")
@pytest.mark.p2
@pytest.mark.needs_fastpath
@pytest.mark.parametrize(("what", "shape"), ALIGNMENT, ids=[w for w, _ in ALIGNMENT])
@pytest.mark.runtime.fast
def test_strict_mode_unaligned(what, shape, scratch, rec):
    """Strict mode (HIPFILE_ALLOW_COMPAT_MODE=false): an aligned read and write of each request
    kind succeed on the fastpath, and the same requests with an unaligned file offset or size
    fail without reaching the fastpath and without changing the buffer or the file."""
    _src(scratch, 4 * MiB, REQ_SEED, name="req-src.bin")
    rows = []
    for kind in KINDS:
        clog = _shim_log(scratch, f"align-control-{kind}")
        cres, c = _request(kind, scratch, "fastpath_strict", fault.env("off", log=clog))
        ulog = _shim_log(scratch, f"align-{what}-{kind}")
        ures, u = _request(kind, scratch, "fastpath_strict", fault.env("off", log=ulog), **shape)
        ccalls, ucalls = _calls(clog), _calls(ulog)
        rows.append(
            {
                "kind": kind,
                "unaligned": what,
                "control": {"calls": ccalls, "judged": c},
                "read": _brief(ures, "read"),
                "write": _brief(ures, "write"),
                "calls": ucalls,
                "judged": u,
            }
        )
        label = f"{kind} request with an unaligned {what} in strict mode"
        if not (c["read"]["ok"] and c["write"]["ok"]) or ccalls != (1, 1):
            rec.regression(
                f"{kind}: the aligned control request did not succeed on the fastpath in "
                f"strict mode (fastpath calls {ccalls}, read {_brief(cres, 'read')}, write "
                f"{_brief(cres, 'write')})"
            )
            continue
        for d in ("read", "write"):
            if u[d]["claimed"]:
                rec.regression(
                    f"{label}: the {d} reported success ({_brief(ures, d)}), but strict mode "
                    "must fail a request the fastpath cannot take"
                )
            elif not u[d]["untouched"]:
                rec.regression(
                    f"{label}: the {d} failed but changed the " f"{'destination buffer' if d == 'read' else 'file'}"
                )
        if ucalls != (0, 0):
            rec.regression(
                f"{label}: reached the fastpath ({ucalls[0]} reads, {ucalls[1]} writes), which "
                "does not support unaligned I/O"
            )
    rec.info("runs", rows)
