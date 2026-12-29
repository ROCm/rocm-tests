# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""hipFile observability and tooling.

The suite drives the two shipped command-line tools (``ais-stats`` and ``ais-check``), the three
statistics API levels (``hipFileGetStatsL1/L2/L3``) and the rocprofiler dispatch layer, and checks
that each reports what the application actually did.

A worker (``obs_stats``) performs a known number of bytes on each path -- synchronous, batch,
asynchronous and unaligned (fallback) -- into a chosen GPU's buffer, and returns both its own
byte tally and every field of the three statistics levels. The tests compare the two, drive
``ais-stats`` against the same live, killed and finished processes, check which GPU each path is
charged to, match the Level 3 GPU UUIDs against ``amd-smi``, sweep ``HIPFILE_STATS_LEVEL``, trace
a census of every public API under ``rocprofv3``, and exercise ``ais-check -q`` as a user and as
root.

A test fails (regression) when a tool or API misreports the I/O: bytes or op counts that disagree
with what the worker moved, I/O charged to a GPU that did not do it (or a GPU that did I/O missing
from a report), a documented-zero field that is non-zero, a profiler trace missing an API that was
called, or ``ais-check -q`` writing output or returning an exit code that contradicts its verdict.
"""

import contextlib
import json
import os
import select
import shutil
import signal
import sqlite3
import subprocess
import sys
import time

import pytest

try:
    from hftest import aistools, hip, hipfile as hf, runner

    _HARNESS_ERROR = ""
except (ImportError, OSError, RuntimeError, AttributeError) as exc:
    _HARNESS_ERROR = f"hipFile harness unavailable: {exc}"

pytestmark = [pytest.mark.skipif(bool(_HARNESS_ERROR), reason=_HARNESS_ERROR)]

_ROCM_PATH = hip.ROCM_PATH if not _HARNESS_ERROR else "/opt/rocm"
MiB = 1 << 20
AIS_STATS = os.path.join(_ROCM_PATH, "bin", "ais-stats")
AMD_SMI = os.path.join(_ROCM_PATH, "bin", "amd-smi")
ROCPROFV3 = shutil.which("rocprofv3") or os.path.join(_ROCM_PATH, "bin", "rocprofv3")

# Per-GPU Level 3 fields the header documents as "zero-filled". n_mmap and
# n_mmap_ok are not here: they carry the global buffer-registration count on every active GPU.
ZERO_L3 = [
    "read_utilization",
    "write_utilization",
    "n_p2p_reads",
    "n_p2p_writes",
    "n_dr_reads",
    "n_dr_writes",
    "n_sparse_regions",
    "n_inline_regions",
    "n_mmap_err",
    "n_mmap_free",
    "reg_bytes",
]


def _require_ok(result, message):
    assert result, message
    assert result["ok"], message


def _l1_zero_keys(l1):
    """Level 1 keys the header documents as zero-filled: the batch block and the per-second and
    deregister counters."""
    return [k for k in l1 if k.startswith("batch_")] + [
        "read_ops_per_sec",
        "write_ops_per_sec",
        "hdl_deregister_ops_ok",
        "hdl_deregister_ops_err",
        "buf_deregister_ops_ok",
        "buf_deregister_ops_err",
    ]


def _run(params, gpu=None, mode="auto", extra=None, timeout=300):
    return runner.run("obs_stats", params, mode=mode, gpu=gpu, env=extra, timeout=timeout)


def _save(tag, cmd, out, rc=None):
    """Keep a tool's raw output with the run's logs (HF_EVIDENCE copies them into logs/)."""
    path = os.path.join(runner.log_dir(), f"{tag}-{time.monotonic_ns()}.log")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("$ " + " ".join(str(c) for c in cmd) + f"\nrc={rc}\n" + (out or ""))


def _report_gpus(parsed):
    return sorted(g["index"] for g in parsed["gpus"])


def _report_fastpath_read(parsed):
    return aistools.totals(parsed).get("fastpath_read_bytes", 0)


def _launch(worker_params, extra_env=None, gpu=None, timeout=300):
    """Run obs_stats under ``ais-stats APP`` (launch mode). Returns (worker_result, parsed_report,
    rc): the tool duplicates stdout, so the combined output carries the worker's own JSON result
    line and then the ais-stats report."""
    env = runner.worker_env("auto", gpu, extra_env)
    app = [AIS_STATS, env.get("HFTEST_PYTHON") or sys.executable]
    app += [runner.worker_path("obs_stats"), "--params", json.dumps(worker_params)]
    p = subprocess.run(app, capture_output=True, text=True, env=env, timeout=timeout)
    level = env.get("HIPFILE_STATS_LEVEL", "unset")
    _save(
        "ais-stats-launch",
        [f"HIPFILE_STATS_LEVEL={level}", *app],
        p.stdout + p.stderr,
        p.returncode,
    )
    result, report = None, []
    for line in p.stdout.splitlines():
        if line.startswith("HFTEST_RESULT"):
            result = json.loads(line.split("HFTEST_RESULT", 1)[1])
        else:
            report.append(line)
    parsed = aistools.parse_ais_stats("\n".join(report))
    return result, parsed, p.returncode


# --------------------------------------------------------------------------- ais-stats


@pytest.mark.runtime.fast
@pytest.mark.needs_fastpath
@pytest.mark.scenario("ais-stats")
def test_ais_stats_attach_and_launch(rec, gpus, scratch):
    """ais-stats attach (-p), immediate (-i) and launch (APP) modes report the right bytes, only
    for the GPUs that did I/O, while the process is live and after it exits."""
    ctl = os.path.join(scratch, "ctl")
    os.makedirs(ctl)
    gpu = gpus[0]
    params = {
        "device": 0,
        "scratch": scratch,
        "ctl": ctl,
        "file_mib": 16,
        "phases": [
            {"dev": 0, "sync_mib": 4},
            {"hold": "h", "timeout": 180},
            {"dev": 0, "sync_mib": 4, "batch_mib": 4},
        ],
    }
    p = runner.spawn("obs_stats", params, mode="auto", gpu=gpu)
    try:
        snap = _wait_json(os.path.join(ctl, "h.pid"), os.path.join(ctl, "h.json"), p)
        with open(os.path.join(ctl, "h.pid")) as f:
            pid = int(f.read())

        # -i: a report from a process that is still running, reflecting the I/O so far.
        imm = aistools.ais_stats_attach(pid, immediate=True)
        _save("ais-stats-immediate", imm["cmd"], imm["stdout"] + imm["stderr"], imm["rc"])
        assert imm["rc"] == 0, f"ais-stats -p {pid} -i failed: {imm['stderr']}"
        imm_parsed = aistools.parse_ais_stats(imm["stdout"])
        imm_read = _report_fastpath_read(imm_parsed)

        # A blocking attach (no -i) returns only once the target exits.
        blk = subprocess.Popen(
            [AIS_STATS, "-p", str(pid)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        time.sleep(1.0)
        if blk.poll() is not None:
            rec.regression("ais-stats -p PID (no -i) returned before the target process exited")

        open(os.path.join(ctl, "h.go"), "w").close()
        res = runner.collect(p, timeout=120)
        p = None
        blk_out = blk.communicate(timeout=60)[0]
    finally:
        open(os.path.join(ctl, "h.go"), "w").close()
        if p is not None:
            runner.kill(p)
            p.wait()
            p.hf_log.close()

    assert res["ok"], res.get("error")
    _save("ais-stats-blocking", blk.args, blk_out, blk.returncode)
    final = res["stats"]["l1"]
    blk_parsed = aistools.parse_ais_stats(blk_out)
    final_read = _report_fastpath_read(blk_parsed)

    rec.info("immediate_read_bytes", imm_read)
    rec.info("blocking_read_bytes", final_read)
    rec.info("worker_final_read_bytes", final["read_bytes"])

    snap_read = snap["l1"]["read_bytes"]
    if imm_read != snap_read:
        rec.regression(
            f"ais-stats -i reported {imm_read} fastpath read bytes for a live process, but it had "
            f"read {snap_read} by then (hipFileGetStatsL1 inside the process)"
        )
    if final_read != final["read_bytes"]:
        rec.regression(
            f"ais-stats (blocking) reported {final_read} fastpath read bytes at exit, but the "
            f"process read {final['read_bytes']}"
        )
    if not imm_read < final_read:
        rec.regression(
            f"ais-stats -i ({imm_read} B) did not reflect less I/O than the final report "
            f"({final_read} B); -i is meant to be a live snapshot before more work ran"
        )
    for tag, parsed in (("-i", imm_parsed), ("final", blk_parsed)):
        if _report_gpus(parsed) != [0]:
            rec.regression(
                f"ais-stats {tag} report listed GPUs {_report_gpus(parsed)}; only GPU 0 did I/O "
                "(the tool documents 'Only GPUs that performed I/O operations appear')"
            )

    _launch_mode(rec, scratch, gpus)


def _launch_mode(rec, scratch, gpus):
    """ais-stats APPLICATION launches the app and reports at its exit. With every GPU visible and
    I/O on only some of them, the report must list exactly those; also note whether the tool passes
    the application's exit status on."""
    s2 = os.path.join(scratch, "launch")
    os.makedirs(s2)
    used = sorted({gpus[1], gpus[-1]}) if len(gpus) > 1 else [gpus[0]]
    params = {
        "device": used[0],
        "scratch": s2,
        "ctl": s2,
        "file_mib": 8,
        "exit_code": 3,
        "phases": [{"dev": d, "sync_mib": 3, "batch_mib": 2} for d in used],
    }
    result, parsed, rc = _launch(params, gpu=None if len(gpus) > 1 else gpus[0])
    _require_ok(result, "obs_stats under ais-stats launch mode did not produce a result")
    launch_read = _report_fastpath_read(parsed)
    worker_read = result["stats"]["l1"]["read_bytes"]
    rec.info("launch_report_read_bytes", launch_read)
    rec.info("launch_gpus_used", used)
    if launch_read != worker_read:
        rec.regression(
            f"ais-stats launch-mode report shows {launch_read} fastpath read bytes, the launched "
            f"app read {worker_read}"
        )
    # Each GPU section's I/O-size histogram must add up to that GPU's Level 3 bytes.
    per_gpu = []
    for g in parsed["gpus"]:
        slot = result["stats"]["l3"][str(g["index"])]
        tool_rd = g["bytes"]["fastpath_read"] + g["bytes"]["fallback_read"]
        tool_wr = g["bytes"]["fastpath_write"] + g["bytes"]["fallback_write"]
        if (tool_rd, tool_wr) != (slot["read_bytes"], slot["write_bytes"]):
            per_gpu.append(
                f"GPU {g['index']}: report read {tool_rd} write {tool_wr}, Level 3 read "
                f"{slot['read_bytes']} write {slot['write_bytes']}"
            )
    if per_gpu:
        rec.regression("ais-stats per-GPU sections disagree with Level 3: " + "; ".join(per_gpu))
    if rc != 3:
        rec.regression(
            f"ais-stats launch mode returned {rc} for an application that exited 3; it does not "
            "pass the application's exit status on, so CI that wraps a program in ais-stats loses "
            "the program's result"
        )


def _wait_json(pid_path, json_path, proc, timeout=120):
    deadline = time.monotonic() + timeout
    while not os.path.exists(json_path) or not os.path.exists(pid_path):
        if proc.poll() is not None:
            pytest.fail(f"obs_stats exited early: {runner.tail(proc.hf_log_path)}")
        if time.monotonic() > deadline:
            pytest.fail("obs_stats did not reach the hold point")
        time.sleep(0.05)
    with open(json_path) as f:
        return json.load(f)


def _read_pid(ctl, name):
    with open(os.path.join(ctl, name + ".pid")) as f:
        return int(f.read())


@pytest.mark.runtime.fast
@pytest.mark.needs_fastpath
@pytest.mark.scenario("ais-stats-edge")
def test_ais_stats_edge_cases(rec, gpus, scratch):
    """ais-stats with several clients on one process, a target killed mid-run, a target that has
    not made a hipFile call yet, PIDs that are not hipFile processes, the options in the other
    order, and the GPU name it prints under HIP_VISIBLE_DEVICES."""
    _clients_and_killed_target(rec, scratch, gpus[0])
    _attach_before_first_call(rec, scratch, gpus[0])
    _non_hipfile_targets(rec)
    if len(gpus) > 1:
        _remapped_gpu_name(rec, scratch, gpus[-1])


def _clients_and_killed_target(rec, scratch, gpu, n_clients=4):
    """Several blocking clients on one process, which is then SIGKILLed: every client must still
    report, and all must agree with the I/O done before the kill."""
    ctl = os.path.join(scratch, "kill")
    os.makedirs(ctl)
    params = {
        "device": 0,
        "scratch": ctl,
        "ctl": ctl,
        "file_mib": 8,
        "phases": [
            {"dev": 0, "sync_mib": 3},
            {"hold": "k", "timeout": 180},
            {"dev": 0, "sync_mib": 3},
        ],
    }
    p = runner.spawn("obs_stats", params, mode="auto", gpu=gpu)
    clients = []
    try:
        snap = _wait_json(os.path.join(ctl, "k.pid"), os.path.join(ctl, "k.json"), p)
        pid = _read_pid(ctl, "k")
        for _ in range(n_clients):
            clients.append(
                subprocess.Popen(
                    [AIS_STATS, "-p", str(pid)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
            )
        time.sleep(1.0)
        runner.kill(p)
        p.wait()
    finally:
        if p.poll() is None:
            runner.kill(p)
            p.wait()
        p.hf_log.close()
    outs = []
    for c in clients:
        try:
            outs.append((c.communicate(timeout=60)[0], c.returncode))
        except subprocess.TimeoutExpired:
            c.kill()
            outs.append((c.communicate()[0], None))
    for i, (o, rc) in enumerate(outs):
        _save(f"ais-stats-killed-target-client{i}", clients[i].args, o, rc)
    reads = [_report_fastpath_read(aistools.parse_ais_stats(o)) for o, _rc in outs]
    rcs = [rc for _o, rc in outs]
    want = snap["l1"]["read_bytes"]
    rec.info("killed_target_client_reads", reads)
    rec.info("killed_target_client_rcs", rcs)
    if any(rc != 0 for rc in rcs):
        rec.regression(
            f"{n_clients} ais-stats clients attached to a process that was then SIGKILLed exited "
            f"{rcs}; each should still print the statistics gathered before the kill"
        )
    elif len(set(reads)) != 1:
        rec.regression(f"{n_clients} ais-stats clients on one process reported different bytes")
    elif reads[0] != want:
        rec.regression(
            f"after SIGKILL, ais-stats reported {reads[0]} fastpath read bytes; the process had " f"read {want}"
        )


def _attach_before_first_call(rec, scratch, gpu, server_up_s=5.0):
    """-i on a process that has loaded hipFile but not called it yet. The statistics server starts
    on the first call, so the tool waits; once the server is up (the process then holds after its
    I/O) it must connect and report."""
    ctl = os.path.join(scratch, "pre")
    os.makedirs(ctl)
    params = {
        "device": 0,
        "scratch": ctl,
        "ctl": ctl,
        "file_mib": 8,
        "hold_before_open": "pre",
        "phases": [{"dev": 0, "sync_mib": 2}, {"hold": "post", "timeout": 180}],
    }
    p = runner.spawn("obs_stats", params, mode="auto", gpu=gpu)
    cli = None
    try:
        _wait_json(os.path.join(ctl, "pre.pid"), os.path.join(ctl, "pre.json"), p)
        t0 = time.monotonic()
        cli = subprocess.Popen(
            [AIS_STATS, "-p", str(_read_pid(ctl, "pre")), "-i"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        time.sleep(3.0)
        waited = cli.poll() is None
        open(os.path.join(ctl, "pre.go"), "w").close()
        snap = _wait_json(os.path.join(ctl, "post.pid"), os.path.join(ctl, "post.json"), p)
        try:
            out = cli.communicate(timeout=server_up_s)[0]
            connected = True
        except subprocess.TimeoutExpired:
            cli.kill()
            out = cli.communicate()[0]
            connected = False
        wall = time.monotonic() - t0
        open(os.path.join(ctl, "post.go"), "w").close()
        res = runner.collect(p, timeout=120)
        p = None
    finally:
        for name in ("pre", "post"):
            open(os.path.join(ctl, name + ".go"), "w").close()
        if p is not None:
            runner.kill(p)
            p.wait()
            p.hf_log.close()
        if cli is not None and cli.poll() is None:
            cli.kill()
            cli.wait()
    assert res["ok"], res.get("error")
    _save(
        "ais-stats-before-first-call",
        cli.args,
        f"returned after {wall:.1f} s\n" + out,
        cli.returncode,
    )
    reported = _report_fastpath_read(aistools.parse_ais_stats(out))
    rec.info(
        "pre_call_attach",
        {"seconds": round(wall, 1), "rc": cli.returncode, "reported_read_bytes": reported},
    )
    if not connected or cli.returncode != 0:
        rec.regression(
            f"ais-stats -p PID -i attached before the process's first hipFile call never reported "
            f"(rc {cli.returncode}), although the statistics server was up for {server_up_s:.0f} s "
            "afterwards"
        )
    elif waited:
        rec.finding(
            "ais-stats -p PID -i on a process that has not made its first hipFile call yet does "
            "not return: it retries until the process starts hipFile (the statistics server starts "
            f"lazily), then reports that instant ({reported} bytes read; the process went on to "
            f"read {snap['l1']['read_bytes']})"
        )
    _attach_short_lived(rec, scratch, gpu)


def _attach_short_lived(rec, scratch, gpu):
    """The same early -i attach to a process that exits right after its I/O. The client retries
    with a backoff 1 ms longer per attempt, so it may miss a short-lived statistics server; this
    is timing-dependent and only ever recorded as a finding."""
    ctl = os.path.join(scratch, "pre_short")
    os.makedirs(ctl)
    params = {
        "device": 0,
        "scratch": ctl,
        "ctl": ctl,
        "file_mib": 8,
        "hold_before_open": "pre",
        "phases": [{"dev": 0, "sync_mib": 2}],
    }
    p = runner.spawn("obs_stats", params, mode="auto", gpu=gpu)
    cli = None
    try:
        _wait_json(os.path.join(ctl, "pre.pid"), os.path.join(ctl, "pre.json"), p)
        cli = subprocess.Popen(
            [AIS_STATS, "-p", str(_read_pid(ctl, "pre")), "-i"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        time.sleep(3.0)
        t_release = time.monotonic()
        open(os.path.join(ctl, "pre.go"), "w").close()
        res = runner.collect(p, timeout=120)
        lived = time.monotonic() - t_release
        p = None
        out = cli.communicate(timeout=60)[0]
    finally:
        open(os.path.join(ctl, "pre.go"), "w").close()
        if p is not None:
            runner.kill(p)
            p.wait()
            p.hf_log.close()
        if cli is not None and cli.poll() is None:
            cli.kill()
            cli.wait()
    assert res["ok"], res.get("error")
    _save(
        "ais-stats-before-first-call-short",
        cli.args,
        f"target lived {lived:.2f} s\n" + out,
        cli.returncode,
    )
    rec.info("pre_call_attach_short", {"target_seconds": round(lived, 2), "rc": cli.returncode})
    if cli.returncode != 0:
        rec.finding(
            "an ais-stats -p PID -i client started before the process's first hipFile call never "
            f"connected to a process that then started hipFile, did its I/O and exited "
            f"{lived:.1f} s later: 'Failed to connect to target process.' (rc {cli.returncode}). "
            "The client retries with a backoff 1 ms longer per attempt (about 80 ms apart after "
            "3 s), so it can miss a short-lived statistics server"
        )


def _non_hipfile_targets(rec):
    """Targets that never serve statistics: a short-lived process, a long-lived one (PID 1), a PID
    that does not exist, a launched program that does not use hipFile, and the -i -p option
    order."""
    sl = subprocess.Popen(["sleep", "3"])
    t0 = time.monotonic()
    cmd = [AIS_STATS, "-p", str(sl.pid), "-i"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    short_wall = time.monotonic() - t0
    sl.wait()
    _save(
        "ais-stats-non-hipfile",
        cmd,
        f"waited {short_wall:.1f} s\n" + r.stdout + r.stderr,
        r.returncode,
    )
    rec.info("non_hipfile_short", {"rc": r.returncode, "seconds": round(short_wall, 1)})
    if r.returncode == 0:
        rec.regression("ais-stats -p on a process that never used hipFile returned 0")

    hung = False
    try:
        subprocess.run([AIS_STATS, "-p", "1", "-i"], capture_output=True, text=True, timeout=5)
    except subprocess.TimeoutExpired:
        hung = True
    _save("ais-stats-pid1", [AIS_STATS, "-p", "1", "-i"], f"still running after 5 s: {hung}\n")
    rec.info("pid1_immediate_hung", hung)
    if hung or short_wall > 2.0:
        rec.finding(
            "ais-stats -p PID -i does not fail fast on a process that does not use hipFile: it "
            f"retried for {short_wall:.1f} s until a 3 s 'sleep' exited and then printed 'Failed "
            "to connect to target process.'"
            + (", and against a long-lived process (PID 1) it never returns" if hung else "")
        )

    with open("/proc/sys/kernel/pid_max") as f:
        missing = int(f.read()) + 5
    t0 = time.monotonic()
    r = subprocess.run([AIS_STATS, "-p", str(missing), "-i"], capture_output=True, text=True)
    if r.returncode == 0 or time.monotonic() - t0 > 5:
        rec.regression(
            f"ais-stats -p on a nonexistent PID returned {r.returncode} after "
            f"{time.monotonic() - t0:.1f} s; it should fail at once"
        )

    cmd = [AIS_STATS, "true"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    _save("ais-stats-launch-non-hipfile", cmd, r.stdout + r.stderr, r.returncode)
    rec.info("launch_non_hipfile_rc", r.returncode)
    if r.returncode != 0:
        rec.finding(
            f"ais-stats true (launching a program that exits 0 without calling hipFile) exits "
            f"{r.returncode} with '{(r.stdout + r.stderr).strip()}': a CI step that wraps a "
            "program in ais-stats fails whenever that program takes a path without hipFile"
        )

    sl = subprocess.Popen(["sleep", "1"])
    cmd = [AIS_STATS, "-i", "-p", str(sl.pid)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    sl.wait()
    _save("ais-stats-swapped-options", cmd, r.stdout + r.stderr, r.returncode)
    msg = (r.stdout + r.stderr).strip().replace("\n", " ")
    rec.info("swapped_options", {"rc": r.returncode, "out": msg[:200]})
    if "Failed to launch -i" in msg:
        rec.regression(
            "ais-stats -i -p PID (options in the other order) is not parsed as attach mode: the "
            f"tool tries to launch a program called '-i' ('{msg[:120]}')"
        )


def _remapped_gpu_name(rec, scratch, phys):
    """Under HIP_VISIBLE_DEVICES=N the report must still let the reader tell which GPU it was."""
    s2 = os.path.join(scratch, "remap")
    os.makedirs(s2)
    params = {
        "device": 0,
        "scratch": s2,
        "ctl": s2,
        "file_mib": 8,
        "phases": [{"dev": 0, "sync_mib": 2}],
    }
    result, parsed, _rc = _launch(params, gpu=phys)
    _require_ok(result, "obs_stats under ais-stats launch mode did not produce a result")
    names = _report_gpus(parsed)
    rec.info("remapped_report_gpus", names)
    has_id = any(ident in parsed["raw"] for ident in _identity_strings(result))
    if names == [0] and not has_id:
        rec.finding(
            f"with HIP_VISIBLE_DEVICES={phys} the ais-stats report names the GPU 'GPU 0': it "
            "uses the process-local HIP ordinal and prints no UUID or PCI address, so a report "
            "alone cannot say which physical GPU did the I/O (Level 3 carries the UUID)"
        )


def _identity_strings(result):
    out = []
    for ident in result["identity"].values():
        out.append(ident["bdf"])
        out.append(_short_bdf(ident["bdf"]))
        out.append(_uuid_ascii(ident["uuid"]))
    return [s for s in out if s]


# --------------------------------------------------------------------------- Stats API levels


@pytest.mark.runtime.fast
@pytest.mark.needs_fastpath
@pytest.mark.scenario("stats-api")
def test_stats_levels_and_async_gap(rec, gpus, scratch):
    """Level 1, 2 and 3 agree with each other, with ais-stats and with the bytes the application
    moved (sync, batch and unaligned fallback I/O; async has its own test); documented zero-filled
    fields stay zero."""
    params = {
        "device": 0,
        "scratch": scratch,
        "ctl": scratch,
        "file_mib": 16,
        "phases": [{"dev": 0, "sync_mib": 6, "batch_mib": 4, "unaligned": 8}],
    }
    res = _run(params, gpu=gpus[0])
    assert res["ok"], res.get("error")
    st, ph = res["stats"], res["phases"][0]
    l1, l2b, l3b = st["l1"], st["l2_basic"], st["l3_basic"]

    # The three levels share the same Level 1 block.
    if l1 != l2b:
        rec.regression("hipFileGetStatsL2.basic differs from hipFileGetStatsL1: " + _diff(l1, l2b))
    if l1 != l3b:
        rec.regression("hipFileGetStatsL3.detailed.basic differs from hipFileGetStatsL1: " + _diff(l1, l3b))

    # Level 1 read_bytes must equal the sum of the per-GPU Level 3 read_bytes.
    l3_read = sum(st["l3"][str(i)]["read_bytes"] for i in range(hf.MAX_GPUS))
    if l1["read_bytes"] != l3_read:
        rec.regression(f"Level 1 read_bytes {l1['read_bytes']} != sum of Level 3 per-GPU read_bytes {l3_read}")

    # Application-reported bytes and ops (fio is not installed, so the worker's own tally of every
    # hipFile request it issued is the ground truth).
    app = {
        "read_bytes": sum(ph[k + "_read_bytes"] for k in ("sync", "batch", "unaligned", "async")),
        "read_ops": sum(ph[k + "_ops"] for k in ("sync", "batch", "unaligned", "async")),
        "write_bytes": ph["sync_write_bytes"],
        "write_ops": ph["sync_ops"],
    }
    got = {
        "read_bytes": l1["read_bytes"],
        "read_ops": l1["read_ops_ok"],
        "write_bytes": l1["write_bytes"],
        "write_ops": l1["write_ops_ok"],
    }
    rec.info("application_vs_counted", {"application": app, "counted": got})
    rec.kpi("counted_read_bytes", got["read_bytes"], "B")
    rec.kpi("application_read_bytes", app["read_bytes"], "B")
    rec.kpi("untracked_read_bytes", app["read_bytes"] - got["read_bytes"], "B", better="lower")
    _check_ais_stats_agreement(rec, scratch, gpus[0])
    if got != app:
        rec.regression(f"statistics {got} disagree with the I/O the application did {app}")

    # Unaligned reads must land on the POSIX fallback and bump the unaligned counter.
    g0 = st["l3"][str(0)]
    if ph["unaligned_ops"] and g0["n_posix_reads"] < ph["unaligned_ops"]:
        rec.regression(
            f"{ph['unaligned_ops']} unaligned reads were expected on the fallback, Level 3 shows "
            f"{g0['n_posix_reads']} POSIX reads on GPU 0"
        )
    rec.info("unaligned_reads_counted", g0["n_unaligned_reads"])

    _check_zero_filled(rec, st)
    _check_level_zero(rec, scratch, gpus[0])
    _check_levels(rec, scratch, gpus[0])


def _check_zero_filled(rec, st):
    nonzero_l1 = {k: st["l1"][k] for k in _l1_zero_keys(st["l1"]) if st["l1"][k]}
    if nonzero_l1:
        rec.finding(f"Level 1 fields documented as zero-filled are non-zero: {nonzero_l1}")
    if any(st["l2_read_hist"]) or any(st["l2_write_hist"]):
        rec.finding("Level 2 I/O-size histograms are documented as zero-filled but came back non-zero")
    bad = {}
    for i in range(hf.MAX_GPUS):
        g = st["l3"][str(i)]
        for k in ZERO_L3:
            if g[k]:
                bad[f"gpu{i}.{k}"] = g[k]
    if bad:
        rec.finding(f"Level 3 fields documented as zero-filled are non-zero: {bad}")


def _check_ais_stats_agreement(rec, scratch, gpu):
    """ais-stats (launch mode) must report the same counted bytes as the API. Returns what each
    saw, next to what the application read."""
    s2 = os.path.join(scratch, "agree")
    os.makedirs(s2)
    params = {
        "device": 0,
        "scratch": s2,
        "ctl": s2,
        "file_mib": 8,
        "phases": [{"dev": 0, "sync_mib": 4, "batch_mib": 2}],
    }
    result, parsed, _rc = _launch(params, gpu=gpu)
    _require_ok(result, "obs_stats under ais-stats launch mode did not produce a result")
    tool = aistools.totals(parsed)
    api = result["stats"]["l1"]
    ph = result["phases"][0]
    tool_read = tool.get("fastpath_read_bytes", 0) + tool.get("fallback_read_bytes", 0)
    tool_write = tool.get("fastpath_write_bytes", 0) + tool.get("fallback_write_bytes", 0)
    seen = {
        "ais_stats_read": tool_read,
        "api_read": api["read_bytes"],
        "application_read": ph["sync_read_bytes"] + ph["batch_read_bytes"] + ph["async_read_bytes"],
        "async_read": ph["async_read_bytes"],
    }
    rec.info("ais_stats_vs_api", seen)
    if tool_read != api["read_bytes"] or tool_write != api["write_bytes"]:
        rec.regression(
            f"ais-stats totals (read {tool_read}, write {tool_write}) disagree with the API "
            f"(read {api['read_bytes']}, write {api['write_bytes']}) for the same run"
        )
    tool_hist = any(
        any(v for row in g["tables"].get("IO Size Histogram", {}).values() for v in row) for g in parsed["gpus"]
    )
    api_hist = any(result["stats"]["l2_read_hist"]) or any(result["stats"]["l2_write_hist"])
    if tool_hist and not api_hist:
        rec.finding(
            "ais-stats prints a per-GPU I/O-size histogram from the library's shared statistics, "
            "but hipFileGetStatsL2 returns read_size_kb_hist/write_size_kb_hist zero-filled: the "
            "library has the data and the API does not expose it"
        )
    return seen


# (HIPFILE_STATS_LEVEL value, level the library should run at)
LEVELS = [(None, 1), ("1", 1), ("2", 2), ("3", 3), ("7", 3), ("off", 1)]


def _check_levels(rec, scratch, gpu):
    """The same workload at each HIPFILE_STATS_LEVEL: every level >= 1 counts the same bytes, and
    the level ais-stats shows is the one the variable selects."""
    seen = {}
    for value, _want in LEVELS:
        s2 = os.path.join(scratch, f"level_{value or 'unset'}")
        os.makedirs(s2)
        params = {
            "device": 0,
            "scratch": s2,
            "ctl": s2,
            "file_mib": 8,
            "phases": [{"dev": 0, "sync_mib": 2, "batch_mib": 2}],
        }
        result, parsed, _rc = _launch(params, {"HIPFILE_STATS_LEVEL": value}, gpu=gpu)
        _require_ok(result, f"obs_stats failed at HIPFILE_STATS_LEVEL={value}")
        st = result["stats"]
        seen[value] = {
            "level": parsed["global"].get("HipFile Stats Level"),
            "read_bytes": st["l1"]["read_bytes"],
            "write_bytes": st["l1"]["write_bytes"],
            "l3_read_bytes": st["l3"]["0"]["read_bytes"],
            "l2_hist": any(st["l2_read_hist"]) or any(st["l2_write_hist"]),
        }
    rec.info("stats_levels", {str(k): v for k, v in seen.items()})

    counted = {(v["read_bytes"], v["write_bytes"], v["l3_read_bytes"]) for v in seen.values()}
    if len(counted) != 1:
        rec.regression(
            "the same workload counted different bytes at different HIPFILE_STATS_LEVEL values " f"(>= 1): {seen}"
        )
    wrong = {str(k): seen[k]["level"] for k, want in LEVELS if seen[k]["level"] != want}
    if wrong:
        rec.regression(f"ais-stats showed an unexpected statistics level for {wrong}")
    if seen["off"]["level"] == 1 and seen["off"]["read_bytes"]:
        clamp = " values above 3 (e.g. 7) are silently clamped to 3;" if seen["7"]["level"] == 3 else ""
        rec.finding(
            "HIPFILE_STATS_LEVEL values that are not a decimal number (e.g. 'off') silently fall "
            f"back to the default level 1, so statistics stay on with no warning;{clamp} only 0 "
            "disables collection"
        )
    if all(not v["l2_hist"] for v in seen.values()) and len(counted) == 1:
        rec.finding(
            "HIPFILE_STATS_LEVEL 2 and 3 are accepted (ais-stats shows them) but collect nothing "
            "more than level 1: level 1 already fills the Level 3 per-GPU data and the "
            "Level 2 histograms stay zero-filled at every level. The environment-variable "
            "reference documents only 0 and 1; the troubleshooting guide suggests '1 or 2'"
        )


def _check_level_zero(rec, scratch, gpu):
    """HIPFILE_STATS_LEVEL=0 disables collection: every counter stays zero after real I/O."""
    s2 = os.path.join(scratch, "level0")
    os.makedirs(s2)
    params = {
        "device": 0,
        "scratch": s2,
        "ctl": s2,
        "file_mib": 8,
        "phases": [{"dev": 0, "sync_mib": 4, "batch_mib": 2}],
    }
    res = _run(params, gpu=gpu, extra={"HIPFILE_STATS_LEVEL": "0"})
    assert res["ok"], res.get("error")
    l1 = res["stats"]["l1"]
    rec.info("level0_read_bytes", l1["read_bytes"])
    if l1["read_bytes"] or l1["write_bytes"] or l1["read_ops_ok"]:
        rec.finding(
            f"HIPFILE_STATS_LEVEL=0 should disable statistics, but hipFileGetStatsL1 still "
            f"reported read_bytes={l1['read_bytes']} write_bytes={l1['write_bytes']}"
        )


def _diff(a, b):
    return ", ".join(f"{k}: {a[k]} vs {b[k]}" for k in a if a[k] != b.get(k))[:300]


# --------------------------------------------------------------------------- GPU UUID in L3


@pytest.mark.runtime.fast
@pytest.mark.needs_fastpath
@pytest.mark.scenario("gpu-uuid")
def test_gpu_uuid_in_l3(rec, gpus, scratch):
    """Each active GPU's Level 3 UUID matches amd-smi (by PCI address), every I/O path charges the
    GPU whose memory it moved, and an unavailable UUID is zero-filled while the I/O is still
    counted."""
    used = gpus[: min(len(gpus), 4)]
    params = {
        "device": used[0],
        "scratch": scratch,
        "ctl": scratch,
        "file_mib": 8,
        "phases": [{"dev": d, "sync_mib": 2} for d in used],
    }
    res = _run(params)  # all GPUs visible, real ordinals
    assert res["ok"], res.get("error")
    st, identity = res["stats"], res["identity"]

    active = [i for i in range(hf.MAX_GPUS) if st["l3"][str(i)]["n_total_reads"]]
    if sorted(active) != sorted(used):
        rec.regression(f"Level 3 shows I/O on GPUs {active}, the worker used {used}")
    if st["l3_num_gpus"] != len(used):
        rec.regression(f"Level 3 num_gpus is {st['l3_num_gpus']}, {len(used)} GPUs did I/O")

    smi = _amd_smi_gpus()
    if not smi:
        rec.finding("amd-smi is not available; Level 3 UUIDs were not cross-checked")
    else:
        _compare_uuids(rec, st, identity, used, smi)

    # Inactive slots are zero-filled.
    for i in range(hf.MAX_GPUS):
        if i not in used and any(bytes.fromhex(st["l3"][str(i)]["uuid"])):
            rec.regression(f"Level 3 slot {i} did no I/O but its UUID is not zero-filled")

    _uuid_unavailable(rec, scratch, used[0])


def _compare_uuids(rec, st, identity, used, smi):
    """Level 3 UUID against amd-smi, matched by PCI address (HIP and amd-smi number GPUs
    differently)."""
    mismatched, missing, renumbered, example = [], [], [], None
    for d in used:
        l3_uuid = _uuid_ascii(st["l3"][str(d)]["uuid"])
        bdf = identity[str(d)]["bdf"]
        g = smi.get(_short_bdf(bdf))
        rec.info(f"gpu{d}_uuid", {"l3": l3_uuid, "bdf": bdf, "amd_smi": g})
        if not g:
            missing.append(f"GPU {d} ({bdf})")
            continue
        if l3_uuid.lower() != g["serial"].lower():
            mismatched.append(f"GPU {d} ({bdf}): Level 3 {l3_uuid!r} vs amd-smi {g['serial']!r}")
        elif example is None:
            example = (d, l3_uuid, g)
        if g["index"] != d:
            renumbered.append(f"HIP {d} = amd-smi {g['index']}")
    if mismatched:
        rec.regression("Level 3 GPU UUID disagrees with amd-smi: " + "; ".join(mismatched))
    if missing:
        rec.finding("amd-smi does not list " + ", ".join(missing) + "; their UUIDs were not checked")
    if example and example[1].lower() != example[2]["uuid"].replace("-", "").lower():
        d, l3_uuid, g = example
        order = f"; HIP and amd-smi also number the GPUs differently ({', '.join(renumbered)})"
        rec.finding(
            f"the Level 3 uuid is the GPU's 16-character ASIC serial (GPU {d}: {l3_uuid!r} = "
            f"amd-smi asic_serial), not the uuid amd-smi prints ({g['uuid']!r}), so tools must "
            "join on the serial and the PCI address" + (order if renumbered else "")
        )


def _uuid_unavailable(rec, scratch, gpu):
    shim = _build_uuid_shim(scratch)
    if not shim:
        rec.finding("could not build the UUID shim (no working C compiler); zero-fill case not exercised")
        return
    rec.emulated("a GPU that cannot report a UUID: hipDeviceGetUuid forced to fail (LD_PRELOAD)")
    s2 = os.path.join(scratch, "nouuid")
    os.makedirs(s2)
    params = {
        "device": 0,
        "scratch": s2,
        "ctl": s2,
        "file_mib": 8,
        "phases": [{"dev": 0, "sync_mib": 2}],
    }
    res = _run(params, gpu=gpu, extra={"LD_PRELOAD": shim, "HF_UUID_FAIL": "all"})
    assert res["ok"], res.get("error")
    slot = res["stats"]["l3"]["0"]
    if any(bytes.fromhex(slot["uuid"])):
        rec.regression(f"hipDeviceGetUuid failed, Level 3 UUID should be zero-filled but is {slot['uuid']}")
    if not slot["n_total_reads"]:
        rec.regression("I/O was not counted when the GPU UUID was unavailable")


def _uuid_ascii(hexstr):
    """A HIP device UUID is 16 ASCII hex characters; Level 3 returns the raw bytes as hex."""
    with contextlib.suppress(ValueError, UnicodeDecodeError):
        s = bytes.fromhex(hexstr).decode("ascii")
        if s.isprintable():
            return s
    return hexstr


def _short_bdf(bdf):
    """09:00.0 from 0000:09:00.0."""
    return bdf.split(":", 1)[1] if bdf.count(":") == 2 else bdf


def _amd_smi_gpus():
    """{short_bdf: {"index", "uuid", "serial" (asic_serial without 0x)}} from amd-smi."""
    out = {}
    with contextlib.suppress(Exception):
        lst = json.loads(subprocess.check_output([AMD_SMI, "list", "--json"], text=True))
        asic = json.loads(subprocess.check_output([AMD_SMI, "static", "--asic", "--json"], text=True))
        asic = asic.get("gpu_data", asic) if isinstance(asic, dict) else asic
        serial = {g["gpu"]: g["asic"]["asic_serial"] for g in asic}
        for g in lst:
            s = serial.get(g["gpu"], "")
            out[_short_bdf(g["bdf"])] = {
                "index": g["gpu"],
                "uuid": g.get("uuid", ""),
                "serial": s[2:] if s.lower().startswith("0x") else s,
            }
    return out


def _build_uuid_shim(out_dir):
    """Compile the LD_PRELOAD shim into the run's scratch directory; None if that is not possible."""
    src = os.path.join(os.path.dirname(os.path.dirname(__file__)), "workers", "uuid_fail.c")
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
    if not cc:
        return None
    out = os.path.join(out_dir, "libuuid_fail.so")
    cmd = [cc, "-O2", "-fPIC", "-shared", "-o", out, src, "-ldl"]
    built = subprocess.run(cmd, capture_output=True, text=True)
    _save("uuid-shim-build", cmd, built.stdout + built.stderr, built.returncode)
    return out if built.returncode == 0 else None


# --------------------------------------------------------------------------- Profiler interception


@pytest.mark.runtime.fast
@pytest.mark.needs_fastpath
@pytest.mark.scenario("profiler")
def test_profiler_interception(rec, gpus, scratch):
    """Every public hipFile API called by a census worker appears in a rocprofv3 trace."""
    if not os.access(ROCPROFV3, os.X_OK):
        pytest.skip("rocprofv3 not installed")
    prof = os.path.join(scratch, "prof")
    env = runner.worker_env("auto", gpus[0], None)
    params = {"device": 0, "scratch": scratch}
    cmd = [
        ROCPROFV3,
        "--hipfile-trace",
        "-d",
        prof,
        "-o",
        "run",
        "--",
        env.get("HFTEST_PYTHON") or sys.executable,
        runner.worker_path("obs_census"),
        "--params",
        json.dumps(params),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600, cwd=scratch)
    result = None
    for line in out.stdout.splitlines():
        if line.startswith("HFTEST_RESULT"):
            result = json.loads(line.split("HFTEST_RESULT", 1)[1])
    _require_ok(result, f"census worker failed under rocprofv3:\n{out.stdout[-2000:]}")
    called = result["called"]
    counts = result["counts"]

    db = _find(prof, ".db")
    if not db:
        rec.regression(
            "rocprofv3 --hipfile-trace produced no results database; its output formats other than "
            "the default rocpd drop hipFILE traces"
        )
        return
    traced = _traced_apis(db)
    _save(
        "rocprofv3-hipfile-trace",
        cmd,
        "--- traced hipFile API regions (name calls) ---\n"
        + "\n".join(f"{n} {c}" for n, c in sorted(traced.items()))
        + "\n--- called by obs_census, in order ---\n"
        + "\n".join(called)
        + "\n--- rocprofv3 stderr (tail) ---\n"
        + out.stderr[-4000:],
        out.returncode,
    )
    rec.kpi("traced_api_count", len(traced))
    rec.info("apis_called", len(called))
    missing = sorted({n for n in called if n not in traced})
    if missing:
        rec.regression(
            f"rocprofv3 --hipfile-trace missed {len(missing)} hipFile APIs that were called: " + ", ".join(missing)
        )
    short = {n: (counts[n], traced[n]) for n in counts if n in traced and traced[n] < counts[n]}
    if short:
        rec.regression(f"rocprofv3 traced fewer calls than were made (made, traced): {short}")
    _check_csv_drops_hipfile(rec, scratch, env, params)


def _check_csv_drops_hipfile(rec, scratch, env, params):
    """The CSV output format is documented to drop hipFILE traces; confirm and record it."""
    prof = os.path.join(scratch, "prof_csv")
    cmd = [
        ROCPROFV3,
        "--hipfile-trace",
        "--output-format",
        "csv",
        "-d",
        prof,
        "-o",
        "run",
        "--",
        env.get("HFTEST_PYTHON") or sys.executable,
        runner.worker_path("obs_census"),
        "--params",
        json.dumps(params),
    ]
    with contextlib.suppress(subprocess.SubprocessError, OSError):
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600, cwd=scratch)
        files = sorted(os.path.relpath(os.path.join(b, f), prof) for b, _d, fs in os.walk(prof) for f in fs)
        _save(
            "rocprofv3-csv",
            cmd,
            "files: " + ", ".join(files) + "\n" + r.stderr[-4000:],
            r.returncode,
        )
    if not _find(prof, "hipfile_api_trace.csv"):
        rec.finding(
            "rocprofv3 --output-format csv writes no hipFILE trace file; hipFILE tracing needs the "
            "default rocpd (.db) output, as the tool warns"
        )


def _traced_apis(db):
    """{API name: calls} for the hipFile API regions in a rocpd database."""
    con = sqlite3.connect(db)
    try:
        rows = con.execute("select name, count(*) from regions where category like 'HIPFILE%' group by name").fetchall()
    finally:
        con.close()
    return dict(rows)


def _find(root, suffix):
    for base, _dirs, files in os.walk(root):
        for f in files:
            if f.endswith(suffix):
                return os.path.join(base, f)
    return None


# --------------------------------------------------------------------------- ais-check quiet mode


@pytest.mark.runtime.fast
@pytest.mark.parametrize("who", ["user", "root"])
@pytest.mark.scenario("ais-check")
def test_ais_check_quiet(rec, env_info, who):
    """ais-check -q writes nothing and its exit code matches the full run's capability verdict, as
    a regular user and as root."""
    if who == "root" and not env_info.get("sudo"):
        pytest.skip("needs passwordless sudo")
    as_root = who == "root"
    quiet = aistools.ais_check(args=("-q",), as_root=as_root)
    full = aistools.ais_check(args=(), as_root=as_root)
    for tag, r in (("quiet", quiet), ("full", full)):
        _save(f"ais-check-{who}-{tag}", r["cmd"], r["stdout"] + r["stderr"], r["rc"])
    comps = full["parsed"]["components"]
    expect_rc = 0 if all(comps.get(c) for c in aistools.COMPONENTS) else 1
    rec.info("rc", {"quiet": quiet["rc"], "full": full["rc"]})
    rec.info("components", comps)

    # The SR-IOV warning is printed even in quiet mode; only that line is allowed.
    text = quiet["stdout"] + quiet["stderr"]
    leftover = [ln for ln in text.splitlines() if ln.strip() and "WARNING" not in ln]
    if leftover:
        rec.regression(f"ais-check -q ({who}) printed non-warning output: " + " | ".join(leftover[:3]))
    if quiet["rc"] != full["rc"]:
        rec.regression(f"ais-check -q ({who}) exit code {quiet['rc']} differs from the full run's " f"{full['rc']}")
    if full["rc"] != expect_rc:
        rec.regression(
            f"ais-check ({who}) exited {full['rc']} but printed components {comps}; it should " f"exit {expect_rc}"
        )
    if any("WARNING" in ln for ln in text.splitlines()):
        rec.finding(
            "ais-check -q still prints the SR-IOV warning, so 'no output' holds only on hosts " "without a VF GPU"
        )


@pytest.mark.runtime.fast
@pytest.mark.needs_fastpath
@pytest.mark.scenario("concurrency")
def test_stats_concurrent_threads(rec, gpus, scratch):
    """8 threads issuing synchronous I/O at once: L1, L3 and ais-stats must not lose updates."""
    s = os.path.join(scratch, "concurrent")
    os.makedirs(s)
    params = {
        "device": 0,
        "scratch": s,
        "ctl": s,
        "file_mib": 16,
        "phases": [{"dev": 0, "sync_mib": 16, "threads": 8}],
    }
    res, parsed, _rc = _launch(params, gpu=gpus[0])
    _require_ok(res, "concurrent obs_stats worker failed")

    want_bytes = 16 * MiB
    want_ops = 16
    l1 = res["stats"]["l1"]
    l3_0 = res["stats"]["l3"]["0"]
    totals = aistools.totals(parsed)
    rec.info(
        "concurrent_l1",
        {
            "read_bytes": l1["read_bytes"],
            "write_bytes": l1["write_bytes"],
            "read_ops_ok": l1["read_ops_ok"],
            "write_ops_ok": l1["write_ops_ok"],
        },
    )
    rec.info("concurrent_ais_stats", totals)

    for label, got, want in (
        ("L1 read_bytes", l1["read_bytes"], want_bytes),
        ("L1 write_bytes", l1["write_bytes"], want_bytes),
        ("L1 read_ops_ok", l1["read_ops_ok"], want_ops),
        ("L1 write_ops_ok", l1["write_ops_ok"], want_ops),
        ("L3[0] read_bytes", l3_0["read_bytes"], want_bytes),
        ("L3[0] write_bytes", l3_0["write_bytes"], want_bytes),
        ("ais-stats fastpath_read_bytes", totals.get("fastpath_read_bytes", 0), want_bytes),
        ("ais-stats fastpath_write_bytes", totals.get("fastpath_write_bytes", 0), want_bytes),
    ):
        if got != want:
            rec.regression(f"8-thread concurrent sync I/O: {label} was {got}, expected {want}")


@pytest.mark.runtime.fast
@pytest.mark.needs_fastpath
@pytest.mark.scenario("fallback")
def test_stats_fallback_share(rec, gpus, scratch):
    """Aligned workload with and without HIPFILE_FORCE_COMPAT_MODE=true: 0% vs 100% fallback."""
    want_bytes = 4 * MiB
    results = {}
    for mode_name, extra_env in (
        ("fastpath", {"HIPFILE_FORCE_COMPAT_MODE": "false"}),
        ("compat", {"HIPFILE_FORCE_COMPAT_MODE": "true"}),
    ):
        s = os.path.join(scratch, f"fallback_{mode_name}")
        os.makedirs(s)
        params = {
            "device": 0,
            "scratch": s,
            "ctl": s,
            "file_mib": 4,
            "phases": [{"dev": 0, "sync_mib": 4}],
        }
        res, parsed, _rc = _launch(params, extra_env=extra_env, gpu=gpus[0])
        _require_ok(res, f"obs_stats failed in {mode_name} mode")
        results[mode_name] = (res["stats"]["l3"]["0"], aistools.totals(parsed))

    fp_l3, fp_tot = results["fastpath"]
    cp_l3, cp_tot = results["compat"]
    rec.info("fastpath_totals", fp_tot)
    rec.info("compat_totals", cp_tot)

    if fp_tot.get("fastpath_read_bytes", 0) != want_bytes or fp_tot.get("fallback_read_bytes", 0) != 0:
        rec.regression(
            f"fastpath run expected {want_bytes} fastpath and 0 fallback read bytes in ais-stats, got {fp_tot}"
        )
    if fp_l3.get("n_posix_reads", 0) != 0 or fp_l3.get("n_posix_writes", 0) != 0:
        rec.regression(
            f"fastpath run expected 0 L3 POSIX ops, got n_posix_reads={fp_l3.get('n_posix_reads')}, "
            f"n_posix_writes={fp_l3.get('n_posix_writes')}"
        )
    if cp_tot.get("fallback_read_bytes", 0) != want_bytes or cp_tot.get("fastpath_read_bytes", 0) != 0:
        rec.regression(
            f"compat run expected {want_bytes} fallback and 0 fastpath read bytes in ais-stats, got {cp_tot}"
        )
    if cp_l3.get("n_posix_reads", 0) != 4 or cp_l3.get("n_posix_writes", 0) != 4:
        rec.regression(
            f"compat run expected 4 L3 POSIX reads and 4 writes, got n_posix_reads={cp_l3.get('n_posix_reads')}, "
            f"n_posix_writes={cp_l3.get('n_posix_writes')}"
        )


@pytest.mark.runtime.fast
@pytest.mark.needs_fastpath
@pytest.mark.scenario("dead-pid")
def test_ais_stats_dead_pid(rec, gpus, scratch):
    """After SIGKILL of a target with a live stats server, the socket is gone and ais-stats fails promptly."""
    ctl = os.path.join(scratch, "dead_pid")
    os.makedirs(ctl)
    params = {
        "device": 0,
        "scratch": ctl,
        "ctl": ctl,
        "file_mib": 4,
        "phases": [
            {"dev": 0, "sync_mib": 2},
            {"hold": "d", "timeout": 120},
        ],
    }
    p = runner.spawn("obs_stats", params, mode="auto", gpu=gpus[0])
    try:
        _wait_json(os.path.join(ctl, "d.pid"), os.path.join(ctl, "d.json"), p)
        pid = _read_pid(ctl, "d")
        runner.kill(p)
        p.wait(timeout=15)
    finally:
        if p.poll() is None:
            runner.kill(p)
            p.wait(timeout=15)
        p.hf_log.close()

    sock_name = f"@AISSTATS{pid:08x}"
    try:
        with open("/proc/net/unix", encoding="utf-8", errors="replace") as f:
            unix_table = f.read()
    except OSError:
        unix_table = ""
    if sock_name in unix_table:
        rec.regression(f"abstract socket {sock_name} is still present in /proc/net/unix after SIGKILL")

    t0 = time.perf_counter()
    try:
        out = subprocess.run(
            [AIS_STATS, "-p", str(pid), "-i"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        elapsed = time.perf_counter() - t0
        _save("ais-stats-dead-pid", [AIS_STATS, "-p", str(pid), "-i"], out.stdout + out.stderr, out.returncode)
        rec.info("dead_pid_attach", {"pid": pid, "rc": out.returncode, "elapsed_s": round(elapsed, 3)})
        if out.returncode == 0:
            rec.regression(f"ais-stats -p {pid} -i succeeded (rc=0) on a SIGKILLed process")
    except subprocess.TimeoutExpired:
        rec.regression(f"ais-stats -p {pid} -i hung (>10 s) on a SIGKILLed process")


@pytest.mark.runtime.fast
@pytest.mark.needs_fastpath
@pytest.mark.scenario("profiler-overhead")
def test_profiler_overhead(rec, gpus, scratch):
    """Compare median I/O time with and without rocprofv3 --hipfile-trace and record overhead as KPI."""
    if not os.access(ROCPROFV3, os.X_OK):
        pytest.skip("rocprofv3 not installed")

    runs = 3
    want_bytes = 8 * MiB
    env = runner.worker_env("auto", gpus[0], None)

    def _params(tag):
        s = os.path.join(scratch, f"prof_{tag}")
        os.makedirs(s)
        return {
            "device": 0,
            "scratch": s,
            "ctl": s,
            "file_mib": 8,
            "phases": [{"dev": 0, "sync_mib": 8}],
        }

    def _run_traced(tag):
        out_dir = os.path.join(scratch, f"prof_out_{tag}")
        os.makedirs(out_dir)
        params = _params(f"traced_{tag}")
        cmd = [
            ROCPROFV3,
            "--hipfile-trace",
            "-d",
            out_dir,
            "--",
            env.get("HFTEST_PYTHON") or sys.executable,
            runner.worker_path("obs_stats"),
            "--params",
            json.dumps(params),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, env=env, cwd=scratch)
        if proc.returncode != 0:
            rec.regression(f"rocprofv3 overhead run {tag} exited {proc.returncode}: {proc.stderr[-400:]}")
            return None
        res = None
        for ln in proc.stdout.splitlines():
            if ln.startswith("HFTEST_RESULT"):
                res = json.loads(ln.split("HFTEST_RESULT", 1)[1])
        _require_ok(res, f"traced obs_stats run {tag} produced no result")
        if res["stats"]["l1"]["read_bytes"] != want_bytes or res["stats"]["l1"]["write_bytes"] != want_bytes:
            rec.regression(f"traced run {tag} moved unexpected bytes: {res['stats']['l1']}")
        if not _find(out_dir, ".db"):
            rec.regression(f"rocprofv3 overhead run {tag} produced no .db trace file")
        return res["phases"][0]["sync_seconds"]

    def _run_plain(tag):
        res = _run(_params(f"plain_{tag}"), gpu=gpus[0])
        _require_ok(res, f"plain obs_stats run {tag} failed")
        return res["phases"][0]["sync_seconds"]

    # One unmeasured run of each kind keeps cold-start cost out of the medians.
    _run_plain("warmup")
    if _run_traced("warmup") is None:
        return
    plain_times = [_run_plain(i) for i in range(runs)]
    traced_times = [_run_traced(i) for i in range(runs)]
    if None in traced_times:
        return

    plain_med = sorted(plain_times)[runs // 2]
    traced_med = sorted(traced_times)[runs // 2]
    overhead_pct = ((traced_med - plain_med) / plain_med * 100.0) if plain_med > 0 else 0.0
    rec.kpi("profiler_plain_median_s", round(plain_med, 4), "s")
    rec.kpi("profiler_traced_median_s", round(traced_med, 4), "s")
    rec.kpi("profiler_overhead_pct", round(overhead_pct, 1), "%")


# --------------------------------------------------------------------------- negative scenarios

ATTACH_LIMIT_S = 10  # ais-stats documents no bound; a healthy attach takes about 20 ms
HIPFILE_INVALID_VALUE = 5022

# Opens the driver and runs the statements in argv[1] with the library as ``lib``.
_HIPFILE_SNIPPET = """
import ctypes, os, sys, time
lib = ctypes.CDLL(sys.argv[2])
opened = lib.hipFileDriverOpen()
exec(sys.argv[1])
"""


def _hipfile_cmd(statements):
    lib = os.path.join(_ROCM_PATH, "lib", "libhipfile.so")
    return [sys.executable, "-c", _HIPFILE_SNIPPET, statements, lib]


@contextlib.contextmanager
def _target(cmd, timeout=ATTACH_LIMIT_S):
    """Start a process that prints ``READY <pid>``, yield it, and kill it on exit (SIGKILL also ends
    a stopped process)."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        ready, _, _ = select.select([proc.stdout], [], [], timeout)
        if not ready:
            pytest.fail(f"target did not print READY within {timeout}s")
        line = proc.stdout.readline()
        if not line.startswith("READY"):
            proc.kill()
            rest, _ = proc.communicate(timeout=5)
            pytest.fail(f"target failed to start: {line}{rest}")
        yield proc
    finally:
        proc.kill()
        proc.communicate()


def _hold_target():
    return _target(_hipfile_cmd("print('READY', os.getpid(), flush=True); time.sleep(60)"))


def _fake_peer(mode):
    return _target([sys.executable, runner.worker_path("fake_stats_peer"), mode])


def _expect_attach_error(rec, pid, target):
    """ais-stats -p PID -i must report an error in bounded time: no hang, no crash, no success."""
    cmd = [AIS_STATS, "-p", str(pid), "-i"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=ATTACH_LIMIT_S)
    except subprocess.TimeoutExpired:
        _save("ais-stats-negative", cmd, f"{target}: killed after {ATTACH_LIMIT_S} s\n")
        rec.regression(f"ais-stats -p PID -i hung (>{ATTACH_LIMIT_S} s) against {target}")
        return
    _save("ais-stats-negative", cmd, f"{target}\n" + out.stdout + out.stderr, out.returncode)
    if out.returncode < 0:
        rec.regression(f"ais-stats crashed with signal {-out.returncode} against {target}")
    elif out.returncode == 0:
        first = " | ".join(out.stdout.splitlines()[:2])
        rec.regression(f"ais-stats exited 0 against {target} and printed: {first}")


@pytest.mark.runtime.fast
@pytest.mark.scenario("malformed-peer")
@pytest.mark.parametrize(
    "mode",
    [
        "close",
        "short_header",
        "no_fd",
        "non_memfd",
        "memfd_empty",
        "memfd_short",
        "memfd_corrupt",
        "wrong_version",
    ],
)
def test_ais_stats_malformed_peer(rec, mode):
    """A statistics server that answers with malformed data gets an error, not a crash or a report."""
    rec.emulated("a hipFile process with a broken statistics server (workers/fake_stats_peer.py)")
    with _fake_peer(mode) as peer:
        _expect_attach_error(rec, peer.pid, f"a malformed statistics peer ({mode})")


@pytest.mark.runtime.fast
@pytest.mark.scenario("stalled-target")
@pytest.mark.parametrize("mode", ["sigstop", "stall"])
def test_ais_stats_stalled_target(rec, mode):
    """ais-stats -i returns in bounded time when the target is stopped or never answers."""
    if mode == "sigstop":
        with _hold_target() as proc:
            proc.send_signal(signal.SIGSTOP)
            _expect_attach_error(rec, proc.pid, "a SIGSTOPped hipFile process")
    else:
        rec.emulated("a statistics server that accepts and never answers (fake_stats_peer.py)")
        with _fake_peer(mode) as peer:
            _expect_attach_error(rec, peer.pid, "a statistics peer that never answers")


@pytest.mark.runtime.fast
@pytest.mark.scenario("killed-target")
def test_ais_stats_target_sigkill(rec):
    """A blocking ais-stats -p PID returns, without crashing, once its idle target is SIGKILLed."""
    with _hold_target() as proc:
        cmd = [AIS_STATS, "-p", str(proc.pid)]
        cli = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            time.sleep(1.0)
            assert cli.poll() is None, "ais-stats returned before the target was killed"
            proc.kill()
            out = cli.communicate(timeout=ATTACH_LIMIT_S)[0]
            _save("ais-stats-target-sigkill", cmd, out, cli.returncode)
            if cli.returncode != 0:
                rec.regression(f"ais-stats -p PID exited {cli.returncode} after the target's SIGKILL")
        except subprocess.TimeoutExpired:
            rec.regression(f"ais-stats -p PID hung (>{ATTACH_LIMIT_S} s) after the target's SIGKILL")
        finally:
            if cli.poll() is None:
                cli.kill()
                cli.communicate()


@pytest.mark.runtime.fast
@pytest.mark.scenario("stats-api-null")
@pytest.mark.parametrize("level", [1, 2, 3])
def test_stats_api_null_pointer(rec, level):
    """hipFileGetStatsL1/L2/L3 reject a NULL output pointer with hipFileInvalidValue."""
    api = f"hipFileGetStatsL{level}"
    cmd = _hipfile_cmd(f"print(opened, lib.{api}(None))")
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if out.returncode != 0:
        rec.regression(f"{api}(NULL) ended the process with {out.returncode}: {out.stderr[-300:]}")
        return
    opened, err = map(int, out.stdout.split()[-2:])
    assert opened == 0, f"hipFileDriverOpen returned {opened}"
    if err != HIPFILE_INVALID_VALUE:
        rec.regression(f"{api}(NULL) returned {err}, expected {HIPFILE_INVALID_VALUE}")


@pytest.mark.runtime.fast
@pytest.mark.scenario("invalid-env")
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("HIPFILE_STATS_LEVEL", "-1"),
        ("HIPFILE_STATS_LEVEL", "99"),
        ("HIPFILE_STATS_LEVEL", ""),
        ("HIPFILE_MAX_GPUS", "0"),
        ("HIPFILE_MAX_GPUS", "-1"),
        ("HIPFILE_MAX_GPUS", "abc"),
        ("HIPFILE_MAX_GPUS", "999999"),
        ("HIPFILE_ROCPROFILER_REGISTER", "-1"),
        ("HIPFILE_ROCPROFILER_REGISTER", "abc"),
    ],
)
def test_invalid_observability_env(rec, name, value):
    """An invalid observability setting does not break driver open, a statistics read or close."""
    cmd = _hipfile_cmd(
        "buf = ctypes.create_string_buffer(65536); "
        "print(opened, lib.hipFileGetStatsL1(buf), lib.hipFileDriverClose())"
    )
    env = {**os.environ, "HIPFILE_STATS_LEVEL": "3", name: value}
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60, env=env)
    except subprocess.TimeoutExpired:
        rec.regression(f"{name}={value!r}: driver open, statistics read or close hung (>60 s)")
        return
    if out.returncode != 0:
        rec.regression(f"{name}={value!r} ended the process with {out.returncode}: {out.stderr[-300:]}")
        return
    codes = [int(c) for c in out.stdout.split()[-3:]]
    if any(codes):
        rec.regression(f"{name}={value!r}: open, GetStatsL1 and close returned {codes}, expected 0")
