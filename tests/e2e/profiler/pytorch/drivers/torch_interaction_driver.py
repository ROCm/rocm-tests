# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# ruff: noqa: C901 - the checks of each configuration stay in one function, in the order the scenario defines

"""PyTorch interaction probe: does the profiler change how PyTorch's own runtime machinery behaves?

The profiler interaction probe case covers what the profiler changes in the HIP runtime (PyTorch inherits that). This
test covers what PyTorch
builds on top and a C++ program never exercises (torch_interaction.py, one self-checking case per process): the
DataLoader's dead-worker detection (SIGCHLD handler) and torchrun's SIGTERM forwarding (signal handlers), Inductor
autotuning in child processes, the caching allocator's cross-stream block reuse (record_stream + event queries),
expandable segments (virtual-memory allocations), CUDA-graph capture and reduce-overhead, a recompilation (new code
object) while another stream runs, torch.cuda.Event timing, two GPU faults (device_fault: a read of freed device
memory, a real memory fault; device_trap: an out-of-range index_select, a kernel assert that traps), free device memory,
and three overlap cases (two streams, copy during compute, PyTorch's stream pool) that show execution changes within
HIP's guarantees.

Every case runs without a profiler (the reference), then under each mode. A case FAILS in a mode when its result is
wrong, it hangs or crashes, or its behaviour differs from the reference in a way a program may rely on; differences
within what HIP promises are reported as CHANGE. Under torch.profiler a fault case must also stop the profiler without
raising the fault a second time and write its trace. On its own, without any mode: a CPU-only torch.profiler
left running at exit (no fault) must exit 0, ROCM_TEST_PROFILER_REPEATS times (default 8; the known exit crash hits
about one run in four).
Failures that match a known finding are tagged with it. Before a hung run is killed, and before processes a run left
running are, the thread stacks of its fork children (processes named like their parent) are recorded (gdb); a hang or a
child left running is the known fork-handler deadlock only when such a stack is inside rocprofiler-sdk's fork handler.

  python3 torch_interaction_driver.py <out_dir> <python>
Environment: ROCR_VISIBLE_DEVICES, ROCPROFV3, ROCM_TEST_PROFILER_INTERACTION_MODES /
ROCM_TEST_PROFILER_INTERACTION_CASES
(comma lists), ROCM_TEST_PROFILER_REPEATS, ROCM_TEST_PROFILER_KEEP_OUTPUTS=1 (keep each run's directory).
"""

import contextlib
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

from _driver_common import checked_keys, clock_gap_tag, hw_supports, log, no_core, parse_case as parse, setup, verdict
import attach_session  # the node helper's (PROFILER_TEST_NODE_HELPER on sys.path)
import stacks  # the node helper's

OUT = Path(sys.argv[1])
WORKLOAD = Path(__file__).resolve().parent / "torch_interaction.py"
PY = sys.argv[2] if len(sys.argv) > 2 else sys.executable
RPV3 = os.environ.get("ROCPROFV3") or shutil.which("rocprofv3") or "rocprofv3"
TEST = setup("rpo_361_pytorch_interaction")

MODES = {  # mode: (rocprofv3 options or None, environment)
    "none": (None, {}),
    "attach_ready": (None, {"ROCP_TOOL_ATTACH": "1"}),
    # attach-ready, and rocprofv3 --attach --kernel-trace after GPU start-up, before the case body (attach session)
    "attach": (None, {}),
    "tprof": (None, {"TORCH_INTERACTION_TPROF": "1"}),
    "kernel": (["--kernel-trace"], {}),
    "kernel_nosig": (["--kernel-trace", "--disable-signal-handlers"], {}),
    "sys": (["--sys-trace"], {}),
    "hip_runtime": (["--hip-runtime-trace"], {}),
    "pmc": (["--pmc", "SQ_WAVES"], {}),
    "pcs": (
        [
            "--pc-sampling-beta-enabled",
            "--pc-sampling-unit",
            "time",
            "--pc-sampling-method",
            "host_trap",
            "--pc-sampling-interval",
            "1000",
        ],
        {},
    ),
}
LEGACY = {"attach_ready", "sys", "hip_runtime", "pmc", "pcs"}
INLINE = {"kernel", "kernel_nosig"}
SIGNAL_MODES = {"kernel", "sys", "hip_runtime", "pmc", "pcs"}  # rocprofv3 with its signal handlers
CASE_ENV = {
    "autotune_subproc": {"TORCHINDUCTOR_AUTOTUNE_IN_SUBPROC": "1"},
    "expandable_segments": {"PYTORCH_HIP_ALLOC_CONF": "expandable_segments:True"},
}
FAULT_CASES = ("device_fault", "device_trap")
LEFT_RUNNING = "cpu_profiler_left_running"
KNOWN = {  # (case, check): (modes, finding)
    ("torchrun_sigterm", "worker_handler_not_run"): (SIGNAL_MODES, "signal_handlers_replaced"),
    # profile.__exit__ re-raises the sticky HIP error from synchronize(), Kineto is never stopped, no trace, and the
    # profiler left registered crashes the process at exit (~ProfilerStateBase); also with no fault at all
    (LEFT_RUNNING, "crash_at_exit"): ({"none"}, "tprof_fault_stop_raises"),
}
# A known-defect key for a code-object load that waits for unrelated running kernels under the inline queue path. Not
# used until the issue is filed: until then the check fails as new.
CODE_OBJECT_LOAD_KEY = "code_object_load_waits"
CODE_OBJECT_LOAD_KEY_FILED = False
if CODE_OBJECT_LOAD_KEY_FILED:
    KNOWN[("recompile_running", "load_waits_for_other_kernels")] = (INLINE, CODE_OBJECT_LOAD_KEY)
for _c in FAULT_CASES:
    KNOWN[(_c, "hang")] = (INLINE, "fault_exit_hang")  # completion-monitor drain after a GPU fault
    for _k in ("fault_handling_changed", "profiler_stop_raised", "tprof_no_trace_after_fault", "crash_at_exit"):
        KNOWN[(_c, _k)] = ({"tprof"}, "tprof_fault_stop_raises")
for _c in (
    "loader_worker_death",
    "autotune_subproc",
    "alloc_stream_reuse",
    "expandable_segments",
    "graph_capture",
    "recompile_running",
    "event_timing",
    "device_fault",
    "device_trap",
    "memory_headroom",
    "stream_overlap",
    "copy_overlap",
    "stream_pool",
):
    KNOWN[(_c, "attach_refused")] = ({"attach"}, "pytorch_no_attach_thread")  # Kineto keeps attach support off
    KNOWN[(_c, "attach_support_missing")] = ({"attach_ready", "attach"}, "pytorch_no_attach_thread")
# Fixed defects: the same symptom again is reported as a new defect (a regression) under the fixed defect's name.
FIXED = {
    ("loader_worker_death", "hang"): (
        {"pmc"},
        "pmc_forked_worker_exit_hang (forked workers hung at exit under --pmc in older builds)",
    )
}
FORK_CHILD_CHECKS = {"hang", "child_left_running", "compile_worker_left"}
ROCPROFV3_MODES = {m for m, (p, _) in MODES.items() if p}
for _c in ("autotune_subproc", "graph_capture", "recompile_running", "torchrun_sigterm"):
    KNOWN[(_c, "rocpd_write_failed")] = (ROCPROFV3_MODES, "shared_output_database")
    KNOWN[(_c, "compile_worker_left")] = (ROCPROFV3_MODES, "shared_output_database")  # also from the shared -o file
# KFD offers only the PC-sampling configuration of a session another process on the node holds: refused up front
PCS_REFUSED = "PC sampling configuration is not supported on any of the agents"
CHANGE_ONLY = {
    "serialized": "HIP does not guarantee that kernels on different streams run at the same time",
    "copy_not_overlapped": "HIP does not guarantee that a copy overlaps a kernel",
    "false_stream_dependency": "HIP maps streams to a shared pool of hardware queues; independence is not guaranteed",
    "less_device_memory": "the profiler's own buffers",
    "event_timing_changed": "timing",
    "slow_worker_death_detection": "latency",
    "slow_exit_after_fault": "latency",
    "slow_shutdown": "latency",
}


def _pgid(pid):
    try:
        return os.getpgid(pid)
    except OSError:
        return -1


def _alive(pid):
    """False for zombies: in a container, exited children of a dead parent stay unreaped under PID 1."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def _left(pgid):
    return [
        int(x.name)
        for x in Path("/proc").iterdir()
        if x.name.isdigit() and _pgid(int(x.name)) == pgid and _alive(int(x.name))
    ]


def fork_child_stacks(pgid, prefix, limit=2):
    """Stacks of the run's live fork children (a process of the group named like its parent), before they are killed."""
    kids = [x for x in _left(pgid) if x != pgid and stacks.comm(x) == stacks.comm(stacks.ppid(x))]
    return [stacks.record(x, prefix) for x in kids[:limit]]


def _kill_group(p, grace=15, prefix=None):
    """Processes of the run still alive `grace` seconds after it ended (children may still be finalizing)."""
    end = time.time() + grace
    left = _left(p.pid)
    while left and time.time() < end:
        time.sleep(0.5)
        left = _left(p.pid)
    _kill_group.stacks = [stacks.record(x, prefix) for x in left[:2]] if left and prefix else []
    names = []
    for pid in left[:3]:
        with contextlib.suppress(OSError):
            names.append(Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()[:200].strip())
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(p.pid, signal.SIGKILL)
    _kill_group.names = names
    return len(left)


def base_env(case, mode):
    return dict(
        os.environ,
        HSA_DISABLE_COREDUMP_ON_EXCEPTION="1",
        PYTHONDONTWRITEBYTECODE="1",
        TORCHINDUCTOR_CACHE_DIR=str(OUT / "inductor"),
        TRITON_CACHE_DIR=str(OUT / "triton"),
        **CASE_ENV.get(case, {}),
        **MODES[mode][1],
    )


def prefix(mode, d):
    p = MODES[mode][0]
    return [RPV3, *p, "-d", str(d), "-o", "run", "--log-level", "warning", "--"] if p else []


def drop(d):
    if os.environ.get("ROCM_TEST_PROFILER_KEEP_OUTPUTS") != "1":
        shutil.rmtree(d, ignore_errors=True)


def run_case(case, mode, rep=None):
    name = case if rep is None else f"{case}_{rep}"
    d = OUT / mode / name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    if case == "torchrun_sigterm":
        return run_torchrun(mode, d)
    cmd = [*prefix(mode, d / "rp"), PY, str(WORKLOAD), case, str(d / "app")]
    limit = 180 if case in FAULT_CASES or case == LEFT_RUNNING else 900  # the reference ends in ~2 s
    if mode == "attach":
        r = attach_session.run_with_attach(
            cmd, base_env(case, mode), d, RPV3, ["--kernel-trace"], timeout=limit, preexec_fn=no_core
        )
        (OUT / mode / f"{name}.log").write_text(r["txt"] + "\n==== attacher ====\n" + r.get("attacher_txt", ""))
        if r["attach_status"] is None and re.search(r"^sudo: ", r["txt"], re.M):
            verdict("INFRA_ERROR", {"reason": "sudo_failed_during_the_run", "case": case})
        drop(d)
        return dict(
            rc=r["rc"],
            wall=r["wall"],
            kv=parse(r["txt"]),
            left=0,
            left_cmds=[],
            log=r["txt"],
            attach_status=r["attach_status"],
            attach_msg=r["attach_msg"],
            detach_ok=r["detach_ok"],
            session_kernels=sum(r["kernels"].values()),
        )
    t0 = time.time()
    p = subprocess.Popen(
        cmd,
        env=base_env(case, mode),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
        preexec_fn=no_core,
    )
    recs = []
    try:
        txt, _ = p.communicate(timeout=limit)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        recs = fork_child_stacks(p.pid, OUT / mode / name)
        os.killpg(p.pid, signal.SIGKILL)
        txt, _ = p.communicate()
        rc = 124
    wall = time.time() - t0
    left = _kill_group(p, prefix=OUT / mode / name)
    recs += _kill_group.stacks
    (OUT / mode / f"{name}.log").write_text(txt)
    drop(d)
    kv = parse(txt)
    return dict(
        rc=rc,
        wall=wall,
        kv=kv,
        left=left,
        left_cmds=list(getattr(_kill_group, "names", [])),
        log=txt,
        pcs_refused=rc != 0 and not kv and PCS_REFUSED in txt,
        stacks=recs,
    )


def run_torchrun(mode, d):
    """torchrun with one worker doing GPU work; SIGTERM to torchrun; the worker must run its own handler and exit."""
    app = d / "app"
    app.mkdir(parents=True, exist_ok=True)
    port = str(29500 + os.getpid() % 2000)
    cmd = [PY, "-m", "torch.distributed.run", "--nproc_per_node", "1", "--master_port", port, "--no-python"]
    cmd += [*prefix(mode, d / "rp"), PY, str(WORKLOAD), "torchrun_child", str(app)]
    t0 = time.time()
    p = subprocess.Popen(
        cmd,
        env=base_env("torchrun_sigterm", mode),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
        preexec_fn=no_core,
    )
    ready = False
    while time.time() - t0 < 180 and p.poll() is None:
        if (app / "ready_0").exists():
            ready = True
            break
        time.sleep(0.5)
    t_sig = time.time()
    if ready:
        time.sleep(1)
        p.send_signal(signal.SIGTERM)
    try:
        txt, _ = p.communicate(timeout=90)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        txt, _ = p.communicate()
        rc = 124
    shutdown = time.time() - t_sig
    left = _kill_group(p, grace=30)
    (OUT / mode / "torchrun_sigterm.log").write_text(txt)
    kv = parse(txt)
    kv.update(ready=str(int(ready)), shutdown_s=f"{shutdown:.1f}")
    drop(d)
    return dict(rc=rc, wall=time.time() - t0, kv=kv, left=left, log=txt)


def num(kv, k, default=0.0):
    try:
        return float(kv.get(k, default))
    except ValueError:
        return default


def changes(case, ref, got, mode):
    r, g = ref["kv"], got["kv"]
    out = []
    if case == "torchrun_sigterm":
        if g.get("ready") != "1":
            return [("worker_never_ready", f"rc{got['rc']}")]
        if got["rc"] == 124:
            out.append(("hang", "torchrun did not exit within 90 s of SIGTERM"))
        if g.get("got_signal") != "15" and r.get("got_signal") == "15":
            out.append(
                (
                    "worker_handler_not_run",
                    f"the worker's SIGTERM handler did not run (rc{got['rc']}); without " f"a profiler it does",
                )
            )
        if got.get("left"):
            out.append(("child_left_running", f"{got['left']} process(es) left"))
        if num(g, "shutdown_s") > num(r, "shutdown_s") + 20:
            out.append(("slow_shutdown", f"{g.get('shutdown_s')} s to shut down (reference {r.get('shutdown_s')} s)"))
        return out
    if mode == "attach" and got.get("attach_status") not in (0, None):
        out.append(("attach_refused", f"status {got['attach_status']}: {got.get('attach_msg', '')}"))
    elif mode == "attach" and got.get("attach_status") is None:
        out.append(("attach_not_reached", "the case never reached its attach point"))
    elif mode == "attach" and got.get("detach_ok") is False:
        out.append(("detach_failed", "rocprofv3 did not report a successful detach from the live process"))
    if mode in ("attach_ready", "attach") and g.get("attach_thread", "1") == "0":
        out.append(("attach_support_missing", "ROCP_TOOL_ATTACH=1 but no rocp-bg-attach thread in the process"))
    if (
        case in FAULT_CASES
        and (got["rc"] in (3, 124) or "hang_at" in g)
        and ("hang_at" in g or g.get("raised", "-") == "-")
    ):
        return [*out, ("hang_before_error", g.get("hang_at", f"rc{got['rc']}: the error never reached Python"))]
    if got["rc"] in (3, 124) or "hang_at" in g:
        return [*out, ("hang", g.get("hang_at", f"rc{got['rc']}"))]
    if "SQLite3 error" in got.get("log", "") and got["rc"] != 0:
        return [
            (
                "rocpd_write_failed",
                f"rc{got['rc']}: rocprofv3 aborted the application writing its database (child "
                f"processes of the run write the same -o file)",
            )
        ]
    if got.get("left"):
        cmds = " | ".join(got.get("left_cmds", []))
        chk = "compile_worker_left" if "compile_worker" in cmds and MODES[mode][0] else "child_left_running"
        out.append((chk, f"{got['left']} process(es) of the run still alive 15 s after it ended: {cmds}"))
    if case in FAULT_CASES:
        if got["rc"] == 124:
            return [
                (
                    "hang",
                    f"the error reached Python (raised={g.get('raised', '-')}) but the process did not end "
                    f"within 180 s (reference {ref['wall']:.0f} s)",
                )
            ]
        if mode == "tprof" and g:
            if g.get("tprof_stop_raised", "-") != "-":
                out.append(
                    (
                        "profiler_stop_raised",
                        f"torch.profiler's stop raised {g['tprof_stop_raised']} after the fault "
                        f"had been reported by the failing call (raised={g.get('raised', '-')})",
                    )
                )
            if g.get("tprof_trace") != "written":
                out.append(
                    (
                        "tprof_no_trace_after_fault",
                        f"no torch.profiler trace written (tprof_trace="
                        f"{g.get('tprof_trace', '-')}, export raised "
                        f"{g.get('tprof_export_raised', '-')})",
                    )
                )
        crashed = got["rc"] < 0 and ref["rc"] >= 0 and g.get("ok") == "1"
        if crashed:
            out.append(
                (
                    "crash_at_exit",
                    f"signal {-got['rc']} after the case reported its result (reference " f"rc{ref['rc']})",
                )
            )
        same = (got["rc"] == ref["rc"]) or (got["rc"] != 0 and ref["rc"] != 0)
        if (not same and not crashed) or g.get("raised", "-") != r.get("raised", "-"):
            out.append(
                (
                    "fault_handling_changed",
                    f"rc{got['rc']} raised={g.get('raised', '-')} (reference rc{ref['rc']} "
                    f"raised={r.get('raised', '-')})",
                )
            )
        if got["wall"] > ref["wall"] + 30:
            out.append(("slow_exit_after_fault", f"{got['wall']:.0f} s to end (reference {ref['wall']:.0f} s)"))
        return out
    if got["rc"] not in (0, 1) or not g:
        out.append(("crash", f"rc{got['rc']}" + (f" (signal {-got['rc']})" if got["rc"] < 0 else "")))
        return out
    if mode == "tprof" and num(g, "tprof_gpu_events") == 0 and g.get("alloc") != "skipped_apu":
        out.append(("tprof_gpu_empty", "torch.profiler recorded no GPU events"))
    if mode == "tprof" and g.get("tprof_stop_raised", "-") != "-":
        out.append(("profiler_stop_raised", f"torch.profiler's stop raised {g['tprof_stop_raised']}"))
    if case == "loader_worker_death":
        if g.get("raised") != "worker_exited":
            out.append(("loader_death_not_reported", f"raised={g.get('raised')}"))
        elif num(g, "detect_s") > num(r, "detect_s") + 10:
            out.append(("slow_worker_death_detection", f"{g.get('detect_s')} s (reference {r.get('detect_s')} s)"))
    elif case == "alloc_stream_reuse" and num(g, "wrong") > 0:
        out.append(("early_block_reuse", f"{g.get('wrong')} of {g.get('iterations')} consumer results wrong"))
    elif case == "autotune_subproc" and num(g, "children_alive") > num(r, "children_alive"):
        out.append(("child_left_running", f"{g.get('children_alive')} autotune children alive after compile"))
    elif case == "graph_capture" and g.get("ok") != "1":
        out.append(("graph_capture_wrong", f"graph={g.get('graph')} reduce_overhead={g.get('reduce_overhead')}"))
    elif case == "recompile_running":
        delay = num(g, "compile_busy_ms") - num(g, "compile_idle_ms")
        delay0 = num(r, "compile_busy_ms") - num(r, "compile_idle_ms")
        if delay > delay0 + 1000:
            out.append(
                (
                    "load_waits_for_other_kernels",
                    f"first call of a new shape took {delay:.0f} ms longer while another "
                    f"stream ran a {g.get('side_kernel_ms')} ms kernel (reference "
                    f"{delay0:.0f} ms)",
                )
            )
    elif case == "event_timing":
        ratio = num(g, "event_ms") / max(num(r, "event_ms"), 1e-6)
        if ratio < 0.8 or ratio > 1.25:
            out.append(("event_timing_changed", f"{g.get('event_ms')} ms (reference {r.get('event_ms')} ms)"))
    elif case == "memory_headroom":
        if g.get("alloc") == "oom":
            out.append(("oom", f"allocating free - 4 GiB failed (free {g.get('free_gib')} GiB)"))
        if num(g, "free_gib") < num(r, "free_gib") - 1:
            out.append(("less_device_memory", f"{g.get('free_gib')} GiB free (reference {r.get('free_gib')} GiB)"))
    elif case == "stream_overlap" and g.get("concurrent") == "0" and r.get("concurrent") == "1":
        out.append(("serialized", f"two streams {g.get('two_ms')} ms, one {g.get('one_ms')} ms"))
    elif case == "copy_overlap" and num(g, "overlap") < 0.3 and num(r, "overlap") >= 0.6:
        out.append(("copy_not_overlapped", f"overlap {g.get('overlap')} (reference {r.get('overlap')})"))
    elif case == "stream_pool" and num(g, "short_streams_done_early") < num(r, "short_streams_done_early"):
        out.append(
            (
                "false_stream_dependency",
                f"{g.get('short_streams_done_early')} of 8 short streams finished while the "
                f"long kernel ran (reference {r.get('short_streams_done_early')})",
            )
        )
    if g.get("ok") == "0" and not out:
        out.append(("wrong_result", " ".join(f"{k}={v}" for k, v in g.items() if k != "ok")))
    return out


def known_tag(case, check, mode, kv, recs=()):
    """Finding a check matches, or "". A refused attach is the known defect only when the process has no attach thread
    (Kineto's
    rocprofiler_configure turned attach support off); a refusal with the thread present has another cause. A hang or a
    process left running is the fork-handler deadlock only when a recorded fork child's stack shows it."""
    if check in FORK_CHILD_CHECKS and stacks.fork_handler(recs):
        return "fork_handler_deadlock"
    k = KNOWN.get((case, check))
    tag = (k[1] if k and mode in k[0] else "") or clock_gap_tag(check, mode)
    if check == "attach_refused" and kv.get("attach_thread") != "0":
        return ""
    return tag


def bad_reference(case, r):
    """Why the run without a profiler cannot serve as the reference, or ""."""
    kv = r["kv"]
    if case in FAULT_CASES:  # its exit code after the fault differs between builds; the error must reach Python
        return "" if r["rc"] not in (3, 124) and "hang_at" not in kv and kv.get("ok") == "1" else f"rc{r['rc']}"
    if case == "torchrun_sigterm":
        return "" if kv.get("got_signal") == "15" else f"rc{r['rc']} got_signal={kv.get('got_signal', '-')}"
    return "" if r["rc"] == 0 and kv.get("ok") == "1" else f"rc{r['rc']} ok={kv.get('ok', '-')}"


def left_running_checks(runs):
    """The CPU-only profiler left running at exit, no fault: every run must exit 0 after it reported."""
    ok = [x for x in runs if x["kv"].get("ok") == "1"]
    if len(ok) != len(runs):
        return [("workload_failed", f"{len(runs) - len(ok)} of {len(runs)} runs did not report their result")]
    bad = [x["rc"] for x in ok if x["rc"] != 0]
    if not bad:
        return []
    return [
        (
            "crash_at_exit",
            f"{len(bad)} of {len(runs)} runs ended with "
            + ",".join(f"signal {-c}" if c < 0 else f"rc{c}" for c in sorted(set(bad)))
            + " after the case reported its result",
        )
    ]


def main():
    if not WORKLOAD.exists():
        verdict("INFRA_ERROR", {"reason": "workload_missing"})
    r = subprocess.run(
        [PY, "-c", "import torch; assert torch.cuda.is_available(); print(torch.__version__)"],
        capture_output=True,
        text=True,
    )
    if r.returncode:
        verdict("SKIP_UNSUPPORTED", {"reason": f"pytorch_with_gpu_not_available({PY})"})
    log(f"torch {r.stdout.strip()}")
    OUT.mkdir(parents=True, exist_ok=True)
    cases = subprocess.run([PY, str(WORKLOAD), "list"], capture_output=True, text=True).stdout.split()
    if not cases:
        verdict("INFRA_ERROR", {"reason": "workload_lists_no_cases"})
    cases.append("torchrun_sigterm")  # torch.distributed.run of this PyTorch
    want = os.environ.get("ROCM_TEST_PROFILER_INTERACTION_CASES")
    cases = [c for c in cases if not want or c in want.split(",")]
    modes = [
        m for m in os.environ.get("ROCM_TEST_PROFILER_INTERACTION_MODES", ",".join(MODES)).split(",") if m in MODES
    ]
    if "pcs" in modes and not hw_supports("pcs_host_trap"):
        modes.remove("pcs")
        log("pcs mode: skipped (no host-trap PC sampling on this GPU)")
    if (
        "attach" in modes
        and attach_session.need_sudo()
        and subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode
    ):
        modes.remove("attach")
        log("attach mode: skipped (attach needs root or passwordless sudo under ptrace_scope)")
    denied = attach_session.ptrace_denied() if "attach" in modes else ""
    if denied:
        modes.remove("attach")
        log(f"attach mode: skipped ({denied})")
    if "none" not in modes:
        modes = ["none", *modes]
    res = {m: {} for m in modes}
    for m in modes:
        for c in cases:
            if c == "torchrun_sigterm" and m in ("attach_ready", "attach", "tprof", "pmc", "pcs", "hip_runtime"):
                continue  # the signal path is the same for every rocprofv3 mode; kernel, sys and kernel_nosig suffice
            res[m][c] = run_case(c, m)
            x = res[m][c]
            log(f"{m:12} {c:20} rc={x['rc']} wall={x['wall']:.1f}s " + " ".join(f"{k}={v}" for k, v in x["kv"].items()))
            for st in x.get("stacks", []):
                log(
                    f"stack {m}:{c} pid={st['pid']} ppid={st['ppid']} fork_handler={int(st['fork_handler'])} "
                    f"file={st['file']}" + (f" ({stacks.NOT_CAPTURED}: {st['note']})" if st["note"] else "")
                )
    bad_ref = [f"{c}:{bad_reference(c, res['none'][c])}" for c in cases if bad_reference(c, res["none"][c])]
    if bad_ref:
        verdict("INFRA_ERROR", {"reason": "reference_run_failed", "cases": ",".join(bad_ref)})
    new, known, allowed = [], [], []
    not_run = [f"{m}:{c}" for m in modes[1:] for c in cases if res[m].get(c, {}).get("pcs_refused")]
    if not_run:
        log(f"not run (PC sampling held by another process on the node with other settings): {','.join(not_run)}")
    for m in modes[1:]:
        for c in cases:
            if c not in res[m] or res[m][c].get("pcs_refused"):
                continue
            for check, detail in changes(c, res["none"][c], res[m][c], m):
                recs = res[m][c].get("stacks", [])
                tag = known_tag(c, check, m, res[m][c]["kv"], recs)
                if check in FORK_CHILD_CHECKS and recs:
                    detail = f"{detail} ({stacks.summary(recs)})"
                fx = FIXED.get((c, check))
                regression = fx[1] if fx and m in fx[0] and not tag else ""
                item = (
                    f"{m}:{c}:{check}"
                    + (f"({tag})" if tag else "")
                    + (f"(regression:{regression.split()[0]})" if regression else "")
                )
                if check in CHANGE_ONLY:
                    allowed.append(item)
                    kind = f"CHANGE ({CHANGE_ONLY[check]})"
                else:
                    (known if tag else new).append(item)
                    kind = "DEFECT"
                log(
                    f"{kind} {m}:{c}: {check}: {detail}"
                    + (f" [known: {tag}]" if tag else "")
                    + (f" [regression of {regression}]" if regression else "")
                )
    left_runs = 0
    if not want or LEFT_RUNNING in want.split(","):
        left_runs = int(os.environ.get("ROCM_TEST_PROFILER_REPEATS", "8"))
        runs = []
        for i in range(left_runs):
            runs.append(run_case(LEFT_RUNNING, "none", rep=i))
            log(
                f"{'none':12} {LEFT_RUNNING} run {i + 1}: rc={runs[-1]['rc']} wall={runs[-1]['wall']:.1f}s "
                + " ".join(f"{k}={v}" for k, v in runs[-1]["kv"].items())
            )
        found = left_running_checks(runs)
        if not found:
            log(
                f"INFO none:{LEFT_RUNNING}: exit 0 in {left_runs} of {left_runs} runs (the known exit crash, "
                f"about one run "
                f"in four when it was measured, not reproduced in {left_runs} runs)"
            )
        for check, detail in found:
            tag = known_tag(LEFT_RUNNING, check, "none", {})
            (known if tag else new).append(f"none:{LEFT_RUNNING}:{check}" + (f"({tag})" if tag else ""))
            log(f"DEFECT none:{LEFT_RUNNING}: {check}: {detail}" + (f" [known: {tag}]" if tag else ""))
    ev = {
        "modes": len(modes) - 1,
        "cases": len(cases),
        "defects_new": len(new),
        "defects_known": len(known),
        "allowed_changes": len(allowed),
    }
    if left_runs:
        ev["left_running_runs"] = left_runs
    if not_run:
        ev["pcs_refused"] = len(not_run)
    ran = {(c, m) for m in modes[1:] for c in cases if c in res[m] and not res[m][c].get("pcs_refused")}
    if left_runs:
        ran.add((LEFT_RUNNING, "none"))
    rules = [(c, set(ms), key) for (c, _check), (ms, key) in KNOWN.items()]
    rules.append((None, set(MODES) - {"none"}, "fork_handler_deadlock"))
    chk = checked_keys(ran, rules)
    if new:
        verdict("FAIL", ev, new=new, known=known, reported=allowed, checked=chk)
    if known:
        verdict("FAIL", ev, known=known, reported=allowed, checked=chk)
    if not_run:
        verdict("INCONCLUSIVE", dict(ev, reason="pc_sampling_held_by_another_process"), reported=allowed)
    verdict("PASS", ev, reported=allowed, checked=chk)


if __name__ == "__main__":
    main()
