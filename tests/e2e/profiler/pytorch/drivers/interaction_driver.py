# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# ruff: noqa: C901 - the checks of each configuration stay in one function, in the order the scenario defines

"""Profiler interaction probe: does the profiler change how a program runs, beyond its cost?

interaction_probe (area program) has one case per way the profiler changes execution (from a source study of
rocprofiler-sdk, ROCr and CLR): kernels that must run at the same time on two streams (dispatch serialization under
--pmc), host functions waiting for work on another stream and copies feeding kernels (completions processed on ROCr's
async-events thread on the queue-replacement path), streams created while a host callback is pending and the KFD
queues left after they are destroyed (replaced hsa_queue_destroy), CU-masked streams (masks dropped by
queue replacement), event chains across streams (rewritten barriers, shifted completion signals), copies feeding
kernels through events, blocking-sync waits (KFD event table filled by the signal pool), queue wrap-around with 30,000
pending kernels, 16 launching threads, module unload while unrelated work runs (inline path waits for all work in
flight), fork without exec, signal semantics (sigaction old action, latest handler, SA_RESETHAND, a child's exit
status), returning from main with work pending, cooperative launches (the cooperative queue under queue
replacement), more streams than hardware queues (HIP places streams by queue load, which intercepted queues hide) and
256 MiB copies (SDMA packets change when copy profiling is on), and 40 forks while another thread launches (fork
handlers in the child). Each case checks its own result and bounds every wait.

Every case runs once without the profiler (the reference), then once per mode. A case FAILS in a mode when its result is
wrong, it hangs or crashes, or its behaviour differs from the reference (see CHANGE below); a failure that matches a
known finding is tagged with it. Costs (us per launch, us per hop, exit time) are reported, not judged.
A forked child of the probe still alive 2 s after it appeared (they end in well under 0.5 s) has its thread stacks
recorded (gdb, while its parent is stopped) next to the case's log; a hang of a forked child (fork_exit, fork_many, the
signals case's child) is the known fork-handler deadlock only when that stack is inside rocprofiler-sdk's fork handler.
Any other stack keeps it new, and so does a hang whose stack could not be captured (no gdb, ptrace refused): the
finding says why.

  python3 interaction_driver.py <out_dir>
Environment: PROFILER_TEST_BUILD (interaction_probe and interaction_module.hsaco), ROCR_VISIBLE_DEVICES, ROCPROFV3,
ROCM_TEST_PROFILER_PROBE_MODES (comma list, default all), ROCM_TEST_PROFILER_PROBE_CASES.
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

from _driver_common import build_file, checked_keys, gpu_arch, hw_supports, log, setup, verdict
import attach_session  # the node helper's (PROFILER_TEST_NODE_HELPER on sys.path)
import stacks  # the node helper's

OUT = Path(sys.argv[1])
BIN = Path(os.environ.get("PROFILER_TEST_BUILD", "."))
RPV3 = os.environ.get("ROCPROFV3") or shutil.which("rocprofv3") or "rocprofv3"
TEST = setup("rpo_350_profiler_interaction")
MODULE = None  # interaction_module.hsaco of the build, set in main()

MODES = {  # mode: (rocprofv3 options or None, extra environment); comments: the queue path each one uses
    "none": (None, {}),
    "attach_ready": (None, {"ROCP_TOOL_ATTACH": "1"}),  # queue replacement from start-up, nobody attached
    "kernel": (["--kernel-trace"], {}),  # inline path
    "kernel_copy": (["--kernel-trace", "--memory-copy-trace"], {}),  # inline + copy completions on the async thread
    "sys": (["--sys-trace"], {}),  # queue replacement (HIP event and graph tracing)
    "hip_runtime": (["--hip-runtime-trace"], {}),  # queue replacement
    "pmc": (["--pmc", "SQ_WAVES"], {}),  # queue replacement + dispatch serialization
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
    ),  # queue replacement + marker packet per dispatch
    "kernel_nosig": (
        ["--kernel-trace", "--disable-signal-handlers"],
        {},
    ),  # inline, without rocprofv3's signal handlers
    # attach-ready, and rocprofv3 --attach --kernel-trace attached after GPU start-up, before the case body, until exit
    "attach_session": (
        None,
        {},
    ),  # attach-ready start, rocprofv3 --attach --kernel-trace after GPU start-up, detach at the end
    "attach_session_sys": (None, {}),  # the same with --sys-trace (legacy queue path)
}
LEGACY = {"attach_ready", "attach_session", "attach_session_sys", "sys", "hip_runtime", "pmc", "pcs"}

# Known causes, by (case, check) and the modes where they are expected.
KNOWN = {
    ("cumask", "cu_mask_dropped"): (LEGACY, "cu_mask_dropped_queue_replacement"),
    ("blocking_sync", "waits_spin"): (set(MODES) - {"none"}, "blocking_sync_waits_spin"),
    ("xstream_spin", "serialized"): ({"pmc"}, "counter collection serializes dispatches"),
    ("stream_churn", "hang"): ({"sys", "hip_runtime", "pmc", "pcs"}, "stream_create_pending_callback_hang"),
    ("threads", "crash"): ({"pmc"}, "signal_pool_crash_pmc"),
    ("module_unload", "unload_waits_for_other_kernels"): (
        {"kernel", "kernel_copy", "kernel_nosig"},
        "module_unload_waits",
    ),
}
# A forked child that never ends: the known fork-handler deadlock (the child's only thread waits in rocprofiler-sdk's
# fork handler for a PTL::ThreadPool lock a parent thread held at the fork; about 1% of inline kernel-trace runs) only
# when the child's recorded stack shows it, in any mode; another stack, or none, keeps the finding new.
FORK_CHILD_CHECKS = {
    ("fork_exit", "hang"),
    ("fork_many", "fork_child_stuck"),
    ("signals", "hang"),
    ("signals", "child_left_running"),
}
PROBE = "interaction_probe"
# Fixed defects: the same symptom again is reported as a new defect (a regression) under the fixed defect's name.
FIXED = {
    ("fork_exit", "hang"): (
        {"pmc"},
        "pmc_fork_child_exit_hang (a forked child hung at exit under --pmc in older builds)",
    )
}
# rocprofv3 with its signal handlers
SIGNAL_MODES = set(MODES) - {"none", "attach_ready", "kernel_nosig", "attach_session", "attach_session_sys"}
for _k in (
    "oldact_is_previous_handler",
    "sigquit_handler_runs",
    "resethand",
    "sigint_child_status_seen",
    "sigterm_latest_handler_runs",
):
    KNOWN[("signals", f"signal_{_k}")] = (SIGNAL_MODES, "signal_handlers_replaced")
# the signal-pool crash under --pmc hits any launch-heavy case (seen in threads and ring_full); its signature in the
# run's output, not the case, names it
SIGNAL_POOL_CRASH_SIGNATURE = "rocprofiler::common::container::pool<>::release()"
# signals: the program returns from main while rocprofv3's signal flush is still writing (rocprofv3 with its handlers):
# exit() tears the SDK down under the flush, which then aborts reading the rocpd schema (these lines), or the run
# hangs with a recorded stack in the flush or in the SDK's finalize waiting for it
FLUSH_EXIT_KEY = "signal_flush_exit_race"
FLUSH_EXIT_ABORT = re.compile(r"Error loading schema versions file|ROCPD_STATUS_ERROR_SQL_SCHEMA_INVALID_VERSION")
FLUSH_EXIT_FRAMES = re.compile(r"signal_finalization_worker|registration::finalize|read_schema_file")
# KFD offers only the PC-sampling configuration of a session another process on the node holds (any GPU): rocprofv3
# refuses before the program starts, the case did not run
PCS_REFUSED = "PC sampling configuration is not supported on any of the agents"
ATTACH_KNOWN = {"signals": "attach_signal_handlers"}  # an attach installs abseil's failure-signal handlers (signal_*)
NO_KERNELS_AFTER_GATE = {"big_copy"}  # copies only (SDMA), no kernels
# A defect breaks a guarantee the program may rely on; a change is real but within what HIP/CUDA promise (kernels on
# different streams may be serialized; a host function must not wait for outstanding GPU work; API latency).
CHANGE_ONLY = {
    "serialized": "HIP does not guarantee that kernels on different streams run at the same time",
    "blocked_by_host_function": "CUDA documents that a host function must not depend on outstanding GPU work",
    "waits_spin": "CPU use: blocking-sync waits spin",
    "slow_destroy": "latency",
    "slow_exit": "latency",
    "false_stream_dependency": "HIP maps streams to a shared pool of hardware queues; independence is not guaranteed",
}


def run_case(case, mode):
    d = OUT / mode / case
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    cmd = [str(BIN / PROBE), case, str(MODULE)]
    with stacks.ForkChildWatcher(PROBE, OUT / mode / case) as watch:
        r = _run(cmd, mode, d, watch)
    r["stacks"] = watch.records
    shutil.rmtree(d, ignore_errors=True)
    return r


def _run(cmd, mode, d, watch):
    prefix, extra = MODES[mode]
    case = cmd[1]
    if mode.startswith("attach_session"):
        env = dict(os.environ, HSA_DISABLE_COREDUMP_ON_EXCEPTION="1", DEBUG_HIP_IGNORE_STREAM_PRIORITY="0")
        opts = ["--sys-trace"] if mode == "attach_session_sys" else ["--kernel-trace"]
        r = attach_session.run_with_attach(cmd, env, d, RPV3, opts, timeout=240)
        txt = r["txt"]
        (OUT / mode / f"{case}.log").write_text(txt + "\n==== attacher ====\n" + r.get("attacher_txt", ""))
        if r["attach_status"] is None and re.search(r"^sudo: ", txt, re.M):
            verdict("INFRA_ERROR", {"reason": "sudo_failed_during_the_run", "mode": mode, "case": case})
        kv = dict(re.findall(r"^SUB \S+ (\w+)=(\S+)$", txt, re.M))
        m = re.findall(r"^CASE \S+ (.*)$", txt, re.M)
        kv.update(dict(re.findall(r"(\w+)=(\S+)", m[-1])) if m else {})
        return dict(
            rc=r["rc"],
            wall=r["wall"],
            kv=kv,
            left=0,
            attach_status=r["attach_status"],
            attach_msg=r["attach_msg"],
            detach_ok=r["detach_ok"],
            detach_error=r.get("detach_error"),
            detach_s=r.get("detach_s"),
            kernel_records=sum(r["kernels"].values()),
            other_outputs=len(r.get("other_process_outputs", [])),
        )
    if prefix is not None:
        cmd = [RPV3, *prefix, "-d", str(d), "-o", "run", "--log-level", "warning", "--", *cmd]
    env = dict(os.environ, HSA_DISABLE_COREDUMP_ON_EXCEPTION="1", DEBUG_HIP_IGNORE_STREAM_PRIORITY="0", **extra)
    t0 = time.time()
    p = subprocess.Popen(
        cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True
    )
    try:
        txt, _ = p.communicate(timeout=180)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        watch.capture_now()
        if case == "signals":  # the program itself (not a fork child) can hang in exit: its stack names where
            watch.records.append(stacks.record(p.pid, OUT / mode / case))
        os.killpg(p.pid, signal.SIGKILL)
        txt, _ = p.communicate()
        rc = 124
    wall = time.time() - t0
    pids = _left(
        p.pid
    )  # processes of the run still alive after it ended (for example a forked child stuck in fork handlers)
    left = len(pids)
    taken = {x["pid"] for x in watch.records}
    for pid in [x for x in pids if x not in taken][:2]:
        watch.records.append(stacks.record(pid, OUT / mode / case))  # its parent, the probe, has ended
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(p.pid, signal.SIGKILL)
    (OUT / mode / f"{case}.log").write_text(txt)
    kv = dict(re.findall(r"^SUB \S+ (\w+)=(\S+)$", txt, re.M))  # step results printed before a step that may kill
    m = re.findall(r"^CASE \S+ (.*)$", txt, re.M)
    kv.update(dict(re.findall(r"(\w+)=(\S+)", m[-1])) if m else {})
    return dict(
        rc=rc,
        wall=wall,
        kv=kv,
        left=left,
        signal_pool_crash=SIGNAL_POOL_CRASH_SIGNATURE in txt,
        flush_exit_abort=rc in (-6, 134) and bool(FLUSH_EXIT_ABORT.search(txt)),
        pcs_refused=rc != 0 and not kv and PCS_REFUSED in txt,
    )


def _left(pgid, grace=5.0):
    """Live processes of the run's group, after up to grace seconds for them to end. Zombies do not count: in a
    container whose init does not reap, a child that outlived its parent stays a zombie after it exited."""
    end = time.time() + grace
    while True:
        pids = [
            int(x.name)
            for x in Path("/proc").iterdir()
            if x.name.isdigit() and _pgid(int(x.name)) == pgid and stacks.live(int(x.name))
        ]
        if not pids or time.time() >= end:
            return pids
        time.sleep(0.25)


def _pgid(pid):
    try:
        return os.getpgid(pid)
    except OSError:
        return -1


def num(kv, k, default=0.0):
    try:
        return float(kv.get(k, default))
    except ValueError:
        return default


def changes(case, ref, got):
    """Checks that differ from the reference run: list of (check, detail)."""
    r, g = ref["kv"], got["kv"]
    out = []
    if "attach_status" in got:
        if got["attach_status"] != 0:
            out.append(("attach_failed", f"status {got['attach_status']}: {got.get('attach_msg', '')}"))
        elif got.get("detach_ok") is False:
            out.append(
                (
                    "detach_failed",
                    f"no successful detach from the live process ({got.get('detach_error')}, "
                    f"{got.get('detach_s')} s)",
                )
            )
        if got["attach_status"] == 0 and not got.get("kernel_records") and case not in NO_KERNELS_AFTER_GATE:
            out.append(
                ("session_records_missing", "attached for the whole case body, but the session has no kernel records")
            )
    if got["rc"] in (3, 124) or "hang_at" in g:
        out.append(("hang", g.get("hang_at", f"rc{got['rc']}")))
        return out
    if "error" in g:  # a HIP call failed (CHECK): the case's own checks were not reached
        out.append(("api_error", g["error"]))
        return out
    if got.get("left"):
        out.append(("child_left_running", f"{got['left']} process(es) of the run still alive after it ended"))
    if case == "signals":
        for k in (
            "oldact_is_previous_handler",
            "sigquit_handler_runs",
            "resethand",
            "sigint_child_status_seen",
            "sigterm_latest_handler_runs",
        ):
            if g.get(k) == "0":
                out.append((f"signal_{k}", "differs from POSIX behaviour"))
            elif k not in g:
                out.append(
                    (
                        f"signal_{k}",
                        f"not reached: process ended by rc{got['rc']}"
                        + (f" (signal {-got['rc']})" if got["rc"] < 0 else ""),
                    )
                )
        return out
    if got["rc"] not in (0, 1) or not g:
        out.append(("crash", f"rc{got['rc']}" + (f" (signal {-got['rc']})" if got["rc"] < 0 else "")))
        return out
    if case == "xstream_spin" and g.get("concurrent") == "0":
        out.append(("serialized", f"the waiting kernel never saw the other stream's kernel ({g.get('wait_ms')} ms)"))
    elif case in ("hostfunc_kernel", "hostfunc_copy") and g.get("independent") == "0":
        out.append(
            ("blocked_by_host_function", f"stream 2 work waited for the host function ({g.get('host_wait_ms')} ms)")
        )
    elif case == "stream_churn":
        leak = num(g, "kfd_queues_after") - num(g, "kfd_queues_before")
        leak0 = num(r, "kfd_queues_after") - num(r, "kfd_queues_before")
        measured = all(
            num(x, k) >= 0 for x in (g, r) for k in ("kfd_queues_before", "kfd_queues_after")
        )  # -1: unreadable
        if measured and leak > leak0:
            out.append(
                ("queues_left", f"{leak:.0f} KFD queues left after 40 create/destroy cycles (reference {leak0:.0f})")
            )
        if num(g, "worst_destroy_ms") > max(1000.0, 10 * num(r, "worst_destroy_ms")):
            out.append(("slow_destroy", f"hipStreamDestroy up to {g.get('worst_destroy_ms')} ms"))
    elif case == "cumask" and g.get("mask_honoured") == "0":
        out.append(("cu_mask_dropped", f"masked stream ran on {g.get('masked_cus')} CUs (mask allows 8)"))
    elif case == "blocking_sync" and num(g, "wait_cpu_fraction") > max(0.5, 3 * num(r, "wait_cpu_fraction")):
        out.append(
            (
                "waits_spin",
                f"waiting thread used {g.get('wait_cpu_fraction')} of a core (reference {r.get('wait_cpu_fraction')})",
            )
        )
    elif case == "module_unload" and (
        num(g, "worst_unload_ms") > num(r, "worst_unload_ms") + 500
        or num(g, "worst_load_ms") > num(r, "worst_load_ms") + 500
    ):
        out.append(
            (
                "unload_waits_for_other_kernels",
                f"load {g.get('worst_load_ms')} ms, unload {g.get('worst_unload_ms')} ms "
                f"while an unrelated kernel ran (a kernel waiting for the host would hang)",
            )
        )
    elif case == "fork_exit" and g.get("child_exited") == "0":
        out.append(("hang", "forked child did not exit within 20 s"))
    elif case == "fork_many" and num(g, "stuck_children") > num(r, "stuck_children"):
        out.append(("fork_child_stuck", f"{g.get('stuck_children')} children never returned from fork()"))
    elif case == "stream_pool" and num(g, "short_streams_done_early") < num(r, "short_streams_done_early"):
        out.append(
            (
                "false_stream_dependency",
                f"{g.get('short_streams_done_early')} short streams finished while the long "
                f"kernel ran (reference {r.get('short_streams_done_early')})",
            )
        )
    elif case == "exit_pending" and got["wall"] > ref["wall"] + 5:
        out.append(("slow_exit", f"{got['wall']:.1f} s to exit (reference {ref['wall']:.1f} s)"))
    if g.get("ok") == "0" and not out:
        out.append(("wrong_result", " ".join(f"{k}={v}" for k, v in g.items() if k != "ok")))
    return out


def classify(c, m, check, detail, res):
    """(known tag or "", fixed defect it repeats or "", detail) of one check case c failed in mode m."""
    run = res[m][c]
    k = KNOWN.get((c, check))
    tag = k[1] if k and m in k[0] else ""
    if (c, check) in FORK_CHILD_CHECKS:
        recs = run.get("stacks", [])
        if stacks.fork_handler(recs):
            tag = "fork_handler_deadlock"
        detail = f"{detail} ({stacks.summary(recs)})"
    if check == "crash" and m == "pmc" and run.get("signal_pool_crash"):
        tag = "signal_pool_crash_pmc"
    if c == "signals" and m in SIGNAL_MODES and not tag:
        flush_stack = any(FLUSH_EXIT_FRAMES.search(f) for x in run.get("stacks", []) for f in x.get("frames", []))
        if check == "hang" and flush_stack:
            tag = FLUSH_EXIT_KEY
    if c == "signals" and m in SIGNAL_MODES and run.get("flush_exit_abort") and "not reached" in detail:
        tag = FLUSH_EXIT_KEY  # the checks the schema abort cut short
    if m.startswith("attach_session") and c in ATTACH_KNOWN and check.startswith("signal_"):
        tag = ATTACH_KNOWN[c]
    if (
        m == "attach_session"
        and check == "session_records_missing"
        and ("attach_session_sys" not in res or res["attach_session_sys"][c].get("kernel_records"))
    ):
        # --kernel-trace attach records nothing on queues created after the attach; the --sys-trace session of the
        # same case must have records, else the attach output itself failed
        tag = "attach_new_queue"
    fx = FIXED.get((c, check))
    regression = fx[1] if fx and m in fx[0] and not tag else ""
    return tag, regression, detail


# (case, modes, key) of every known tag classify() can give: a key is checked when one of its (case, mode) pairs ran
KNOWN_RULES = (
    *((c, modes, key) for (c, _check), (modes, key) in KNOWN.items()),
    *((c, set(MODES) - {"none"}, "fork_handler_deadlock") for c, _check in FORK_CHILD_CHECKS),
    *((c, {"pmc"}, "signal_pool_crash_pmc") for c in ("threads", "ring_full")),
    ("signals", SIGNAL_MODES, FLUSH_EXIT_KEY),
    *((c, {"attach_session", "attach_session_sys"}, key) for c, key in ATTACH_KNOWN.items()),
    (None, {"attach_session"}, "attach_new_queue"),
)

COST = {
    "event_chain": "us_per_hop",
    "ring_full": "us_per_launch",
    "threads": "us_per_launch",
    "copy_event": "ms_per_round",
}


def main():
    if not (BIN / "interaction_probe").exists():
        verdict("INFRA_ERROR", {"reason": "interaction_probe_not_built"})
    OUT.mkdir(parents=True, exist_ok=True)
    global MODULE
    MODULE = build_file("interaction_module.hsaco")
    if MODULE is None:
        verdict("INFRA_ERROR", {"reason": "interaction_module.hsaco_not_built"})
    cases = subprocess.run([str(BIN / "interaction_probe"), "list"], capture_output=True, text=True).stdout.split()
    want = os.environ.get("ROCM_TEST_PROFILER_PROBE_CASES")
    cases = [c for c in cases if not want or c in want.split(",")]
    if not cases:
        verdict("INFRA_ERROR", {"reason": "no_cases(interaction_probe_list_or_ROCM_TEST_PROFILER_PROBE_CASES)"})
    arch = gpu_arch()
    if re.match(r"gfx1[0-9]", arch) and "cumask" in cases:
        # the case tells CUs apart by the wave's hardware-ID register; on RDNA an unmasked stream shows only 2 (gfx1150,
        # 12 CUs) or 8 (gfx1151, 32 CUs) distinct IDs, so masked and full streams cannot be compared. Test 13 checks
        # CU masks on every family by timing.
        cases.remove("cumask")
        log(f"cumask: skipped on {arch} (hardware CU ids not distinct on RDNA; test 13 covers CU masks)")
    modes = [m for m in os.environ.get("ROCM_TEST_PROFILER_PROBE_MODES", ",".join(MODES)).split(",") if m in MODES]
    if "pcs" in modes and not hw_supports("pcs_host_trap"):
        modes.remove("pcs")
        log("pcs mode: skipped (no host-trap PC sampling on this GPU)")
    skipped = []
    if attach_session.need_sudo() and subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode:
        skipped = [m for m in modes if m.startswith("attach_session")]
        modes = [m for m in modes if m not in skipped]
        if skipped:
            log(f"{','.join(skipped)}: skipped (attach needs root or passwordless sudo under ptrace_scope)")
    attach = [m for m in modes if m.startswith("attach_session")]
    denied = attach_session.ptrace_denied() if attach else ""
    if denied:
        skipped += attach
        modes = [m for m in modes if m not in attach]
        log(f"{','.join(attach)}: skipped ({denied})")
    if "none" not in modes:
        modes = ["none", *modes]
    res = {m: {} for m in modes}
    for m in modes:
        for c in cases:
            res[m][c] = run_case(c, m)
            r = res[m][c]
            att = "".join(
                f" {k}={r[k]}" for k in ("attach_status", "detach_ok", "detach_s", "kernel_records") if k in r
            )
            print(
                f"[{TEST}] {m:12} {c:16} rc={r['rc']} wall={r['wall']:.1f}s "
                + " ".join(f"{k}={v}" for k, v in r["kv"].items())
                + att,
                flush=True,
            )
            for x in r.get("stacks", []):
                print(
                    f"[{TEST}] stack {m}:{c} pid={x['pid']} ppid={x['ppid']} age_s={x['age_s']} "
                    f"fork_handler={int(x['fork_handler'])} file={x['file']}"
                    + (f" ({stacks.NOT_CAPTURED}: {x['note']})" if x["note"] else ""),
                    flush=True,
                )
                for f in x["frames"][:16]:
                    print(f"[{TEST}]   {f}", flush=True)
    bad_ref = [
        c for c in cases if res["none"][c]["rc"] != 0 or res["none"][c]["kv"].get("ok") != "1" or res["none"][c]["left"]
    ]
    if bad_ref:
        verdict("INFRA_ERROR", {"reason": "reference_run_failed", "cases": ",".join(bad_ref)})
    new, known, allowed, matrix = [], [], [], []
    not_run = [f"{m}:{c}" for m in modes[1:] for c in cases if res[m][c].get("pcs_refused")]
    if not_run:
        log(f"not run (PC sampling held by another process on the node with other settings): {','.join(not_run)}")
    for m in modes[1:]:
        for c in cases:
            if res[m][c].get("pcs_refused"):
                continue
            for check, detail in changes(c, res["none"][c], res[m][c]):
                tag, regression, detail = classify(c, m, check, detail, res)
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
                print(
                    f"[{TEST}] {kind} {m}:{c}: {check}: {detail}"
                    + (f" [known: {tag}]" if tag else "")
                    + (f" [regression of {regression}]" if regression else ""),
                    flush=True,
                )
    for c, key in COST.items():
        if c in cases:
            ref = num(res["none"][c]["kv"], key)
            row = " ".join(
                f"{m}={num(res[m][c]['kv'], key) / ref:.2f}x" for m in modes[1:] if ref > 0 and res[m][c]["kv"]
            )
            print(f"[{TEST}] cost {c} ({key}, reference {ref}): {row}", flush=True)
            matrix.append(f"{c}:{row.replace(' ', ',')}")
    ev = {
        "modes": len(modes) - 1,
        "cases": len(cases),
        "defects_new": len(new),
        "defects_known": len(known),
        "allowed_changes": len(allowed),
    }
    if skipped:
        ev["skipped"] = ",".join(skipped)
    if not_run:
        ev["pcs_refused"] = len(not_run)
    ran = {(c, m) for m in modes[1:] for c in cases if not res[m][c].get("pcs_refused")}
    chk = checked_keys(ran, KNOWN_RULES)
    if new:
        verdict("FAIL", ev, new=new, known=known, reported=allowed, checked=chk)
    if known:
        verdict("FAIL", ev, known=known, reported=allowed, checked=chk)
    if not_run:
        verdict("INCONCLUSIVE", dict(ev, reason="pc_sampling_held_by_another_process"), reported=allowed)
    verdict("PASS", ev, reported=allowed, checked=chk)


if __name__ == "__main__":
    main()
