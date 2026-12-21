# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# ruff: noqa: C901 - the checks of each configuration stay in one function, in the order the scenario defines

"""Attach and detach interaction: how a running application is affected by being attach-ready and by a profiler
attaching and detaching at chosen moments.

attach_probe (area program) runs commands from stdin and answers each with one line, so the harness puts it in an
exact state
(kernel in flight, host function pending, streams being created and destroyed, modules loading, graph capture open,
16 threads launching), then attaches (`rocprofv3 --attach PID`) or detaches (Enter on rocprofv3's stdin), and reads
exact results back. Attach uses ptrace on the target's idle `rocp-bg-attach` thread and keeps it seized until detach,
so a debugger cannot hold the target during a session; gdb is used on the attacher instead: stopped at its first
PTRACE_CONT (code already written into the target) it is killed (attacher dies mid-injection) or held for seconds while
the application keeps working, then released. Cases:

  start-up      ready_inventory, ready_launch_cost, ready_queue_leak (ROCP_TOOL_ATTACH=1, nobody attached)
  attach        before_gpu_init, not_attach_ready, exact_window, long_kernel_at_attach, pmc_long_kernel,
                att_long_kernel, pmc_short_kernel (0.5 s kernel: the reference of pmc_long_kernel),
                new_queues_after_attach (kernel and system trace), churn_at_attach, modules_at_attach,
                threads_at_attach, capture_across_attach, hostfn_at_attach
  detach        copy_at_detach, long_kernel_at_detach, signals_across_attach, residual_after_detach,
                app_sigterm_after_attach (raise, external kill -TERM, --disable-signal-handlers), env_after_detach,
                child_during_session (default output path and %pid%), fork_after_detach, cycles, reattach_other_options
  attacher      attacher_killed_mid_window, attacher_sigterm_mid_window, attacher_sigterm_in_attach_call (timed
                SIGTERM sweep, no debugger), attacher_killed_during_injection (gdb), attacher_sigint_during_injection
                (gdb), attach_held_midway (gdb), gdb_and_attach, sigstop_attach (attach to a stopped target),
                stopped_at_session_end (target stopped when the detach is asked for), exit_during_window
A stopped target makes attach and detach wait (they run injected code in it): the wait is expected, waiting without a
message, a false ":: success" and a harmed application are the defects; an attach that fails with a
message after SIGCONT is fine.
A detach counts as successful only when rocprofv3 printed "Detaching from PID ... :: success" and no "returned non-zero
status" / "Detachment failed" line in its detach output (attach_session.detach_console): after a failed injected detach
it still prints ":: success". Known findings are tagged with their known-defect key.

Target and attacher run as root, as the area's other attach cases do (ptrace_scope=1; root is one of the two
documented ways under Yama, the other is ptrace_scope=0; a root attach to a user target aborts it at exit): directly
when the driver runs as root (a container without a sudo binary), else through sudo -n.
The glibc version is reported: the modules_at_attach crash needs glibc <= 2.40 (2.41 made getenv safe against setenv);
on newer glibc a crash there is not that defect.
Where the kernel refuses ptrace of a running process (attach_session.ptrace_denied: a container without
CAP_SYS_PTRACE) only the start-up cases run (they attach nothing); every other case is listed as skipped with the
reason.

  python3 attach_interaction_driver.py <out_dir>
Environment: PROFILER_TEST_BUILD (attach_probe and interaction_module.hsaco), ROCR_VISIBLE_DEVICES, ROCPROFV3,
ROCM_TEST_PROFILER_ATTACH_CASES (comma list), ROCM_TEST_PROFILER_ATTACH_SIGTERM_DELAYS (seconds, space-separated;
default 0.04 to 0.24 in 0.02 steps), ROCM_TEST_PROFILER_ATTACHER_LOG_LEVEL.
"""

import contextlib
import csv
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time

from _driver_common import (
    build_file,
    checked_keys,
    glibc_version,
    hw_supports,
    kernel_records,
    log,
    norm_kernel,
    setup,
    verdict,
)
import _node_helper_path  # noqa: F401 - puts the node helper on sys.path
from attach_session import detach_console, ptrace_denied  # the node helper's (PROFILER_TEST_NODE_HELPER on sys.path)
import privileged

OUT = Path(sys.argv[1])
BIN = Path(os.environ.get("PROFILER_TEST_BUILD", "."))
RPV3 = os.environ.get("ROCPROFV3") or shutil.which("rocprofv3") or "rocprofv3"
TEST = setup("rpo_362_attach_interaction")
MODULE = None  # interaction_module.hsaco of the build, set in main()
GPU = (os.environ.get("ROCR_VISIBLE_DEVICES") or "0").split(",")[0]
KT = ["--kernel-trace"]

KNOWN = {  # check: known-defect key
    "rss_grows_per_cycle": "attach_rss_growth",
    "sigcgt_changed": "attach_signal_handlers",
    "app_sigterm_handler_replaced": "attach_signal_handlers",
    "app_sigterm_handler_replaced_external": "attach_signal_handlers",
    "app_sigterm_handler_replaced_nosig": "attach_signal_handlers",
    "failure_handler_output_on_sigterm": "attach_signal_handlers",
    "failure_handler_output_on_sigterm_external": "attach_signal_handlers",
    "failure_handler_output_on_sigterm_nosig": "attach_signal_handlers",
    "target_died_on_reattach_other_options_no_pkl": "reattach_missing_state_abort",
    "target_killed_with_attacher": "attacher_killed_kills_target",
    "session_left_attached_after_sigint": "attacher_killed_kills_target",
    "session_left_attached_after_sigterm": "attacher_killed_kills_target",
    "exec_child_profiled_after_detach": "attach_children_profiled",
    "session_trace_overwritten_by_child": "attach_children_profiled",
    "child_profiled_during_session": "attach_children_profiled",
    "child_profiled_during_session_pid": "attach_children_profiled",
    "gdb_hangs_during_session": "attach_stopped_or_traced_target",
    "target_left_stopped_after_gdb": "attach_stopped_or_traced_target",
    "detach_after_gdb_hang_failed": "attach_stopped_or_traced_target",
    "records_lost_after_gdb_hang": "attach_stopped_or_traced_target",
    "exit_hung_after_gdb_hang": "attach_stopped_or_traced_target",
    "attach_waits_silently_stopped_target": "attach_stopped_or_traced_target",
    "exit_after_stopped_attach": "attach_stopped_or_traced_target",
    "detach_waits_silently_stopped_target": "attach_stopped_or_traced_target",
    "false_detach_success_stopped_target": "attach_stopped_or_traced_target",
    "target_killed_by_sigterm_in_attach_call": "attacher_killed_kills_target",
}
# rocprofv3 saying that the target is stopped (none of its lines does today)
STOPPED_MSG = re.compile(r"\bstopped\b|SIGSTOP|suspended|not running|\bstate T\b", re.I)
# a failed attach that says so (rocprof-attach's RuntimeError, rocattach's error lines, a refusal)
ATTACH_FAIL_MSG = re.compile(r"returned non-zero status|Error|failed|refus|cannot|not permitted|stopped", re.I)
TRAP_RC = (-5, 133)  # SIGTRAP: sudo re-raises its command's signal, a shell reports 128 + 5
SIGTERM_DELAYS = [
    float(x)
    for x in (
        os.environ.get("ROCM_TEST_PROFILER_ATTACH_SIGTERM_DELAYS")
        or "0.04 0.06 0.08 0.10 0.12 0.14 0.16 0.18 0.20 0.22 0.24"
    ).split()
]
STOP_WAIT_S = 20
# checks from shared helpers, known only in one case and only with the defect's signature: the target died during the
# attach by SIGABRT (the --pmc long-kernel abort, every attach on the queue-intercept path: counters, thread trace) or
# by SIGSEGV (the getenv crash, glibc <= 2.40 only); the attach_failed that goes with that death takes the same key
GLIBC = glibc_version()
SIGABRT_RCS = (-6, 134)
SIGSEGV_RCS = (-11, 139)
KNOWN_CASE = {
    (c, "target_died_during_attach"): "attach_pmc_long_kernel_abort" for c in ("pmc_long_kernel", "att_long_kernel")
}
KNOWN_CASE_RCS = {"attach_pmc_long_kernel_abort": SIGABRT_RCS, "attach_getenv_crash": SIGSEGV_RCS}
if GLIBC <= (2, 40):
    KNOWN_CASE[("modules_at_attach", "target_died_during_attach")] = "attach_getenv_crash"


def died_rc(detail):
    """The target's exit status in a target_died_during_attach detail ('rc <n>: ...'), None when not printed."""
    m = re.match(r"rc (-?\d+)", detail or "")
    return int(m.group(1)) if m else None


def case_tags(name, found):
    """[(check, detail, known key or '')] of one case's findings: KNOWN's checks by name; a KNOWN_CASE death only with
    its signal, and the case's attach_failed with it (the failed attach is that death); otherwise ''."""
    death = ""
    for check, detail in found:
        key = KNOWN_CASE.get((name, check))
        if key and died_rc(detail) in KNOWN_CASE_RCS[key]:
            death = key
    out = []
    for check, detail in found:
        own = (name, check) in KNOWN_CASE or (check == "attach_failed" and death)
        out.append((check, detail, death if own else KNOWN.get(check, "")))
    return out


# known-defect keys each case's checks can show (KNOWN's checks, by the case that makes them; KNOWN_CASE adds its own)
CASE_KEYS = {
    "cycles": ("attach_rss_growth",),
    "signals_across_attach": ("attach_signal_handlers",),
    "app_sigterm_after_attach": ("attach_signal_handlers",),
    "reattach_other_options": ("reattach_missing_state_abort",),
    "attacher_killed_during_injection": ("attacher_killed_kills_target",),
    "attacher_sigint_during_injection": ("attacher_killed_kills_target",),
    "attacher_killed_mid_window": ("attacher_killed_kills_target",),
    "attacher_sigterm_mid_window": ("attacher_killed_kills_target",),
    "attacher_sigterm_in_attach_call": ("attacher_killed_kills_target",),
    "env_after_detach": ("attach_children_profiled",),
    "child_during_session": ("attach_children_profiled",),
    "gdb_and_attach": ("attach_stopped_or_traced_target",),
    "sigstop_attach": ("attach_stopped_or_traced_target",),
    "stopped_at_session_end": ("attach_stopped_or_traced_target",),
}
GDB_CASES = {
    "attacher_killed_during_injection",
    "attacher_sigint_during_injection",
    "attach_held_midway",
    "gdb_and_attach",
}
ATT_CASES = {"att_long_kernel"}
CHANGE_ONLY = {
    "slower_launches_attach_ready": "cost of the queue-replacement path and the attach library's submission lock",
    "slower_after_detach": "the API wrappers and queue interceptors stay installed after detach",
    "slow_detach": "detach waits for work in flight",
    "lower_throughput_attach_ready": "cost of the queue-replacement path and the attach library's submission lock",
}


AS_ROOT = privileged.root_access() == "sudo"  # root commands go through sudo -n (else the driver is root)


def env_prefix(extra=None):
    """Command prefix that runs a command as root with PATH, the library path, ROCM_PATH and *extra* (by name)."""
    keep = {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH", "ROCM_PATH") if k in os.environ}
    keep.update(extra or {})
    return privileged.as_root([], keep)


def sudo(cmd, timeout=None):
    """cmd as root (privileged.run_as_root): rc 127 without root access or when it cannot start, 124 after timeout."""
    return privileged.run_as_root([str(c) for c in cmd], timeout=timeout or 3600.0)


def proc_state(pid):
    r = sudo(["cat", f"/proc/{pid}/status"])
    m = re.search(r"^State:\s+(.*)$", r.stdout, re.M)
    return m.group(1).strip() if m else "gone"


def gdb_info_threads(pid, timeout=40):
    """gdb attaches, lists threads, detaches; on timeout the gdb process is killed so it cannot keep the target."""
    r = sudo(["gdb", "-q", "-nx", "-batch", "-p", str(pid), "-ex", "info threads"], timeout=timeout)
    if r.returncode == 124:
        sudo(["pkill", "-9", "-f", f"^gdb -q -nx -batch -p {pid} "])
        return "hung"
    return "ok" if "Thread" in r.stdout else ("refused" if r.stdout else "failed")


class Stream(threading.Thread):
    """Collects a pipe's output; wait_for(pattern) returns the first match after a position."""

    def __init__(self, pipe):
        super().__init__(daemon=True)
        self.pipe, self.buf, self.lock = pipe, "", threading.Lock()
        self.start()

    def run(self):
        while True:
            ch = self.pipe.read(1)
            if not ch:
                break
            with self.lock:
                self.buf += ch

    def text(self):
        with self.lock:
            return self.buf

    def wait_for(self, pattern, timeout, start=0, alive=None):
        end = time.time() + timeout
        rx = re.compile(pattern, re.M)
        while time.time() < end:
            m = rx.search(self.text(), start)
            if m:
                return m
            if alive is not None and not alive():
                m = rx.search(self.text(), start)
                return m
            time.sleep(0.05)
        return None


class Target:
    logs = []  # every target of the current case, for the case's target.log

    def __init__(self, ready=True, extra=None):
        env = {
            "ROCR_VISIBLE_DEVICES": GPU,
            "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1",
            "PROFILER_TEST_SEGV_BT": os.environ.get("PROFILER_TEST_SEGV_BT", ""),
        }
        if ready:
            env["ROCP_TOOL_ATTACH"] = "1"
        env.update(extra or {})
        self.p = subprocess.Popen(
            [*env_prefix(env), str(BIN / "attach_probe")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        self.out = Stream(self.p.stdout)
        Target.logs.append(self.out)
        m = self.out.wait_for(r"^READY pid=(\d+)\n", 30, alive=lambda: self.p.poll() is None)
        self.pid = int(m.group(1)) if m else -1
        if not m and re.search(r"^sudo: ", self.out.text(), re.M):
            raise RuntimeError(f"sudo failed: {self.out.text().strip()[:120]}")  # harness_error -> INFRA_ERROR

    def alive(self):
        """False once the target ended, also while it is an unreaped zombie under a stopped sudo."""
        try:
            st = Path(f"/proc/{self.pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except (OSError, IndexError):
            return False
        return self.p.poll() is None and st != "Z"

    def cont(self):
        """SIGCONT to the target and to its sudo wrapper (sudo stops itself when its command stops)."""
        sudo(["kill", "-CONT", str(self.pid), str(self.p.pid)])

    def cmd(self, line, timeout=120):
        """Sends one command; returns its reply as a dict, {'_hang': 1} on timeout or {'_dead': rc} if the target
        died."""
        name = line.split()[0]
        pos = len(self.out.text())
        try:
            self.p.stdin.write(line + "\n")
            self.p.stdin.flush()
        except (BrokenPipeError, OSError):
            return {"_dead": self.rc()}
        m = self.out.wait_for(rf"^R {re.escape(name)} (.*)\n", timeout, pos, alive=self.alive)
        if m:
            return dict(re.findall(r"(\w+)=(\S+)", m.group(1)))
        return {"_dead": self.rc()} if not self.alive() else {"_hang": 1}

    def rc(self):
        """Exit status of the ended target (sudo ends a moment after its command; None while it has not)."""
        try:
            return self.p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return None

    def finish(self, timeout=60):
        r = self.cmd("exit", timeout) if self.alive() else {}
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.p.wait(timeout=timeout)
        rc = self.p.poll()
        if self.alive():
            sudo(["kill", "-9", str(self.pid)])
            rc = "hung"
        return r, rc

    def kill(self):
        if self.pid > 0:
            sudo(["kill", "-9", str(self.pid)])
        elif AS_ROOT:  # no READY line: the probe's pid is unknown, it is a child of the sudo wrapper
            sudo(["pkill", "-9", "-P", str(self.p.pid)])
        else:  # no sudo wrapper: env exec'd the probe in place
            self.p.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.p.wait(timeout=10)


class Attacher:
    """rocprofv3 --attach PID; detach by Enter on its stdin (or the given duration).
    ROCM_TEST_PROFILER_ATTACHER_LOG_LEVEL sets
    ROCPROFILER_LOG_LEVEL for the attacher (its output goes to the case's attacher.log)."""

    logs = []

    def __init__(self, pid, d, opts, duration_ms=None, gdb=None, out_pid=False, wrap=None):
        """out_pid: output in <d>/<pid>/ (-d <d>/%pid%) and kernels() counts only the target's folder; wrap: command
        words run before rocprofv3 (e.g. timeout -s TERM 0.08), under sudo like rocprofv3."""
        self.d, self.pid, self.out_pid = d, pid, out_pid
        d.mkdir(parents=True, exist_ok=True)
        args = (
            (wrap or [])
            + [
                RPV3,
                "--attach",
                str(pid),
                "--attach-children=false",
                "-d",
                str(d / "%pid%") if out_pid else str(d),
                "-o",
                "run",
                "--output-format",
                "csv",
                "--attach-sync-output",
            ]
            + opts
        )
        if duration_ms:
            args += ["--attach-duration-msec", str(duration_ms)]
        if gdb is not None:
            args = [
                "gdb",
                "-q",
                "-nx",
                "-batch",
                "-ex",
                "set pagination off",
                "-ex",
                "set breakpoint pending on",
                "-ex",
                "set confirm off",
                "-ex",
                "break ptrace if $rdi == 7",
                *gdb,
                "--args",
                sys.executable,
                *args,
            ]
        self.t0 = time.time()
        lvl = os.environ.get("ROCM_TEST_PROFILER_ATTACHER_LOG_LEVEL")
        envx = {"ROCPROFILER_LOG_LEVEL": lvl} if lvl else {}
        if wrap:
            envx["PYTHONUNBUFFERED"] = "1"  # a signalled rocprofv3 keeps the lines it printed
        self.p = subprocess.Popen(
            env_prefix(envx or None) + args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        self.out = Stream(self.p.stdout)
        Attacher.logs.append(self)

    def attached(self, timeout=90):
        m = self.out.wait_for(
            r"Attaching to PID \d+ .*:: success|returned non-zero status (\d+)|Traceback|Error",
            timeout,
            alive=lambda: self.p.poll() is None,
        )
        self.attach_s = time.time() - self.t0
        if m and "success" in m.group(0):
            return 0
        if re.search(r"^sudo: ", self.out.text(), re.M):
            raise RuntimeError(f"sudo failed: {self.out.text().strip()[:120]}")  # harness_error -> INFRA_ERROR
        s = re.search(r"returned non-zero status (\d+)", self.out.text())
        return int(s.group(1)) if s else (-1 if m else -2)

    def detach(self, timeout=120):
        t = time.time()
        try:
            self.p.stdin.write("\n")
            self.p.stdin.flush()
        except (BrokenPipeError, OSError):
            pass
        return self.wait_end(timeout, t)

    def wait_end(self, timeout=120, t=None):
        t = t or time.time()
        try:
            self.p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.kill()
            return dict(ok=False, s=time.time() - t, hung=True)
        txt = self.out.text()
        sudo(["chown", "-R", f"{os.getuid()}:{os.getgid()}", str(self.d)])
        ok, why = detach_console(txt)
        return dict(ok=ok, error=why, s=time.time() - t, hung=False, rc=self.p.returncode)

    def kill(self):
        sudo(["pkill", "-9", "-s", str(self.p.pid)])  # the whole session: sudo, gdb, python
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.p.wait(timeout=10)

    def kernels(self):
        sudo(["chown", "-R", f"{os.getuid()}:{os.getgid()}", str(self.d)])
        return kernel_records(self.d / str(self.pid) if self.out_pid else self.d)

    def other_outputs(self):
        """Folders of processes other than the target (out_pid only)."""
        return (
            sorted(x.name for x in self.d.iterdir() if x.is_dir() and x.name != str(self.pid))
            if self.out_pid and self.d.is_dir()
            else []
        )


# --- cases: each returns a list of (check, detail) and a dict of reported values -------------------------------------


def bad(r, what):
    if "_dead" in r:
        return (f"{what}_target_died", f"target ended (rc {r['_dead']}) during '{what}'")
    if "_hang" in r:
        return (f"{what}_hang", f"no reply to '{what}'")
    if r.get("ok") != "1":
        return (f"{what}_wrong", " ".join(f"{k}={v}" for k, v in r.items()))
    return None


def run_steps(t, steps, out):
    r = {}
    for s in steps:
        r = t.cmd(s)
        b = bad(r, s.split()[0])
        if b:
            out.append(b)
            return False, r
    return True, r


def reply(t, line, out, timeout=120):
    """One command whose reply a check reads; a missing or failed reply is reported and None returned, so a check never
    compares a value the target did not send."""
    r = t.cmd(line, timeout)
    b = bad(r, line.split()[0])
    if b:
        out.append(b)
        return None
    return r


def gone(r, what, out):
    """True (and reported) when the target sent no reply: dead or hung, so the reply's values cannot be compared."""
    b = bad(r, what)
    if b and ("_dead" in r or "_hang" in r):
        out.append(b)
        return True
    return False


def attach_ok(a, out, what="attach"):
    st = a.attached()
    if st != 0:
        out.append((f"{what}_failed", f"status {st}: {a.out.text()[-200:]!r}"))
    return st == 0


def case_ready_inventory(d):
    out, info = [], {}
    for ready in (False, True):
        t = Target(ready=ready)
        t.cmd("init")
        s = t.cmd("status")
        t.finish()
        info[f"threads_{int(ready)}"] = s.get("threads")
        info[f"attach_thread_{int(ready)}"] = s.get("attach_thread")
    if info["attach_thread_1"] != "1" or info["attach_thread_0"] != "0":
        out.append(
            (
                "attach_thread_inventory",
                f"attach thread ready={info['attach_thread_1']} not ready={info['attach_thread_0']}",
            )
        )
    return out, info


def case_ready_launch_cost(d):
    out, info = [], {}
    for ready in (False, True):
        t = Target(ready=ready)
        if (
            not run_steps(t, ["init"], out)[0]
            or not (rate := reply(t, "rate 20000", out))
            or not run_steps(t, ["threads_start 8"], out)[0]
        ):
            t.kill()
            return out, info
        info[f"us_{int(ready)}"] = float(rate.get("us_per_launch", 0))
        time.sleep(3)
        thr = reply(t, "threads_stop", out)
        t.finish()
        if thr is None:
            return out, info
        info[f"thr8_launches_{int(ready)}"] = int(thr.get("launches", 0))
    if info["us_1"] > 1.25 * info["us_0"]:
        out.append(("slower_launches_attach_ready", f"{info['us_1']:.2f} us per launch against {info['us_0']:.2f}"))
    if info["thr8_launches_1"] < 0.8 * info["thr8_launches_0"]:
        out.append(
            (
                "lower_throughput_attach_ready",
                f"8 threads, 3 s: {info['thr8_launches_1']} launches against " f"{info['thr8_launches_0']}",
            )
        )
    return out, info


def case_ready_queue_leak(d):
    out, info = [], {}
    for ready in (False, True):
        t = Target(ready=ready)
        if (
            not run_steps(t, ["init"], out)[0]
            or not (s0 := reply(t, "status", out))
            or not run_steps(t, ["churn_start"], out)[0]
        ):
            t.kill()
            return out, info
        q0 = int(s0.get("kfd_queues", -1))
        time.sleep(4)
        r = t.cmd("churn_stop")
        if gone(r, "churn_stop", out) or not (s1 := reply(t, "status", out)):
            t.kill()
            return out, info
        t.finish()
        q1 = int(s1.get("kfd_queues", -1))
        info[f"cycles_{int(ready)}"], info[f"queues_added_{int(ready)}"] = r.get("cycles"), q1 - q0
        if r.get("ok") != "1":
            out.append(("churn_wrong", f"ready={ready}: {r}"))
    if info["queues_added_1"] > info["queues_added_0"] + 8:
        out.append(
            (
                "queues_never_destroyed",
                f"{info['queues_added_1']} KFD queues left after {info['cycles_1']} stream "
                f"create/destroy cycles (not attach-ready: {info['queues_added_0']})",
            )
        )
    return out, info


def case_before_gpu_init(d):
    out = []
    t = Target()
    a = Attacher(t.pid, d / "a", KT)
    st = a.attached(60)
    a.wait_end(30) if a.p.poll() is not None else a.detach()
    if st == 0:
        out.append(("attached_before_gpu_init", "attach reported success before the target used the GPU"))
    _ok, _ = run_steps(t, ["init", "launch 10"], out)
    _r, rc = t.finish()
    if rc not in (0, None):
        out.append(("exit", f"rc {rc}"))
    return out, {"attach_status": st}


def case_not_attach_ready(d):
    out = []
    t = Target(ready=False)
    if not run_steps(t, ["init"], out)[0]:
        t.kill()
        return out, {}
    a = Attacher(t.pid, d / "a", KT)
    st = a.attached(60)
    if st == 0:
        a.detach()
    else:
        a.wait_end(30)
    run_steps(t, ["launch 10"], out)
    _r, rc = t.finish()
    if rc not in (0, None):
        out.append(("exit", f"rc {rc}"))
    msg = a.out.text().strip().splitlines()[-1:] if a.out.text().strip() else ["-"]
    return out, {"attach_status": st, "message": msg[0][:80]}


def window_case(d, before, during, after, opts=KT, expect=None, detach_first=None):
    """before -> attach -> during -> detach (optionally after detach_first) -> after; expect: kernel name -> count."""
    out = []
    t = Target()
    ok, _ = run_steps(t, ["init", *before], out)
    if not ok:
        t.kill()
        return out, {}, None, None
    a = Attacher(t.pid, d / "a", opts)
    if not attach_ok(a, out):
        a.kill()
        time.sleep(1)
        if not t.alive():
            tail = " | ".join(x.strip() for x in t.out.text().strip().splitlines()[-3:])[:220]
            out.append(("target_died_during_attach", f"rc {t.p.poll()}: {tail}"))
        t.kill()
        return out, {}, None, None
    info = {"attach_s": f"{a.attach_s:.1f}"}
    run_steps(t, during, out)
    for s in detach_first or []:
        t.cmd(s)
    det = a.detach()
    info["detach_s"] = f"{det['s']:.1f}"
    if det.get("hung") or not det["ok"]:
        out.append(("detach_failed", f"hung={det.get('hung')} {det.get('error', '')} {a.out.text()[-160:]!r}"))
    run_steps(t, after, out)
    _r, rc = t.finish()
    if rc not in (0,):
        out.append(("exit", f"rc {rc}"))
    k = a.kernels()
    info["kernels"] = ",".join(f"{n}={c}" for n, c in sorted(k.items()))
    for name, n in (expect or {}).items():
        if k.get(name, 0) != n:
            out.append((f"records_{name}", f"{k.get(name, 0)} records, expected {n}"))
    return out, info, t, a


def case_exact_window(d):
    out, info, _, _ = window_case(d, ["launch 100"], ["launch 50"], ["launch 70"], expect={"k_count": 50})
    return out, info


def case_long_kernel_at_attach(d):
    out, info, _, _ = window_case(
        d, ["long_start 3000"], ["launch 20", "long_wait"], ["launch 10"], expect={"k_count": 20}
    )
    return out, info


def case_pmc_long_kernel(d):
    out, info, _, _ = window_case(
        d, ["long_start 3000"], ["launch 10", "long_wait"], ["launch 10"], opts=["--pmc", "SQ_WAVES"]
    )
    return out, info


def case_att_long_kernel(d):
    # thread trace with default parameters (no consecutive-kernel mode); the tracked-queue constructor runs the same
    # one-shot 1 s wait as for counters
    out, info, _, _ = window_case(d, ["long_start 3000"], ["launch 10", "long_wait"], ["launch 10"], opts=["--att"])
    return out, info


def counter_dispatches(d, kernel):
    """Dispatches of <kernel> with counter rows in every *counter_collection.csv below d."""
    ids = set()
    for f in Path(d).rglob("*counter_collection.csv"):
        with open(f, newline="", errors="replace") as fh:
            ids.update(
                r.get("Dispatch_Id") for r in csv.DictReader(fh) if norm_kernel(r.get("Kernel_Name") or "") == kernel
            )
    return len(ids)


def case_pmc_short_kernel(d):
    """Reference for pmc_long_kernel: the same --pmc attach while a 0.5 s kernel runs works, because
    the queue set-up packet completes behind the kernel before the one-shot 1 s wait runs out (the ticket's step 4: the
    set-up ends 1 ms after the kernel). A failure here is not that ticket."""
    out, info, _, a = window_case(
        d, ["long_start 500"], ["launch 10", "long_wait"], ["launch 10"], opts=["--pmc", "SQ_WAVES"]
    )
    if a is not None:
        sudo(["chown", "-R", f"{os.getuid()}:{os.getgid()}", str(a.d)])
        n = counter_dispatches(a.d, "k_count")
        info["k_count_counter_dispatches"] = n
        if n != 10:
            out.append(("counter_rows_k_count", f"{n} k_count dispatches with SQ_WAVES rows, expected 10"))
    return out, info


def case_new_queues_after_attach(d):
    # HIP maps new streams onto its existing hardware queues (GPU_MAX_HW_QUEUES, default 4), so these streams run on
    # queues created before the attach and are traced; kernels on HSA queues created after a --kernel-trace attach are
    # not: the attach new-queues case (rpo_366) checks that.
    out, info = [], {}
    for tag, opts in (("kernel", KT), ("sys", ["--sys-trace"])):
        o, i, _, _ = window_case(
            d / tag, [], ["newstreams 6", "launch 10"], [], opts=opts, expect={"k_new": 6, "k_count": 10}
        )
        out += [(f"{c}_{tag}", x) for c, x in o]
        info.update({f"{k}_{tag}": v for k, v in i.items()})
    return out, info


def case_churn_at_attach(d):
    out, info, _, _ = window_case(
        d, ["churn_start"], ["launch 20"], ["churn_stop", "launch 10"], expect={"k_count": 20}
    )
    return out, info


def case_modules_at_attach(d):
    out, info, _, _ = window_case(
        d, [f"modules_start {MODULE}"], ["launch 10"], ["modules_stop"], expect={"k_count": 10}
    )
    if float(info.get("detach_s", 0)) > 4:
        out.append(("slow_detach", f"detach took {info['detach_s']} s while modules were loaded and unloaded"))
    return out, info


def case_threads_at_attach(d):
    out, info, _, _ = window_case(
        d, ["threads_start 16"], ["launch 10"], ["threads_stop"], opts=["--hip-runtime-trace"]
    )
    return out, info


def case_capture_across_attach(d):
    out, info, _, _ = window_case(d, ["capture_start"], ["capture_end"], ["launch 10"], expect={"k_graph": 50})
    return out, info


def case_hostfn_at_attach(d):
    out, info, _, _ = window_case(d, ["hostfn_start"], ["hostfn_release", "launch 10"], [], expect={"k_count": 10})
    return out, info


def case_copy_at_detach(d):
    out, info, _, _ = window_case(d, [], ["copy_start"], ["copy_wait", "launch 10"], opts=[*KT, "--memory-copy-trace"])
    if float(info.get("detach_s", 0)) > 20:
        out.append(("slow_detach", f"detach took {info['detach_s']} s with copies in flight"))
    return out, info


def case_long_kernel_at_detach(d):
    out, info, _, _ = window_case(d, [], ["long_start 8000"], ["long_wait", "launch 10"])
    if float(info.get("detach_s", 0)) > 4:
        out.append(("slow_detach", f"detach took {info['detach_s']} s with an 8 s kernel in flight"))
    return out, info


def case_signals_across_attach(d):
    out = []
    t = Target()
    if not run_steps(t, ["init"], out)[0]:
        t.kill()
        return out, {}
    s0 = t.cmd("sigtest")
    if gone(s0, "sigtest", out):
        t.kill()
        return out, {}
    if s0.get("handler_ran") != "1":
        out.append(("harness_error", f"the app's handler did not run before any attach: {s0}"))
        t.kill()
        return out, {}
    a = Attacher(t.pid, d / "a", KT)
    if not attach_ok(a, out):
        a.kill(), t.kill()
        return out, {}
    s1 = t.cmd("sigtest")
    if gone(s1, "sigtest", out):
        a.kill(), t.kill()
        return out, {}
    a.detach()
    s2 = t.cmd("sigtest")
    if gone(s2, "sigtest", out):
        t.kill()
        return out, {}
    t.finish()
    for tag, s in (("attached", s1), ("after_detach", s2)):
        if s.get("handler_ran") != "1":
            out.append((f"app_handler_not_run_{tag}", f"{s}"))
    if not (s0.get("sigcgt") == s1.get("sigcgt") == s2.get("sigcgt")):
        out.append(
            ("sigcgt_changed", f"before {s0.get('sigcgt')} attached {s1.get('sigcgt')} after {s2.get('sigcgt')}")
        )
    return out, {"sigcgt": s0.get("sigcgt")}


SIGTERM_VARIANTS = (
    ("", "raise", KT),
    ("_external", "external", KT),
    ("_nosig", "raise", [*KT, "--disable-signal-handlers"]),
)


def case_app_sigterm_after_attach(d):
    """The application's own SIGTERM handler after an attach and detach: raise(SIGTERM), an external
    kill -TERM (as a job scheduler sends it), and raise(SIGTERM) after an attach with --disable-signal-handlers."""
    out, info = [], {}
    for sfx, how, opts in SIGTERM_VARIANTS:
        t = Target()
        if not run_steps(t, ["init"], out)[0] or not (s0 := reply(t, "sigterm_setup", out)):
            t.kill()
            return out, info
        a = Attacher(t.pid, d / f"a{sfx}", opts)
        if not attach_ok(a, out, f"attach{sfx}"):
            a.kill(), t.kill()
            return out, info
        a.detach()
        pos = len(t.out.text())
        if how == "raise":
            r = t.cmd("sigterm_raise")
        else:
            sudo(["kill", "-TERM", str(t.pid)])
            time.sleep(1)
            r = t.cmd("status") if t.alive() else {"_dead": t.rc()}
            if "_dead" not in r and "_hang" not in r:
                r = dict(r, handler_ran="1")  # the process survived the signal: its own handler took it
        extra = t.out.text()[pos:]
        absl = "SIGTERM" in extra and ("received" in extra or "@" in extra)
        if "_dead" in r and r["_dead"] in (-15, 143):
            out.append(
                (
                    f"app_sigterm_handler_replaced{sfx}",
                    f"after attach ({' '.join(opts)}) and detach, SIGTERM "
                    f"({how}) ended the process (rc {r['_dead']}) instead of "
                    f"running the app's own handler",
                )
            )
        elif "_dead" in r or "_hang" in r:
            out.append(bad(r, f"sigterm{sfx}"))
        elif r.get("handler_ran") != "1":
            out.append((f"app_sigterm_handler_not_run{sfx}", f"{r}"))
        if absl:
            out.append(
                (
                    f"failure_handler_output_on_sigterm{sfx}",
                    "a failure-signal stack dump was printed for the " "app's SIGTERM",
                )
            )
        if "_dead" not in r:
            t.finish()
        info[f"sigcgt_before{sfx}"] = s0.get("sigcgt")
        info[f"rc{sfx}"] = r.get("_dead", 0)
    return out, info


def case_residual_after_detach(d):
    out = []
    t = Target()
    if not run_steps(t, ["init"], out)[0] or not (x0 := reply(t, "rate 20000", out)):
        t.kill()
        return out, {}
    r0 = float(x0.get("us_per_launch", 0))
    a = Attacher(t.pid, d / "a", KT)
    if not attach_ok(a, out):
        a.kill(), t.kill()
        return out, {}
    xa = reply(t, "rate 20000", out)
    a.detach()
    x1 = reply(t, "rate 20000", out) if xa else None
    if not (xa and x1):
        t.kill()
        return out, {"us_before": r0}
    ra, r1 = float(xa.get("us_per_launch", 0)), float(x1.get("us_per_launch", 0))
    t.finish()
    if r1 > 1.25 * r0:
        out.append(
            ("slower_after_detach", f"{r1:.2f} us per launch after detach, {r0:.2f} before attach ({ra:.2f} attached)")
        )
    return out, {"us_before": r0, "us_attached": ra, "us_after": r1}


def case_env_after_detach(d):
    out = []
    t = Target()
    if not run_steps(t, ["init"], out)[0] or not (c0 := reply(t, "exec_child", out, 90)):
        t.kill()
        return out, {}
    a = Attacher(t.pid, d / "a", KT)
    if not attach_ok(a, out):
        a.kill(), t.kill()
        return out, {}
    run_steps(t, ["launch 10"], out)  # the session's own records: 10 k_count
    a.detach()
    k_session = a.kernels().get("k_count", 0)
    e = t.cmd("getenv")
    c1 = t.cmd("exec_child", 90)
    t.finish()
    k_after = a.kernels().get("k_count", 0)
    if c1.get("tool_loaded") == "1" and c0.get("tool_loaded") != "1":
        out.append(
            (
                "exec_child_profiled_after_detach",
                f"after detach ROCP_TOOL_LIBRARIES={e.get('tool_libraries')}, "
                f"tool_attached={e.get('tool_attached')}; an exec'd child loads the "
                f"profiler tool (before attach it did not)",
            )
        )
    # the child inherits the session's output path and file name: its trace must not replace the session's records
    if k_session != 10:
        out.append(("records_k_count", f"{k_session} session records after detach, expected 10"))
    elif k_after != k_session:
        out.append(
            (
                "session_trace_overwritten_by_child",
                f"the session's trace held {k_session} k_count records at detach "
                f"and {k_after} after the exec'd child ran (the child wrote its own "
                f"trace to the session's output path)",
            )
        )
    if c1.get("ok") != "1":
        out.append(("exec_child_failed", f"{c1}"))
    return out, {
        "env": f"{e.get('tool_libraries')}/{e.get('tool_attached')}",
        "child_tool": c1.get("tool_loaded"),
        "session_k_count": k_session,
        "after_child_k_count": k_after,
    }


def case_child_during_session(d):
    """A child exec'd while the session runs, with --attach-children=false (documented: attach only to the given PID;
    processes spawned after the attach are not profiled): it must not load the tool, and the session's own 10 records
    must survive, with the default output path (the child would write the session's file names) and with %pid%."""
    out, info = [], {}
    for sfx, out_pid in (("", False), ("_pid", True)):
        t = Target()
        if not run_steps(t, ["init"], out)[0] or not (c0 := reply(t, "exec_child", out, 90)):
            t.kill()
            return out, info
        a = Attacher(t.pid, d / f"a{sfx}", KT, out_pid=out_pid)
        if not attach_ok(a, out, f"attach{sfx}"):
            a.kill(), t.kill()
            return out, info
        run_steps(t, ["launch 10"], out)
        c1 = t.cmd("exec_child", 90)
        det = a.detach()
        if not det["ok"]:
            out.append((f"detach_failed{sfx}", f"{det.get('error') or 'no success line'}"))
        k = a.kernels().get("k_count", 0)
        t.finish()
        info.update(
            {
                f"child_tool_before{sfx}": c0.get("tool_loaded"),
                f"child_tool_during{sfx}": c1.get("tool_loaded"),
                f"session_k_count{sfx}": k,
            }
        )
        if out_pid:
            info["child_output_folders_pid"] = ",".join(a.other_outputs()) or "-"
        if c1.get("tool_loaded") == "1" and c0.get("tool_loaded") != "1":
            out.append(
                (
                    f"child_profiled_during_session{sfx}",
                    "a child exec'd during the session loads the profiler "
                    "tool although the session runs with --attach-children=false",
                )
            )
        if k != 10:
            out.append((f"records_k_count{sfx}", f"{k} session records, expected 10"))
        if c1.get("ok") != "1":
            out.append((f"exec_child_failed{sfx}", f"{c1}"))
    return out, info


def case_fork_after_detach(d):
    out, info, _, _ = window_case(d, [], ["launch 10"], ["fork_child"], expect={"k_count": 10})
    return out, info


CYCLE_LAUNCHES = 30000


def case_cycles(d):
    """10 attach/detach cycles of CYCLE_LAUNCHES traced kernels each. The first attach costs a one-time 25-46 MB
    (library
    load, tool and SDK state), reported apart; the leak is the growth from cycle 2 on, live heap of about 57 bytes
    per collected kernel record per cycle (1.7 MB here), so it is judged per record over cycles 2-10."""
    out = []
    t = Target()
    if not run_steps(t, ["init"], out)[0] or not (s0 := reply(t, "status", out)):
        t.kill()
        return out, {}
    counts, rss = [], [int(s0.get("rss_kb", 0))]
    for i in range(10):
        a = Attacher(t.pid, d / f"c{i}", KT)
        if not attach_ok(a, out, f"attach{i}"):
            a.kill()
            break
        launched = run_steps(t, [f"launch {CYCLE_LAUNCHES}"], out)[0]
        det = a.detach()
        if not det["ok"]:
            out.append((f"detach{i}_failed", a.out.text()[-160:]))
            break
        if not launched:
            break
        counts.append(a.kernels().get("k_count", 0))
        if os.environ.get("ROCM_TEST_PROFILER_KEEP_OUTPUTS") != "1":
            sudo(["rm", "-rf", str(d / f"c{i}")])
        s = reply(t, "status", out)
        if s is None:
            break
        rss.append(int(s.get("rss_kb", 0)))
    s1 = reply(t, "status", out) if t.alive() else None
    t.finish()
    wrong = [i for i, c in enumerate(counts) if c != CYCLE_LAUNCHES]
    if wrong:
        out.append(
            ("cycle_records_wrong", f"cycles {wrong}: {[counts[i] for i in wrong]} records (expected {CYCLE_LAUNCHES})")
        )
    info = {"cycles": len(counts), "threads": f"{s0.get('threads')}->{(s1 or {}).get('threads')}"}
    if len(rss) >= 2:
        info["first_attach_mb"] = f"{(rss[1] - rss[0]) / 1024:.1f}"
    if len(rss) >= 4:  # cycles 2.. : rss[1] is after cycle 1
        per_cycle_kb = (rss[-1] - rss[1]) / (len(rss) - 2)
        recs = sum(counts[1 : len(rss) - 1]) / (len(rss) - 2)
        per_rec = per_cycle_kb * 1024 / recs if recs else 0
        info.update(rss_mb_per_cycle_after_first=f"{per_cycle_kb / 1024:.2f}", rss_bytes_per_record=f"{per_rec:.0f}")
        if per_cycle_kb > 512 and per_rec > 20:
            out.append(
                (
                    "rss_grows_per_cycle",
                    f"{per_cycle_kb / 1024:.2f} MB RSS per cycle over cycles 2-{len(rss) - 1} "
                    f"({per_rec:.0f} bytes per kernel record; first attach "
                    f"{info['first_attach_mb']} MB once)",
                )
            )
    return out, info


def case_reattach_other_options(d):
    out = []
    t = Target()
    if not run_steps(t, ["init"], out)[0]:
        t.kill()
        return out, {}
    a = Attacher(t.pid, d / "a1", KT)
    if not attach_ok(a, out):
        a.kill(), t.kill()
        return out, {}
    a.detach()
    b = Attacher(t.pid, d / "a2", ["--hip-runtime-trace"])
    st = b.attached(60)
    if st == 0:
        b.detach()
    else:
        b.wait_end(30)
    r = t.cmd("launch 10")
    if bad(r, "launch"):
        out.append(("target_died_on_reattach_other_options", f"{bad(r, 'launch')[1]} (rocprofv3 status {st})"))
        return out, {"rocprofv3_status": st}
    sudo(["rm", "-f", f"/tmp/rocprofv3_attach_{t.pid}.pkl"])  # nosec B108 - rocprofv3's fixed state-file name
    c = Attacher(t.pid, d / "a3", ["--hip-runtime-trace"])
    st2 = c.attached(60)
    if st2 == 0:
        c.detach()
    else:
        c.wait_end(30)
    r = t.cmd("launch 10")
    if bad(r, "launch"):
        out.append(
            (
                "target_died_on_reattach_other_options_no_pkl",
                f"{bad(r, 'launch')[1]} (attach status {st2}); " f"{c.out.text()[-120:]!r}",
            )
        )
    t.finish()
    return out, {"second_attach_status": st, "third_attach_status_no_pkl": st2}


def attacher_gone_mid_window(d, sig):
    """rocprofv3 ended by <sig> after a successful attach, then 20 launches. With SIGTERM it should detach first
    (known defect: the session stays attached and the launches are written at the target's exit); with SIGKILL it
    cannot,
    so the records are reported only."""
    out = []
    t = Target()
    if not run_steps(t, ["init"], out)[0]:
        t.kill()
        return out, {}
    a = Attacher(t.pid, d / "a", KT)
    if not attach_ok(a, out):
        a.kill(), t.kill()
        return out, {}
    if sig == "KILL":
        a.kill()
    else:
        sudo(["kill", f"-{sig}", str(a.p.pid)])  # sudo relays it to rocprofv3
        a.wait_end(60)
    alive = t.alive()
    _ok, _ = run_steps(t, ["launch 20"], out)
    _r, rc = t.finish()
    n = a.kernels().get("k_count", 0)
    info = {"target_rc": rc, "records_after_attacher_ended": n, "target_alive_after_attacher": int(alive)}
    if rc != 0:
        out.append(
            ("target_exit_after_attacher_killed" if sig == "KILL" else "target_exit_after_attacher_sigterm", f"rc {rc}")
        )
    if sig != "KILL" and n:
        out.append(
            (
                "session_left_attached_after_sigterm",
                f"rocprofv3 ended on SIGTERM without detaching; {n} kernels "
                f"launched afterwards were traced and written at target exit",
            )
        )
    return out, info


def case_attacher_killed_mid_window(d):
    return attacher_gone_mid_window(d, "KILL")


def case_attacher_sigterm_mid_window(d):
    return attacher_gone_mid_window(d, "TERM")


def case_attacher_killed_during_injection(d):
    out = []
    t = Target()
    if not run_steps(t, ["init"], out)[0]:
        t.kill()
        return out, {}
    a = Attacher(t.pid, d / "a", KT, gdb=["-ex", "run", "-ex", "kill"])
    m = a.out.wait_for(r"Breakpoint 1, ", 90)
    a.wait_end(60)
    time.sleep(2)
    alive = t.alive()
    info = {"breakpoint_hit": int(bool(m))}
    if not m:
        out.append(("gdb_breakpoint_not_hit", a.out.text()[-200:]))
    if not alive:
        rc = t.p.poll()
        out.append(
            (
                "target_killed_with_attacher",
                f"the attacher died at its first PTRACE_CONT (code already written into "
                f"the target); the target ended with rc {rc}",
            )
        )
        info["target_rc"] = rc
        return out, info
    run_steps(t, ["launch 10"], out)
    _r, rc = t.finish()
    info["target_rc"] = rc
    return out, info


def case_attacher_sigint_during_injection(d):
    """Ctrl+C (SIGINT, the documented way to stop an attach session) delivered at the attacher's first PTRACE_CONT.
    Python defers KeyboardInterrupt until the attach call returns, so the target survives (SIGTERM there kills it),
    but rocprofv3 then exits without detaching: launches made after it ended must not be traced."""
    out = []
    t = Target()
    if not run_steps(t, ["init"], out)[0]:
        t.kill()
        return out, {}
    a = Attacher(
        t.pid,
        d / "a",
        KT,
        gdb=["-ex", "handle SIGINT nostop noprint pass", "-ex", "run", "-ex", "delete", "-ex", "signal SIGINT"],
    )
    m = a.out.wait_for(r"Breakpoint 1, ", 90)
    a.wait_end(90)
    time.sleep(2)
    info = {
        "breakpoint_hit": int(bool(m)),
        "keyboard_interrupt": int("KeyboardInterrupt" in a.out.text()),
        "attach_success": int(bool(re.search(r"Attaching to PID \d+ .*:: success", a.out.text()))),
    }
    if not m:
        out.append(("gdb_breakpoint_not_hit", a.out.text()[-200:]))
        t.kill()
        return out, info
    if not t.alive():
        out.append(
            (
                "target_killed_by_sigint_attacher",
                f"Ctrl+C to the attacher at its first PTRACE_CONT ended the " f"target (rc {t.p.poll()})",
            )
        )
        return out, info
    run_steps(t, ["launch 10"], out)  # rocprofv3 has ended: nothing may record these
    _r, rc = t.finish()
    info["target_rc"] = rc
    if rc != 0:
        out.append(("exit_after_sigint_attacher", f"rc {rc}"))
    n = a.kernels().get("k_count", 0)
    info["records_after_attacher_ended"] = n
    if n:
        out.append(
            (
                "session_left_attached_after_sigint",
                f"rocprofv3 ended on Ctrl+C without detaching; {n} kernels "
                f"launched afterwards were traced and written at target exit",
            )
        )
    return out, info


def case_attach_held_midway(d):
    out = []
    t = Target()
    if not run_steps(t, ["init"], out)[0]:
        t.kill()
        return out, {}
    a = Attacher(
        t.pid,
        d / "a",
        KT,
        duration_ms=15000,
        gdb=["-ex", "run", "-ex", "shell sleep 8", "-ex", "delete", "-ex", "continue"],
    )
    m = a.out.wait_for(r"Breakpoint 1, ", 90)
    if not m:
        out.append(("gdb_breakpoint_not_hit", a.out.text()[-200:]))
        a.kill(), t.kill()
        return out, {}
    _ok, _ = run_steps(t, ["churn_start", "launch 20", "rate 5000"], out)  # while the attach is held mid-injection
    st = a.attached(60)
    if st != 0:
        out.append(("attach_failed_after_hold", f"status {st}"))
    run_steps(t, ["launch 10"], out)
    det = a.wait_end(90)
    run_steps(t, ["churn_stop"], out)
    _r, rc = t.finish()
    if rc != 0:
        out.append(("exit", f"rc {rc}"))
    k = a.kernels()
    if st == 0 and k.get("k_count", 0) < 10:
        out.append(("records_k_count", f"{k.get('k_count', 0)} records, expected at least 10"))
    return out, {"kernels": ",".join(f"{n}={c}" for n, c in sorted(k.items())), "detached": det.get("ok")}


def case_gdb_and_attach(d):
    out, info = [], {}
    t = Target()
    if not run_steps(t, ["init"], out)[0]:
        t.kill()
        return out, {}
    g = subprocess.Popen(
        [*env_prefix(), "gdb", "-q", "-nx", "-batch", "-p", str(t.pid), "-ex", "shell sleep 12"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    time.sleep(4)
    a = Attacher(t.pid, d / "a1", KT)
    st = a.attached(60)
    info["attach_while_gdb"] = st
    a.wait_end(30) if st != 0 else a.detach()
    g.wait(timeout=60)
    if st == 0:
        out.append(("attached_while_gdb_attached", "attach succeeded while gdb was attached"))
    run_steps(t, ["launch 10"], out)
    a = Attacher(t.pid, d / "a2", KT)
    gdb_hung = False
    if attach_ok(a, out, "attach2"):
        run_steps(t, ["launch 10"], out)  # the session's own records
        info["gdb_during_session"] = gdb_info_threads(t.pid)
        info["state_after_gdb"] = proc_state(t.pid)
        gdb_hung = info["gdb_during_session"] == "hung"
        if gdb_hung:
            out.append(
                (
                    "gdb_hangs_during_session",
                    f"gdb -p did not finish in 40 s while rocprofv3 was attached; target "
                    f"state afterwards: {info['state_after_gdb']}",
                )
            )
            # the detach is asked for while the application is stopped, then SIGCONT; rocattach then takes
            # the next SIGTRAP stop as the end of the injected detach ("register_detach ... returned non-zero status"),
            # rocprofv3 still prints ":: success", the session's records are lost and the application hangs at exit
            try:
                a.p.stdin.write("\n")
                a.p.stdin.flush()
            except (BrokenPipeError, OSError):
                pass
            time.sleep(3)
            t.cont()
            det = a.wait_end(120)
        else:
            if info["state_after_gdb"].startswith("T"):  # gdb refused (rocprofv3 holds one thread) but stopped the rest
                out.append(
                    (
                        "target_left_stopped_after_gdb",
                        f"gdb -p {info['gdb_during_session']} while rocprofv3 was "
                        f"attached and left the target {info['state_after_gdb']} "
                        f"(resumed with SIGCONT)",
                    )
                )
                t.cont()
            det = a.detach()
        sfx = "_hang" if gdb_hung else ""
        info["detach_error"] = det.get("error") or "-"
        if not det["ok"]:
            out.append(
                (
                    f"detach_after_gdb{sfx}_failed",
                    (det.get("error") or "no success line") + " " + repr(a.out.text()[-160:]),
                )
            )
        k = a.kernels().get("k_count", 0)
        info["session_k_count"] = k
        if k != 10:
            out.append(
                (
                    "records_lost_after_gdb_hang" if gdb_hung else "records_k_count",
                    f"{k} of the session's 10 kernels in its trace after the detach",
                )
            )
    info["gdb_after_detach"] = gdb_info_threads(t.pid)
    if info["gdb_after_detach"] != "ok":
        out.append(("gdb_after_detach_failed", info["gdb_after_detach"]))
    run_steps(t, ["launch 10"], out)
    _rr, rc = t.finish()
    if rc == "hung" and gdb_hung:
        out.append(("exit_hung_after_gdb_hang", "the application hung at exit (exit handlers)"))
    elif rc != 0:
        out.append(("exit", f"rc {rc}"))
    return out, info


def attach_failure_message(txt):
    """The first line of a failed attach that says why (None when rocprofv3 ended without one)."""
    for line in txt.splitlines():
        if ATTACH_FAIL_MSG.search(line) and ":: success" not in line:
            return line.strip()[:160]
    return None


def case_sigstop_attach(d):
    """Attach to a stopped process (SIGSTOP before the attach). The attach runs injected code in the
    target, so it has to wait while the target is stopped: the defect is waiting without saying so. After SIGCONT the
    attach completes (a normal session) or fails with a message, and the application is not harmed; a failed attach
    with a message is fine."""
    out = []
    t = Target()
    if not run_steps(t, ["init"], out)[0]:
        t.kill()
        return out, {}
    sudo(["kill", "-STOP", str(t.pid)])
    a = Attacher(t.pid, d / "a", KT)
    st = a.attached(40)
    waiting = st == -2 and a.p.poll() is None
    info = {"attach_status_while_stopped": st, "attacher_waiting_while_stopped": int(waiting)}
    if waiting and not STOPPED_MSG.search(a.out.text()):
        last = (a.out.text().strip().splitlines() or ["-"])[-1][:120]
        out.append(
            (
                "attach_waits_silently_stopped_target",
                f"40 s with the target stopped and no message; rocprofv3's " f"last line: {last!r}",
            )
        )
    t.cont()
    if waiting:
        st = a.attached(60)
        info["attach_status_after_cont"] = st
    hung = st == -2 and a.p.poll() is None
    if hung:
        out.append(("attach_hung_after_cont", f"no attach result 60 s after SIGCONT: {a.out.text()[-160:]!r}"))
        a.kill()
    _ok, _ = run_steps(t, ["launch 10"], out)
    if st == 0:
        det = a.detach()
        if not det["ok"]:
            out.append(("detach_failed", a.out.text()[-160:]))
        if a.kernels().get("k_count", 0) != 10:
            out.append(("records_k_count", f"{a.kernels().get('k_count', 0)} records, expected 10"))
    elif not hung:
        if a.p.poll() is None:
            a.wait_end(30)
        msg = attach_failure_message(a.out.text())
        info["attach_failure_message"] = msg or "-"
        if msg is None:
            out.append(("attach_failed_silently_stopped_target", f"status {st}, no message: {a.out.text()[-160:]!r}"))
    state = proc_state(t.pid)
    r, rc = t.finish()
    if rc != 0:
        out.append(
            (
                "exit_after_stopped_attach",
                f"rc {rc} (attach status {st}); process state before exit: {state}; " f"reply to exit: {r}",
            )
        )
    return out, info


def case_stopped_at_session_end(d):
    """SIGSTOP (Ctrl-Z, a job-scheduler suspend) when the attach session ends: the detach is asked
    for while the target is stopped, SIGCONT follows STOP_WAIT_S later. The detach runs injected code in the target, so
    it has to wait; the defects are waiting without a message and, after SIGCONT, ':: success' for a detach that did
    not run (rocattach logs "returned non-zero status" first) while the session goes on to the target's exit. A detach
    that completes after SIGCONT (the session's 10 records only) or fails with a message and a non-zero exit is fine."""
    out = []
    t = Target()
    if not run_steps(t, ["init"], out)[0]:
        t.kill()
        return out, {}
    a = Attacher(t.pid, d / "a", KT)
    if not attach_ok(a, out):
        a.kill(), t.kill()
        return out, {}
    run_steps(t, ["launch 10"], out)  # the session's own records
    sudo(["kill", "-STOP", str(t.pid)])
    pos, tdet = len(a.out.text()), time.time()
    try:
        a.p.stdin.write("\n")
        a.p.stdin.flush()
    except (BrokenPipeError, OSError):
        pass
    time.sleep(STOP_WAIT_S)
    waiting = a.p.poll() is None
    said = a.out.text()[pos:]
    info = {"attacher_waiting_while_stopped": int(waiting)}
    if waiting and not STOPPED_MSG.search(said):
        out.append(
            (
                "detach_waits_silently_stopped_target",
                f"{STOP_WAIT_S} s after the detach was asked for with the "
                f"target stopped, no message; rocprofv3 printed since: "
                f"{said.strip()[-120:]!r}",
            )
        )
    t.cont()
    det = a.wait_end(120, tdet)
    success = bool(re.search(r"Detaching from PID .*:: success", a.out.text()[pos:]))
    info.update(detach_error=det.get("error") or "-", attacher_rc=det.get("rc"), detach_s=f"{det['s']:.1f}")
    run_steps(t, ["launch 10"], out)  # after the detach: not part of the session
    _r, rc = t.finish()
    k = a.kernels().get("k_count", 0)
    info["k_count_records"] = k
    if det.get("hung"):
        out.append(("detach_hung_after_cont", "rocprofv3 did not end within 120 s after SIGCONT"))
    elif det["ok"]:
        if k != 10:
            out.append(("records_k_count", f"{k} records after a detach that completed, expected the session's 10"))
    elif success:
        out.append(
            (
                "false_detach_success_stopped_target",
                f"{det['error']}, then ':: success' and exit {det.get('rc')}; "
                f"{k} k_count records at the target's exit (session: 10)",
            )
        )
    elif det.get("rc") == 0:
        out.append(("detach_failed_exit_0_stopped_target", f"{det['error']} with exit status 0"))
    if rc != 0:
        out.append(("exit_after_stopped_detach", f"rc {rc}"))
    return out, info


def case_attacher_sigterm_in_attach_call(d):
    """SIGTERM to rocprofv3 inside its attach call, no debugger (timeout -s TERM <delay> rocprofv3 --attach, one target
    per delay in ROCM_TEST_PROFILER_ATTACH_SIGTERM_DELAYS): while rocattach's injected code is in the target, the
    target dies of SIGTRAP when the tracer goes (MI325X 8 of 8 runs inside the call, 0.05-0.12 s). Timing-dependent:
    the runs that landed in the call and the hit rate are reported; a run that did not land is not judged."""
    out, runs = [], []
    for delay in SIGTERM_DELAYS:
        t = Target()
        if not run_steps(t, ["init"], out)[0]:
            t.kill()
            break
        a = Attacher(t.pid, d / f"a{delay:.2f}", KT, wrap=["timeout", "-s", "TERM", f"{delay:.2f}"])
        a.wait_end(30)
        time.sleep(2)
        txt = a.out.text()
        reached = (
            "attached"
            if re.search(r"Attaching to PID \d+ .*:: success", txt)
            else "in_attach_call" if "Attaching to PID" in txt else "before_attach_call"
        )
        alive = t.alive()
        if alive:
            run_steps(t, ["launch 10"], out)
            _, rc = t.finish()
        else:
            rc = t.rc()
        state = f"/tmp/rocprofv3_attach_{t.pid}"  # nosec B108 - rocprofv3's fixed state-file names
        sudo(["rm", "-f", f"{state}.pkl", f"{state}.session"])
        runs.append((delay, reached, alive, rc))
    in_call = [x for x in runs if x[1] == "in_attach_call"]
    killed = [x for x in in_call if not x[2] and x[3] in TRAP_RC]
    info = {
        "runs": len(runs),
        "in_attach_call": len(in_call),
        "killed_in_attach_call": len(killed),
        "per_delay": ",".join(f"{dl:.2f}:{rch}:{'alive' if al else 'rc' + str(rc)}" for dl, rch, al, rc in runs),
    }
    if not in_call:
        info["window_not_hit"] = 1
    if killed:
        out.append(
            (
                "target_killed_by_sigterm_in_attach_call",
                f"{len(killed)} of {len(in_call)} runs signalled inside "
                f"the attach call: the target died of SIGTRAP (delays "
                f"{','.join(f'{x[0]:.2f}' for x in killed)} s)",
            )
        )
    other = [x for x in runs if x not in killed and (not x[2] or x[3] not in (0, None))]
    if other:
        out.append(
            (
                "target_died_after_attacher_sigterm",
                ", ".join(f"{dl:.2f} s ({rch}): alive={int(al)} rc {rc}" for dl, rch, al, rc in other),
            )
        )
    return out, info


def case_exit_during_window(d):
    out = []
    t = Target()
    if not run_steps(t, ["init"], out)[0]:
        t.kill()
        return out, {}
    a = Attacher(t.pid, d / "a", KT)
    if not attach_ok(a, out):
        a.kill(), t.kill()
        return out, {}
    run_steps(t, ["launch 25"], out)
    t0 = time.time()
    _r, rc = t.finish(90)
    exit_s = time.time() - t0
    det = a.detach(120)
    if rc != 0:
        out.append(("target_exit_during_session", f"rc {rc} after {exit_s:.1f} s"))
    if exit_s > 30:
        out.append(("slow_exit_during_session", f"{exit_s:.1f} s"))
    n = a.kernels().get("k_count", 0)
    if n != 25:
        out.append(("records_k_count", f"{n} records, expected 25 (output written at target exit)"))
    if det.get("hung"):
        out.append(("attacher_hung_after_target_exit", "rocprofv3 did not end within 120 s"))
    return out, {"exit_s": f"{exit_s:.1f}", "attacher_rc": det.get("rc")}


START_UP = ("ready_inventory", "ready_launch_cost", "ready_queue_leak")  # attach-ready targets, nobody attaches
CASES = [
    ("ready_inventory", case_ready_inventory),
    ("ready_launch_cost", case_ready_launch_cost),
    ("ready_queue_leak", case_ready_queue_leak),
    ("before_gpu_init", case_before_gpu_init),
    ("not_attach_ready", case_not_attach_ready),
    ("exact_window", case_exact_window),
    ("long_kernel_at_attach", case_long_kernel_at_attach),
    ("pmc_long_kernel", case_pmc_long_kernel),
    ("att_long_kernel", case_att_long_kernel),
    ("pmc_short_kernel", case_pmc_short_kernel),
    ("new_queues_after_attach", case_new_queues_after_attach),
    ("churn_at_attach", case_churn_at_attach),
    ("modules_at_attach", case_modules_at_attach),
    ("threads_at_attach", case_threads_at_attach),
    ("capture_across_attach", case_capture_across_attach),
    ("hostfn_at_attach", case_hostfn_at_attach),
    ("copy_at_detach", case_copy_at_detach),
    ("long_kernel_at_detach", case_long_kernel_at_detach),
    ("signals_across_attach", case_signals_across_attach),
    ("app_sigterm_after_attach", case_app_sigterm_after_attach),
    ("residual_after_detach", case_residual_after_detach),
    ("env_after_detach", case_env_after_detach),
    ("child_during_session", case_child_during_session),
    ("fork_after_detach", case_fork_after_detach),
    ("cycles", case_cycles),
    ("reattach_other_options", case_reattach_other_options),
    ("attacher_killed_mid_window", case_attacher_killed_mid_window),
    ("attacher_sigterm_mid_window", case_attacher_sigterm_mid_window),
    ("attacher_sigterm_in_attach_call", case_attacher_sigterm_in_attach_call),
    ("attacher_killed_during_injection", case_attacher_killed_during_injection),
    ("attacher_sigint_during_injection", case_attacher_sigint_during_injection),
    ("attach_held_midway", case_attach_held_midway),
    ("gdb_and_attach", case_gdb_and_attach),
    ("sigstop_attach", case_sigstop_attach),
    ("stopped_at_session_end", case_stopped_at_session_end),
    ("exit_during_window", case_exit_during_window),
]


def main():
    if not (BIN / "attach_probe").exists():
        verdict("INFRA_ERROR", {"reason": "attach_probe_not_built"})
    if not privileged.root_access():  # a missing privilege, not a missing feature: BLOCKED
        verdict(
            "SKIP_NO_TOOL",
            {"reason": "needs_root_or_passwordless_sudo(ptrace_scope)", "detail": privileged.no_root_reason()},
        )
    global MODULE
    MODULE = build_file("interaction_module.hsaco")
    if MODULE is None:
        verdict("INFRA_ERROR", {"reason": "interaction_module.hsaco_not_built"})
    OUT.mkdir(parents=True, exist_ok=True)
    Target.logs = []
    try:
        ref, ref_bad = Target(ready=False), []
    except RuntimeError as e:
        verdict("INFRA_ERROR", {"reason": "target_does_not_start", "detail": str(e)[:120]})
    if ref.pid < 0:
        ref_bad.append(("no_ready_line", ""))
    elif run_steps(ref, ["init", "launch 10"], ref_bad)[0] and ref.finish()[1] != 0:
        ref_bad.append(("exit", ""))
    if ref_bad:
        ref.kill()
        (OUT / "reference_target.log").write_text(Target.logs[0].text())
        verdict("INFRA_ERROR", {"reason": "target_fails_without_attach_support", "detail": ref_bad[0][0]})
    has_gdb = sudo(["which", "gdb"]).returncode == 0 if AS_ROOT else shutil.which("gdb") is not None
    denied = ptrace_denied()
    if denied:
        log(f"attach cases skipped, start-up cases run ({denied})")
    want = os.environ.get("ROCM_TEST_PROFILER_ATTACH_CASES")
    new, known, allowed, harness, skipped = [], [], [], [], []
    ran: set = set()
    for name, fn in CASES:
        if want and name not in want.split(","):
            continue
        if denied and name not in START_UP:
            skipped.append(f"{name}:no_ptrace")
            continue
        if name in GDB_CASES and not has_gdb:
            skipped.append(f"{name}:no_gdb")
            continue
        if name in ATT_CASES and not hw_supports("att"):
            skipped.append(f"{name}:no_thread_trace_on_this_gpu")
            continue
        d = OUT / name
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        t0 = time.time()
        Target.logs, Attacher.logs = [], []
        try:
            found, info = fn(d)
        except Exception as e:
            found, info = [("harness_error", f"{type(e).__name__}: {e}")], {}
        for a in Attacher.logs:  # an attacher left by a failed step must not hold the next case's target
            if a.p.poll() is None:
                a.kill()
        log(f"{name:34} {time.time() - t0:5.1f}s " + " ".join(f"{k}={v}" for k, v in info.items()))
        (d / "target.log").write_text("\n=====\n".join(x.text() for x in Target.logs))
        (d / "attacher.log").write_text("\n=====\n".join(x.out.text() for x in Attacher.logs))
        if not any(check == "harness_error" for check, _ in found):
            ran.add((name, "attach"))
        for check, detail, tag in case_tags(name, found):
            item = f"{name}:{check}" + (f"({tag})" if tag else "")
            if check == "harness_error":
                harness.append(item)
                log(f"HARNESS ERROR {name}: {detail}")
            elif check in CHANGE_ONLY:
                allowed.append(item)
                log(f"CHANGE ({CHANGE_ONLY[check]}) {name}: {check}: {detail}")
            else:
                (known if tag else new).append(item)
                log(f"DEFECT {name}: {check}: {detail}" + (f" [known: {tag}]" if tag else ""))
        sudo(["pkill", "-9", "-f", "^" + str(BIN / "attach_probe")])
        if os.environ.get("ROCM_TEST_PROFILER_KEEP_OUTPUTS") != "1":
            sudo(["rm", "-rf", str(d)])
    ev = {
        "defects_new": len(new),
        "defects_known": len(known),
        "allowed_changes": len(allowed),
        "glibc": f"{GLIBC[0]}.{GLIBC[1]}",
    }
    if skipped:
        ev["skipped"] = ",".join(skipped)
    if denied:
        ev["attach_cases_not_run"] = denied[:300]
    if harness:
        ev["harness_errors"] = ",".join(harness)[:300]
    rules = [(c, None, key) for c, keys in CASE_KEYS.items() for key in keys]
    rules += [(c, None, key) for (c, _check), key in KNOWN_CASE.items()]
    chk = checked_keys(ran, rules)
    if new:
        verdict("FAIL", ev, new=new, known=known, reported=allowed, checked=chk)
    if harness:
        verdict("INFRA_ERROR", dict(ev, reason="harness_error"), known=known, reported=allowed)
    if known:
        verdict("FAIL", ev, known=known, reported=allowed, checked=chk)
    verdict("PASS", ev, reported=allowed, checked=chk)


if __name__ == "__main__":
    main()
