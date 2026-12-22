# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run a workload under a live rocprofv3 attach session that starts at a point the workload chooses (node side).

The workload, started attach-ready (ROCP_TOOL_ATTACH=1) with PROFILER_TEST_ATTACH_GATE=<file>, prints "GATE pid=<pid>"
once its GPU runtime is up (the attach thread only exists after HSA initialization) and waits for <file>. The driver
attaches rocprofv3 to that pid, waits for success or refusal, creates the file and lets the workload go on;
when the workload then prints "DETACH pid=<pid>" and waits for <file>.detached, the driver sends Enter to the attacher
(detach from the live process), creates <file>.detached and lets the workload exit. detach_ok is None when the target
ended before the detach. A detach counts as done only when rocprofv3 printed "Detaching from PID ... :: success" with no
"returned non-zero status" or "Detachment failed" line in its detach output and the target is still alive afterwards:
rocprofv3 can print ":: success" after a failed injected detach, and the session's records are then lost.
Output goes to <d>/rp/<pid>/ (-d rp/%pid%) and only the target's own folder is counted: processes the target starts
during the session can load the tool and write the same file names; their folders are listed in other_process_outputs.
Attach needs root under ptrace_scope=1, so outside a root shell the workload and the attacher both run with sudo (a root
attacher must not attach to a user's process; privileged.as_root). The workload gets PASS_ENV, the PROFILER_TEST_*,
ROCP_TOOL_ATTACH, PYTORCH_* and TORCHINDUCTOR_* variables and every variable the caller set or changed, the attacher
ATTACHER_ENV, each passed by name: run it only on a test node whose paths and these variables the test user controls.
Both run in <d>: the profiler keeps temporary files in <cwd>/.rocprofv3, and a root-owned one left in a shared directory
makes later non-root runs from there abort.
Progress: one line per phase on stdout ("[attach-session] gate ...", "attached ...", "detach ...", "done ...") and the
target's and the attacher's lines as they come ("[target] ...", "[attacher] ..."), so a caller's no-output limit
measures the session's progress, not its whole length.
"""

from __future__ import annotations

import collections
import contextlib
import csv
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time

try:
    from . import privileged
except ImportError:  # node side
    import privileged  # type: ignore[no-redef]

GATE_VAR = "PROFILER_TEST_ATTACH_GATE"
# ROCPROFILER_QUEUE_INTERPOSITION is passed whenever the caller's env has it, so a target run with sudo sees the same
# queue path as one run as root (callers that must not inherit it remove it from env)
PASS_ENV = (
    "PATH",
    "LD_LIBRARY_PATH",
    "ROCM_PATH",
    "ROCR_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "PYTHONPATH",
    "HSA_DISABLE_COREDUMP_ON_EXCEPTION",
    "DEBUG_HIP_IGNORE_STREAM_PRIORITY",
    "TORCHINDUCTOR_CACHE_DIR",
    "TRITON_CACHE_DIR",
    "PYTHONDONTWRITEBYTECODE",
    "HF_HUB_OFFLINE",
    "ROCPROFILER_QUEUE_INTERPOSITION",
)
DETACH_ERROR = re.compile(r"returned non-zero status|Detachment failed|Traceback")
ATTACHER_ENV = ("PATH", "LD_LIBRARY_PATH", "ROCM_PATH", "HOME", "PYTHONPATH")
# rocprofiler-sdk-rocattach's console line when the kernel refuses its PTRACE_SEIZE of the target with EPERM
PTRACE_DENIED_RE = re.compile(r"ptrace call failed\. errno: 1 - Operation not permitted\. params\(PTRACE_SEIZE")
CAP_SYS_PTRACE = 19
_PROBE_TARGET = "import os, time; print('PID', os.getpid(), flush=True); time.sleep(60)"
_PROBE_TRACER = (
    "import ctypes, ctypes.util, sys\n"
    "libc = ctypes.CDLL(ctypes.util.find_library('c') or 'libc.so.6', use_errno=True)\n"
    "libc.ptrace.argtypes = [ctypes.c_long, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p]\n"
    "rc = libc.ptrace(0x4206, int(sys.argv[1]), None, None)\n"  # PTRACE_SEIZE: no stop; detached when this exits
    "cap = [x.split()[1] for x in open('/proc/self/status') if x.startswith('CapEff:')]\n"
    "print('SEIZE', rc, ctypes.get_errno(), cap[0] if cap else '-', flush=True)\n"
)
_ptrace_probe: dict | None = None


def norm_kernel(name: str) -> str:
    """Kernel name without arguments and without the code-object descriptor suffix (.kd, ' [clone .kd]')."""
    return re.sub(r"(\.kd| \[clone \.kd\])$", "", name.split("(")[0])


def kernel_records(d, bad: list | None = None) -> collections.Counter:
    """Kernel names (normalized) over every *kernel_trace.csv below d; a file that cannot be read to the end counts up
    to that point and is appended to *bad* (also a file without a Kernel_Name column)."""
    c: collections.Counter = collections.Counter()
    for f in Path(d).rglob("*kernel_trace.csv"):
        try:
            with open(f, newline="", errors="replace") as fh:
                for r in csv.DictReader(fh):
                    if r.get("Kernel_Name") is None:
                        raise KeyError("Kernel_Name")
                    c[norm_kernel(r["Kernel_Name"])] += 1
        except (OSError, KeyError, csv.Error):
            if bad is not None:
                bad.append(str(f))
    return c


def progress(text):
    print(f"[attach-session] {text}", flush=True)


class _Reader(threading.Thread):
    def __init__(self, pipe, echo=""):
        super().__init__(daemon=True)
        self.pipe, self.buf, self.lock, self.echo, self.line = pipe, "", threading.Lock(), echo, ""
        self.start()

    def run(self):
        for chunk in iter(lambda: self.pipe.read(1), ""):
            with self.lock:
                self.buf += chunk
            if self.echo:
                self.line += chunk
                if chunk == "\n":
                    print(f"[{self.echo}] {self.line.rstrip()}", flush=True)
                    self.line = ""

    def text(self):
        with self.lock:
            return self.buf

    def wait_for(self, pattern, timeout, done=None):
        rx, end = re.compile(pattern, re.M), time.time() + timeout
        while time.time() < end:
            m = rx.search(self.text())
            if m:
                return m
            if done is not None and done():
                self.join(2)  # the process ended: read what is still in the pipe
                return rx.search(self.text())
            time.sleep(0.05)
        return None


def need_sudo() -> bool:
    return os.geteuid() != 0


def _wrap(cmd, env, sudo):
    """cmd as root with the variables it needs passed by name (privileged.NoRootAccessError without root access)."""
    if not sudo:
        return cmd
    keep = {k: env[k] for k in PASS_ENV if k in env}
    keep.update(
        {
            k: v
            for k, v in env.items()
            if k.startswith(("PROFILER_TEST_", "ROCP_TOOL_ATTACH", "PYTORCH_", "TORCHINDUCTOR_"))
        }
    )
    keep.update({k: v for k, v in env.items() if os.environ.get(k) != v})  # everything the caller set or changed
    return privileged.as_root(cmd, keep)


def _kill(p, sudo):
    if sudo:
        privileged.run_as_root(["pkill", "-9", "-s", str(p.pid)], timeout=60)
    else:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
        p.wait(timeout=30)


def ptrace_probe(sudo=None):
    """Whether the attacher of run_with_attach may PTRACE_SEIZE a process it did not start, as rocprofv3 --attach
    does: a sleeping target and a separate tracer process (not its parent, so Yama's ptrace_scope applies as it does to
    a real attach), both run as the attach runs them (as root, else with sudo -n). Returns {permitted (True, False, or
    None when the probe could not run), errno, ptrace_scope, cap_sys_ptrace, detail}; cached per process."""
    global _ptrace_probe
    if _ptrace_probe is not None:
        return _ptrace_probe
    sudo = need_sudo() if sudo is None else sudo
    env = {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH") if k in os.environ}
    try:
        scope = Path("/proc/sys/kernel/yama/ptrace_scope").read_text().strip()
    except OSError:
        scope = "none"
    res = {"permitted": None, "errno": None, "ptrace_scope": scope, "cap_sys_ptrace": None, "detail": ""}
    if sudo and not privileged.root_access():
        res["detail"] = f"probe not run: no root access ({privileged.no_root_reason()})"
        _ptrace_probe = res
        return res
    t = subprocess.Popen(
        _wrap([sys.executable, "-c", _PROBE_TARGET], env, sudo),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    out = _Reader(t.stdout)
    try:
        m = out.wait_for(r"^PID (\d+)", 60, done=lambda: t.poll() is not None)
        if not m:
            res["detail"] = "probe target did not start: " + out.text().strip()[-200:]
            return res
        r = subprocess.run(
            _wrap([sys.executable, "-c", _PROBE_TRACER, m.group(1)], env, sudo),
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=120,
        )
        s = re.search(r"^SEIZE (-?\d+) (\d+) (\S+)", r.stdout, re.M)
        if not s:
            res["detail"] = "probe tracer gave no result: " + (r.stdout + r.stderr).strip()[-200:]
            return res
        err = int(s.group(2))
        res.update(permitted=s.group(1) == "0", errno=None if s.group(1) == "0" else err)
        if s.group(3) != "-":
            res["cap_sys_ptrace"] = bool(int(s.group(3), 16) >> CAP_SYS_PTRACE & 1)
        if not res["permitted"]:
            res["detail"] = f"PTRACE_SEIZE: errno {err} ({os.strerror(err)})"
    except (OSError, subprocess.SubprocessError) as e:
        res["detail"] = f"probe failed: {e}"
    finally:
        _kill(t, sudo)
    _ptrace_probe = res
    return res


def ptrace_denied(sudo=None):
    """Why rocprofv3 --attach cannot attach to any process on this node ('' when it can, or when the probe could not
    tell): the kernel refuses PTRACE_SEIZE of a process the attacher did not start."""
    p = ptrace_probe(sudo)
    if p["permitted"] is not False:
        return ""
    cap = {True: "present", False: "missing"}.get(p["cap_sys_ptrace"], "unknown")
    return (
        f"rocprofv3 --attach cannot ptrace a running process here: {p['detail']} for a process the attacher did not "
        f"start (Yama ptrace_scope={p['ptrace_scope']}, CAP_SYS_PTRACE {cap}; a container needs --cap-add SYS_PTRACE)"
    )


def detach_console(attacher_txt):
    """(ok, reason) from rocprofv3's console of its detach: everything after its last "Detaching. Please wait" line (or,
    without it, after the attach's success line). A failed injected detach is logged there ("returned non-zero status")
    just before rocprofv3's own "Detaching from PID ... :: success", so the success line alone proves nothing."""
    i = attacher_txt.rfind("Detaching. Please wait")
    if i < 0:
        m = list(re.finditer(r"Attaching to PID \d+ .*:: success", attacher_txt))
        i = m[-1].end() if m else 0
    seg = attacher_txt[i:]
    if "Detaching from PID" not in seg:
        return False, "no_detach_line"
    err = DETACH_ERROR.search(seg)
    if err:
        return False, "error_line:" + err.group(0).replace(" ", "_")
    if not re.search(r"Detaching from PID .*:: success", seg):
        return False, "no_success_line"
    return True, ""


def detach_result(attacher_txt, alive_after, records, expect_records=True):
    """(ok, reason) of a detach from a live target: detach_console, the target alive afterwards and (expect_records)
    session records written."""
    ok, why = detach_console(attacher_txt)
    if not ok:
        return ok, why
    if not alive_after:
        return False, "target_ended_at_detach"
    if expect_records and not records:
        return False, "no_session_records_after_detach"
    return True, ""


def _owner_fix(d, sudo):
    if sudo:
        privileged.run_as_root(["chown", "-R", f"{os.getuid()}:{os.getgid()}", str(d)], timeout=300)


def run_with_attach(  # noqa: C901 - one timed attach/detach sequence, kept in order
    cmd,
    env,
    d,
    rocprofv3,
    rp_opts=("--kernel-trace",),
    timeout=900,
    sudo=None,
    preexec_fn=None,
    settle=0.0,
    expect_records=False,
):
    """Returns dict(rc, wall, txt, attach_status (0 = attached, >0 refused/failed, None = never reached the gate),
    attach_s, attach_msg, detach_ok (None if the target ended first), detach_error, detach_s, target_alive_at_detach,
    kernels (Counter of the target's own output), other_process_outputs, records_at_detach, attacher_txt)."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    sudo = need_sudo() if sudo is None else sudo
    gate = d / "attach_gate"
    gate.unlink(missing_ok=True)
    env = dict(env, ROCP_TOOL_ATTACH="1", **{GATE_VAR: str(gate)})
    t0 = time.time()
    if sudo and not privileged.root_access():
        why = f"no root access for the attach session: {privileged.no_root_reason()}"
        progress(why)
        return dict(
            rc=126,
            wall=0.0,
            txt=why,
            attach_status=None,
            attach_s=None,
            attach_msg=why,
            detach_ok=None,
            kernels=collections.Counter(),
            rp_dirs=[],
            target_pid=None,
            error=why,
        )
    progress(f"starting the target: {cmd[0]}")
    p = subprocess.Popen(
        _wrap(cmd, env, sudo),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
        preexec_fn=preexec_fn,
        cwd=str(d),
    )
    out = _Reader(p.stdout, echo="target")
    res = dict(attach_status=None, attach_s=None, attach_msg="", detach_ok=None, kernels=collections.Counter())
    m = out.wait_for(r"^GATE pid=(\d+)", 300, done=lambda: p.poll() is not None)
    a, pid = None, None
    progress(f"gate {'pid=' + m.group(1) if m else 'not reached'} after {time.time() - t0:.1f} s")
    if m:
        pid = int(m.group(1))
        acmd = [
            rocprofv3,
            "--attach",
            str(pid),
            "--attach-children=false",
            "-d",
            str(d / "rp" / "%pid%"),
            "-o",
            "run",
            "--output-format",
            "csv",
            "--attach-sync-output",
            *list(rp_opts),
        ]
        ta = time.time()
        aenv = {k: os.environ[k] for k in ATTACHER_ENV if k in os.environ}
        a = subprocess.Popen(
            _wrap(acmd, aenv, sudo),
            env=aenv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
            cwd=str(d),
        )
        aout = _Reader(a.stdout, echo="attacher")
        ok_rx = r"Attaching to PID \d+ .*:: success"
        am = aout.wait_for(
            ok_rx + r"|returned non-zero status (\d+)|Traceback|Error", 90, done=lambda: a.poll() is not None
        )
        if am and "success" not in am.group(0) and "status" not in am.group(0):
            # an error line may be a warning printed before the attach completes: refused only without success soon
            am = aout.wait_for(ok_rx, 5, done=lambda: a.poll() is not None) or am
        res["attach_s"] = round(time.time() - ta, 2)
        if am and "success" in am.group(0):
            res["attach_status"] = 0
        else:
            s = re.search(r"returned non-zero status (\d+)", aout.text())
            res["attach_status"] = int(s.group(1)) if s else -1
            lines = [x for x in aout.text().strip().splitlines() if x.strip()]
            res["attach_msg"] = (lines[-1] if lines else "")[:160]
        res["_aout"] = aout
        progress(f"attached status={res['attach_status']} after {res['attach_s']} s")
    detached = Path(str(gate) + ".detached")
    detached.unlink(missing_ok=True)
    if res["attach_status"] != 0:
        detached.touch()
    elif settle:
        time.sleep(settle)
    gate.touch()
    end = t0 + timeout
    if a is not None and res["attach_status"] == 0:
        dm = out.wait_for(r"^DETACH pid=", max(1, end - time.time()), done=lambda: p.poll() is not None)
        res["target_alive_at_detach"] = bool(dm) and p.poll() is None
        progress(f"detach (target alive: {res['target_alive_at_detach']})")
        td = time.time()
        try:
            a.stdin.write("\n")
            a.stdin.flush()
        except (BrokenPipeError, OSError):
            pass
        try:
            a.wait(timeout=180)
        except subprocess.TimeoutExpired:
            _kill(a, sudo)
        res["detach_s"] = round(time.time() - td, 2)
        if res["target_alive_at_detach"]:
            alive_after = p.poll() is None
            _owner_fix(d / "rp", sudo)
            bad_at_detach: list = []
            n = sum(kernel_records(d / "rp" / str(pid), bad_at_detach).values())
            ok, why = detach_result(res["_aout"].text(), alive_after, n, expect_records)
            res.update(detach_ok=ok, detach_error=why, records_at_detach=n, unreadable_at_detach=len(bad_at_detach))
        detached.touch()
    try:
        p.wait(timeout=max(10, end - time.time()))
        rc = p.returncode
    except subprocess.TimeoutExpired:
        _kill(p, sudo)
        rc = 124
    res["wall"] = time.time() - t0
    if a is not None and a.poll() is None:
        try:
            a.stdin.write("\n")
            a.stdin.flush()
            a.wait(timeout=120)
        except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
            _kill(a, sudo)
    _owner_fix(d, sudo)  # the target also ran as root in d (its .rocprofv3 too), attached or not
    rp = d / "rp"
    res["rp_dirs"] = sorted(x.name for x in rp.iterdir() if x.is_dir()) if rp.is_dir() else []
    if a is not None:
        bad: list = []
        res["kernels"] = kernel_records(rp / str(pid), bad)
        res["unreadable_kernel_files"] = bad
        res["other_process_outputs"] = [x for x in res["rp_dirs"] if x != str(pid)]
    if "_aout" in res:
        res["attacher_txt"] = res.pop("_aout").text()
    time.sleep(0.2)
    res.update(rc=rc, txt=out.text(), target_pid=pid)
    progress(f"done rc={rc} after {res['wall']:.1f} s")
    return res
