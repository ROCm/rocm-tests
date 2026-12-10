# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared helpers for the HIP graph low-ROI collapse drivers.

The drivers run on the node that owns the GPU. Exit codes: 0 pass, 1 fail,
2 machine cannot host the run (the pytest wrapper turns it into a skip), 3 bad usage.
"""

from __future__ import annotations

import atexit
import contextlib
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile

PASS, FAIL, SKIP, USAGE = 0, 1, 2, 3

RESULT_PREFIX = "HGLRESULT "

# "[hipGraph] BuildSyncPlan: 4 segments, 5 barrier packets, 3 completion signals"
# What the runtime actually materialised. Distinct from the gate's own estimate, which
# only counts segments with two or more cross-stream deps.
SYNC_PLAN_RE = re.compile(r"BuildSyncPlan:\s*(\d+)\s*segments,\s*(\d+)\s*barrier packets,\s*(\d+)\s*completion signals")

# "[hipGraph] Single-stream gate: ... -> collapse to single stream"
# Newer runtimes put "rule=N segments=N decided by slack:" before the work figures, so
# that prefix is optional.
GATE_RE = re.compile(
    r"Single-stream gate:.*?\bwork=(\d+)\s+critical_path=(\d+)\s+slack=(\d+)\s+"
    r"barrier_packets~=(\d+)\s+signals~=(\d+)\s+sync_cost=(\d+)\s+min_overlap=(\d+)\s*->\s*(.+)"
)

DEEP_GUARD_RE = re.compile(r"SelectStreamAssignment: deep graph \(max_level=(\d+)>4\)")

# Per subprocess call, not per test. A graph that stops collapsing can take minutes per
# launch, which should be reported rather than waited out.
DEFAULT_TIMEOUT = 900

# Profiling is slower than the bare run, counter passes especially so.
PROFILE_TIMEOUT = 1800

# Lowest speedup the correctness workload accepts from collapse.
RATIO_MIN = 1.05

# Timed repetitions; the median is used.
REPEATS = 5

_SCRATCH_ROOT: str | None = None
_CURRENT: Verdict | None = None


def install_signal_handlers() -> None:
    """Unwind normally on SIGTERM/SIGHUP so a running workload is killed with the driver."""
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: sys.exit(FAIL))


def say(msg: str) -> None:
    print(msg, flush=True)


def fail(msg: str) -> None:
    """Report through the verdict when there is one, so earlier failures are still printed."""
    if _CURRENT is not None:
        _CURRENT.check(False, msg)
        _CURRENT.finish()
    print(f"[FAIL] {msg}", flush=True)
    sys.exit(FAIL)


def skip(msg: str) -> None:
    """Exit as skipped, unless checks already failed: those must not be buried."""
    if _CURRENT is not None and _CURRENT.failures:
        _CURRENT.check(False, f"cannot continue: {msg}")
        _CURRENT.finish()
    print(f"[SKIP] {msg}", flush=True)
    sys.exit(SKIP)


def rocm_path() -> str:
    path = os.environ.get("ROCM_PATH", "")
    if not path:
        fail("ROCM_PATH is not set")
    return path


def build_dir() -> str:
    path = os.environ.get("HGL_BUILD_DIR", "")
    if not path or not os.path.isdir(path):
        fail("HGL_BUILD_DIR does not name the directory holding the workload binaries")
    return path


def binary(name: str) -> str:
    path = os.path.join(build_dir(), name)
    if not os.access(path, os.X_OK):
        # A missing binary is a broken build, not a machine that cannot host the run.
        fail(f"{path} was not built")
    return path


def scratch(prefix: str) -> str:
    """A temporary directory under one per-process root, removed at exit."""
    global _SCRATCH_ROOT
    if _SCRATCH_ROOT is None:
        _SCRATCH_ROOT = tempfile.mkdtemp(prefix="hgl-")
        atexit.register(shutil.rmtree, _SCRATCH_ROOT, ignore_errors=True)
    return tempfile.mkdtemp(prefix=prefix, dir=_SCRATCH_ROOT)


def child_env(min_overlap: int, log: bool = False, extra: dict | None = None) -> dict:
    """Environment for one workload run.

    CLASSIC_PATH, SEGMENT_SCHEDULING and COLLAPSE_RULE are pinned, not inherited: a stray
    value in any of them silently disables the change under test. Rule 0 selects the
    slack gate alone; the default rule 1 on newer runtimes collapses any graph with an
    uncaptured cross-stream edge before the gate runs, which these tests are not about.
    The PyFR driver overrides SEGMENT_SCHEDULING deliberately, since comparing its modes
    is the measurement.
    """
    env = dict(os.environ)
    env["DEBUG_HIP_GRAPH_CLASSIC_PATH"] = "0"
    env["DEBUG_HIP_GRAPH_COLLAPSE_RULE"] = "0"
    env["DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING"] = "0"
    env["DEBUG_HIP_GRAPH_MIN_OVERLAP"] = str(min_overlap)
    env["AMD_LOG_LEVEL"] = "5" if log else "0"
    if extra:
        env.update(extra)
    return env


def _kill_group(proc: subprocess.Popen) -> None:
    """SIGKILL the child's whole process group and reap it."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    with contextlib.suppress(Exception):
        proc.communicate()


def run_bounded(argv: list, timeout: int, soft: bool = False, **kw):
    """Run a command and kill its whole process group when it runs over time.

    A plain timeout kills the direct child only. rocprofv3 and PyFR both start the real
    GPU work as a grandchild, which would survive and keep the GPU busy while the suite
    moved on; other GPU work looks exactly like the defect to the next measurement.

    soft: return None on timeout rather than failing, for callers that treat a missing
    measurement as something to report instead of a dead run.
    """
    proc = subprocess.Popen(
        argv, start_new_session=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **kw
    )
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_group(proc)
        if soft:
            return None
        fail(f"no result within {timeout}s: {' '.join(argv)}")
    except BaseException:
        # The child runs in its own session, so an interrupt is not delivered to it.
        _kill_group(proc)
        raise
    return subprocess.CompletedProcess(argv, proc.returncode, out, err)


def run_workload(argv: list, min_overlap: int, log: bool = False, extra_env: dict | None = None):
    """Run a workload binary and return (returncode, results, stderr_text).

    ``results`` is the list of parsed HGLRESULT objects.
    """
    proc = run_bounded(argv, DEFAULT_TIMEOUT, env=child_env(min_overlap, log=log, extra=extra_env))
    results = []
    for line in proc.stdout.splitlines():
        if not line.startswith(RESULT_PREFIX):
            continue
        try:
            results.append(json.loads(line[len(RESULT_PREFIX) :]))
        except json.JSONDecodeError:
            # A truncated line means the process died mid-write; the caller's own
            # checks name the real failure.
            say(f"[WARN] unparsable result line: {line[:120]}")
    # Every workload emits a result per case on success. A clean exit with nothing parsed
    # would leave the caller's per-case checks with nothing to iterate, so the test would
    # pass on no evidence.
    if proc.returncode == 0 and not results:
        fail(f"exited 0 but emitted no results: {' '.join(argv)}")
    return proc.returncode, results, proc.stderr


def run_checked(argv: list, min_overlap: int, log: bool = False):
    """run_workload, ending the driver as skipped when the workload says it cannot run here."""
    rc, results, err = run_workload(argv, min_overlap, log=log)
    if rc == SKIP:
        skip("workload reported it cannot run here")
    return rc, results, err


def list_cases(exe: str) -> list:
    """Case names a workload advertises through --list."""
    proc = run_bounded([exe, "--list"], 300, env=child_env(2))
    return proc.stdout.split()


def sync_plan_totals(stderr_text: str) -> dict:
    """Sum materialised barrier packets and completion signals across all graphs."""
    graphs = barriers = signals = 0
    for m in SYNC_PLAN_RE.finditer(stderr_text):
        graphs += 1
        barriers += int(m.group(2))
        signals += int(m.group(3))
    return {"graphs": graphs, "barriers": barriers, "signals": signals}


def gate_decisions(stderr_text: str) -> list:
    """Every ROI gate verdict in the log, in order."""
    return [
        {
            "work": int(m.group(1)),
            "critical_path": int(m.group(2)),
            "slack": int(m.group(3)),
            "sync_cost": int(m.group(6)),
            "min_overlap": int(m.group(7)),
            "verdict": "collapse" if "collapse" in m.group(8) else "keep",
        }
        for m in GATE_RE.finditer(stderr_text)
    ]


def hit_depth_guard(stderr_text: str) -> bool:
    return DEEP_GUARD_RE.search(stderr_text) is not None


def require_gate_ran(stderr_text: str, what: str) -> None:
    """A run that produced no gate output measured nothing.

    The usual cause is DEBUG_HIP_GRAPH_CLASSIC_PATH leaking in from the environment,
    which bypasses the collapse logic entirely, or a ROCm build without the change.
    """
    if not SYNC_PLAN_RE.search(stderr_text) and not GATE_RE.search(stderr_text):
        fail(
            f"{what}: the runtime emitted no BuildSyncPlan or gate output, so nothing "
            f"was measured. Check DEBUG_HIP_GRAPH_CLASSIC_PATH is 0 and that this ROCm "
            f"build contains the low-ROI graph collapse change."
        )


def median_of(values: list) -> float:
    return statistics.median(values) if values else 0.0


def spread_pct(values: list) -> float:
    if len(values) < 2:
        return 0.0
    lo, hi = min(values), max(values)
    return 100.0 * (hi - lo) / lo if lo else 0.0


def line_fit(points: list):
    """Least squares fit of y = intercept + slope * x over [(x, y), ...].

    Returns (intercept, slope, r2), or None below three distinct x values: two points
    always sit on a line exactly, so r2 would read 1.0 and could not report that the
    relationship is not linear.
    """
    xs = [x for x, _ in points]
    if len(set(xs)) < 3:
        return None
    n = len(points)
    mx = sum(xs) / n
    my = sum(y for _, y in points) / n
    sxy = sum((x - mx) * (y - my) for x, y in points)
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sxy / sxx
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for _, y in points)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in points)
    return intercept, slope, 1.0 if ss_tot == 0 else 1.0 - ss_res / ss_tot


def shape_timings(results: list, key: str = "launch_avg_us") -> dict:
    return {r["case"]: r[key] for r in results if key in r}


def medians(runs: list) -> dict:
    """runs: list of {case: value} -> {case: median value}.

    Keys come from every run, not just the first, so a repeat that reported an extra
    case is not silently dropped.
    """
    cases = {case for r in runs for case in r}
    return {case: median_of([r[case] for r in runs if case in r]) for case in cases}


def timed_runs(argv: list, min_overlap: int, repeats: int, key: str = "launch_avg_us", carry: tuple | None = None):
    """Repeat a workload with logging off and return (per-case medians, per-run values).

    Logging must stay off: AMD_LOG_LEVEL=5 inflates per-launch time by roughly 10x.
    carry: ("field", dict) collects a static per-case value, such as a node count.
    """
    runs = []
    for _ in range(repeats):
        rc, results, _ = run_checked(argv, min_overlap)
        if rc != 0:
            fail(f"{os.path.basename(argv[0])} exited {rc}")
        if carry:
            field, into = carry
            into.update(shape_timings(results, field))
        runs.append(shape_timings(results, key))
    if not any(runs):
        fail(f"no result carried '{key}'; nothing to compare")
    return medians(runs), runs


class Verdict:
    """Collects checks so one run reports every problem, not just the first."""

    def __init__(self, name: str, results_path: str | None = None):
        global _CURRENT
        self.name = name
        self.failures: list = []
        self.warnings: list = []
        self.metrics: dict = {}
        self.checks = 0
        # Held here, not only passed to finish(), because fail() and skip() can end the
        # run before the driver reaches its own finish() call.
        self.results_path = results_path
        _CURRENT = self

    def check(self, ok: bool, message: str) -> bool:
        self.checks += 1
        if not ok:
            self.failures.append(message)
        return ok

    def warn(self, message: str) -> None:
        self.warnings.append(message)

    def record(self, key: str, value) -> None:
        self.metrics[key] = value

    def report(self) -> None:
        """Print every recorded measurement, grouped by metric family."""
        if not self.metrics:
            return
        say(f"[DATA] {self.name}")
        width = max(len(k) for k in self.metrics)
        family = None
        for key in sorted(self.metrics):
            head = key.split(".", 1)[0]
            if family is not None and head != family:
                say("")
            family = head
            say(f"  {key:<{width}}  {self.metrics[key]}")

    def finish(self, results_path: str | None = None) -> None:
        self.report()
        for w in self.warnings:
            say(f"[WARN] {w}")
        path = results_path or self.results_path
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(self.metrics, fh, indent=2, sort_keys=True)
            say(f"results: {path}")
        if self.failures:
            for f in self.failures:
                say(f"[FAIL] {f}")
            say(f"[FAIL] {self.name}: {len(self.failures)} of {self.checks} check(s) failed")
            sys.exit(FAIL)
        say(f"[PASS] {self.name}: {self.checks} check(s) passed")
        sys.exit(PASS)
