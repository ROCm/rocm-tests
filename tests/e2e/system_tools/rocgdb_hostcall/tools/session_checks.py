# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Verdicts for one ROCgdb session over hostcall_printf, read from its log."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import os
import re

HC_LINE_RE = re.compile(r"^HC launch=(\d+) wg=(\d+)$")
# ROCgdb's listing of the source line has "launch=%d", which this does not match.
HC_PART_RE = re.compile(r"HC launch=\d")
HC_START_RE = re.compile(r"^HC_START pid=(\d+) bdf=(\S+) workgroups=\d+ launches=\d+$")
HC_DONE_RE = re.compile(r"^HC_DONE launches=(\d+)$")
EXITED_OK_RE = re.compile(r"^\[Inferior 1 \(process \d+\) exited normally\]$")
# A breakpoint with several locations is reported as "Breakpoint 1.2,".
BP_HIT_RE = re.compile(r"hit Breakpoint \d+(?:\.\d+)?, .*\bhostcall_kernel \(launch=\d+\) at (\S+):(\d+)$")
FRAME0_RE = re.compile(r"^#0\s+(?:0x[0-9a-f]+ in )?(\S+) \(.*\) at (\S+):(\d+)$")
STAMP_RE = re.compile(r"^(ROCGDB_INTERRUPTED|ROCGDB_RESUMING)=(\d+\.\d+)$")
FATAL_RE = re.compile(
    r"fatal error|failed to suspend|SIGSEGV|SIGBUS|SIGABRT|SIGILL|internal-error|"
    r"narrowing error|could not allocate debugger memory|"
    r"Per-queue memory reserved for the debugger is missing|"
    r"amd[-_]dbgapi.*(?:error|fail)|wave_stop .* failed",
    re.IGNORECASE,
)
CMD_MARKER = "ROCGDB_CMD_INTERRUPT"
STOP_TEXT = "received signal SIGINT"
SOURCE_NAME = "hostcall_printf.hip"
EXPECTED_HITS = 2


@dataclass
class Session:
    """What a ROCgdb session was asked to do, and the log it left."""

    kind: str
    lines: list[str]
    returncode: int
    workgroups: int
    launches: int
    bdf: str
    printf_line: int = 0
    rocm: str = ""
    sent_after: int = -1
    threshold: int = 0
    hold: float = 0.0


@dataclass
class Checks:
    """Named verdicts of one session."""

    session: str
    items: list[dict] = field(default_factory=list)

    def add(self, name: str, ok: bool, detail: str) -> None:
        """Record one verdict."""
        self.items.append({"session": self.session, "name": name, "ok": bool(ok), "detail": detail})


def find_start(lines: list[str]) -> tuple[str, str]:
    """PID and PCI address the program printed, or empty strings."""
    for line in lines:
        match = HC_START_RE.match(line)
        if match:
            return match.group(1), match.group(2).lower()
    return "", ""


def check_output(checks: Checks, lines: list[str], workgroups: int, launches: int) -> None:
    """Every kernel printf line is present exactly once and none is merged with other output."""
    seen: Counter = Counter()
    malformed = 0
    for line in lines:
        match = HC_LINE_RE.match(line)
        if match:
            seen[(int(match.group(1)), int(match.group(2)))] += 1
        elif HC_PART_RE.search(line):
            malformed += 1
    good = sum(1 for launch, group in seen if launch < launches and group < workgroups)
    expected = workgroups * launches
    duplicated = sum(seen.values()) - len(seen)
    unexpected = len(seen) - good
    checks.add(
        "kernel printf lines",
        good == expected and not duplicated and not unexpected and not malformed,
        f"{good} of {expected} expected lines, {duplicated} duplicated, {unexpected} unexpected, {malformed} malformed",
    )


def check_ring(checks: Checks, values: list[int], expected: int | None) -> None:
    """The runtime logged only the forced ring buffer value. None means the mode was not forced."""
    if expected is not None:
        checks.add("ring buffer mode", values == [expected], f"device_mem_ring_buf {values}, expected [{expected}]")


def _check_breakpoint(checks: Checks, run: Session) -> None:
    """Both stops are in the kernel at the printf line, on its dispatch, with the HIP runtime under test."""
    hits = [line for line in run.lines if "hit Breakpoint" in line]
    found = [BP_HIT_RE.search(line) for line in hits]
    good = [m for m in found if m and _at_printf(m.group(1), m.group(2), run)]
    checks.add(
        "breakpoint hits",
        len(hits) == len(good) == EXPECTED_HITS,
        f"{len(good)} of {len(hits)} stop(s) at line {run.printf_line}, expected {EXPECTED_HITS}",
    )

    marks = [i for i, line in enumerate(run.lines) if re.match(r"^ROCGDB_STOP_\d$", line)]
    bounds = [*marks, len(run.lines)]
    frames = []
    for stop in range(len(marks)):
        first = next((line for line in run.lines[bounds[stop] : bounds[stop + 1]] if line.startswith("#0")), "")
        match = FRAME0_RE.match(first)
        frames.append(bool(match and match.group(1) == "hostcall_kernel" and _at_printf(*match.group(2, 3), run)))
    checks.add("stop location", frames == [True] * EXPECTED_HITS, f"frame 0 at the kernel printf per stop: {frames}")

    current = [line for line in run.lines if "AMDGPU Dispatch" in line and line.lstrip().startswith("*")]
    checks.add(
        "current dispatch",
        bool(current) and all("hostcall_kernel" in line for line in current),
        f"{len(current)} current dispatch row(s): {current[:1]}",
    )
    libs = [ln.split()[-1] for ln in run.lines if "libamdhip64" in ln and ln.lstrip().startswith("0x")]
    root = os.path.realpath(run.rocm) + os.sep
    checks.add(
        "HIP runtime",
        bool(libs) and all(os.path.realpath(lib).startswith(root) for lib in libs),
        f"loaded {libs}, expected under {root}",
    )


def _at_printf(path: str, line: str, run: Session) -> bool:
    return os.path.basename(path) == SOURCE_NAME and int(line) == run.printf_line


def _check_async_stop(checks: Checks, run: Session) -> None:
    """One stop, inside a launch that is still printing, with the GPU silent until the resume."""
    commands = [i for i, line in enumerate(run.lines) if line == CMD_MARKER]
    stops = [i for i, line in enumerate(run.lines) if STOP_TEXT in line]
    checks.add(
        "sent while printing",
        run.sent_after >= run.threshold,
        f"sent after {run.sent_after} line(s), threshold {run.threshold} (-1: never sent)",
    )
    if run.kind == "interrupt":
        ok = len(commands) == len(stops) == 1 and stops[0] > commands[0]
    else:
        ok = len(stops) == 1 and not commands
    checks.add("one stop", ok, f"{len(stops)} SIGINT stop(s), {len(commands)} interrupt command(s)")

    stamps: dict[str, tuple[int, float]] = {}
    for i, line in enumerate(run.lines):
        match = STAMP_RE.match(line)
        if match:
            stamps.setdefault(match.group(1), (i, float(match.group(2))))
    begin, end = stamps.get("ROCGDB_INTERRUPTED"), stamps.get("ROCGDB_RESUMING")
    if begin is None or end is None or begin[0] >= end[0]:
        checks.add("stop window", False, "the stop and resume markers are missing or out of order")
        return

    before: Counter = Counter()
    after: Counter = Counter()
    inside = 0
    for i, line in enumerate(run.lines):
        match = HC_LINE_RE.match(line)
        if match:
            if i < begin[0]:
                before[match.group(1)] += 1
            elif i > end[0]:
                after[match.group(1)] += 1
            else:
                inside += 1
    # A stop between two launches also has output on both sides, so one launch must span the stop.
    split = sorted(set(before) & set(after))
    checks.add(
        "output in flight",
        bool(split),
        f"launches on both sides of the stop: {split} ({sum(before.values())} before, {sum(after.values())} after)",
    )
    held = end[1] - begin[1]
    checks.add(
        "stopped while held",
        inside == 0 and held >= run.hold - 0.5,
        f"{inside} line(s) printed during a {held:.1f} s stop, expected 0 over {run.hold - 0.5:.1f} s",
    )
    window = run.lines[begin[0] : end[0]]
    dispatches = sum("AMDGPU Dispatch" in line and "hostcall_kernel" in line for line in window)
    waves = sum("AMDGPU Wave" in line for line in window)
    checks.add("kernel active at the stop", dispatches and waves, f"{dispatches} dispatch(es), {waves} wave(s) listed")


def check_session(run: Session) -> Checks:
    """Judge one ROCgdb session."""
    checks = Checks(run.kind)
    timed_out = " (timed out)" if run.returncode in (124, 137) else ""
    checks.add("rocgdb session", run.returncode == 0, f"exit code {run.returncode}{timed_out}")
    check_output(checks, run.lines, run.workgroups, run.launches)
    bdf = find_start(run.lines)[1]
    checks.add("GPU placement", bdf == run.bdf, f"ran on {bdf or 'unknown'}, expected {run.bdf}")
    done = [m.group(1) for m in map(HC_DONE_RE.match, run.lines) if m]
    exited = any(EXITED_OK_RE.match(line) for line in run.lines)
    checks.add(
        "program completed",
        done == [str(run.launches)] and exited,
        f"HC_DONE {done}, exited normally: {exited}",
    )
    fatal = [line for line in run.lines if FATAL_RE.search(line)]
    checks.add("no debugger or runtime error", not fatal, f"error lines: {[line[:160] for line in fatal[:3]]}")
    if run.kind == "breakpoint":
        _check_breakpoint(checks, run)
    else:
        _check_async_stop(checks, run)
    return checks
