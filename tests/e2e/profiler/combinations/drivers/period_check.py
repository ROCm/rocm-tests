# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Collection-period oracle: records outside the windows are absent, records inside are complete.

The windows come from the run itself: with ROCPROF_COLLECTION_PERIOD_TESTING=true rocprofv3 writes
``<output>_collection_periods.log`` with ``label:begin:end`` lines (delay, start, duration, stop; one block per cycle,
``--`` between blocks), on the records' clock (rocprofiler-sdk-tool collection_period_cntrl; the SDK's own
collection-period test reads the same file). Collection is on from a block's ``start`` to its ``stop``. As in that test,
each transition gets a guard of max(8 x the start/stop call's span, 2 ms).

Judged:
- cut: the windows excluded part of the work (0 < records < records without the period);
- host records (API calls) outside: at most one per thread and off window (a thread that read the active context just
  before stop and was descheduled; the SDK test's tolerance); ROCTx ranges are not judged (a range record carries its
  push time);
- GPU records outside, one check per record kind (kernel, copy, counter rows: ``collection_period_gpu_outside_<kind>``,
  so a counter-only defect does not hide a kernel or copy record outside the windows): a record whose launching call is
  outside every window (beyond that one tolerated call); without a launching call in the trace, a record that starts
  before the first window (a GPU record cannot start before its dispatch);
- inside exact: every HIP launch call made between a window's start call returning and its stop call has its kernels
  (hipLaunchKernel 1, hipGraphLaunch one per graph node; a launch during a stream capture dispatches nothing); counter
  rows and kernel records name the same dispatches; without launching calls, every hole in the recorded dispatch ids
  (the counter path numbers every dispatch) falls on an off window, one hole per off window at most.
Standard library only (runs on the node).
"""

from __future__ import annotations

import collections
from dataclasses import dataclass
import itertools
from pathlib import Path

GUARD_MIN_NS = 2_000_000
CORE_MARGIN_NS = 1_000_000
# a dispatch's GPU start may trail its launch by the queue ahead of it (tens of ms for 600 queued 4 MiB copies, or a
# first scratch allocation)
LAUNCH_LAG_NS = 200_000_000
GPU_KINDS = ("kernel", "copy", "pmc")
HIP_LAUNCH = {"hipLaunchKernel", "hipExtLaunchKernel", "hipModuleLaunchKernel", "hipLaunchKernelExC", "hipGraphLaunch"}
# a launch between these on its thread records a graph node instead of dispatching
CAPTURE_BEGIN = {"hipStreamBeginCapture", "hipStreamBeginCaptureToGraph"}
CAPTURE_END = {"hipStreamEndCapture"}


@dataclass(frozen=True)
class Window:
    beg: int  # start call entered
    end: int | None  # stop call returned; None: still open when the process ended
    g_beg: int
    g_end: int
    on: int = 0  # start call returned: collection is on
    off: int | None = None  # stop call entered


@dataclass(frozen=True)
class Api:
    rid: int
    tid: int
    start: int
    end: int
    name: str
    category: str = ""
    parent: int | None = None


@dataclass(frozen=True)
class Gpu:
    kind: str  # kernel | copy | pmc
    start: int
    launcher: int | None = None  # rid of the innermost API call that launched it
    dispatch_id: int | None = None


def parse_log(text):
    """Windows from the period log; [] when it holds no start."""
    blocks, cur = [], None
    for ln in text.splitlines():
        ln = ln.strip()
        if ln == "--":
            cur = {}
            blocks.append(cur)
            continue
        parts = ln.split(":")
        if len(parts) != 3 or cur is None:
            continue
        try:
            cur[parts[0]] = (int(parts[1]), int(parts[2]))
        except ValueError:
            continue
    out = []
    for b in blocks:
        if "start" not in b:
            continue
        s = b["start"]
        g_beg = max(8 * (s[1] - s[0]), GUARD_MIN_NS)
        if "stop" in b:
            e = b["stop"]
            out.append(Window(s[0], e[1], g_beg, max(8 * (e[1] - e[0]), GUARD_MIN_NS), s[1], e[0]))
        else:
            out.append(Window(s[0], None, g_beg, GUARD_MIN_NS, s[1], None))
    return out


def find_log(run_dir):
    logs = sorted(Path(run_dir).rglob("*collection_periods.log"))
    return logs[0] if logs else None


def off_gap(wins, t):
    """None when t is inside a window or its guards, else the index of the off window holding t (0: before the
    first window, i: after window i-1)."""
    for i, w in enumerate(wins):
        if t < w.beg - w.g_beg:
            return i
        if w.end is None or t <= w.end + w.g_end:
            return None
    return len(wins)


def in_core(wins, a, b):
    """[a, b] lies between one window's start call returning and its stop call (1 ms margins): a call made then
    ran while collection was on."""
    return any(w.on + CORE_MARGIN_NS <= a and (w.off is None or b <= w.off - CORE_MARGIN_NS) and a <= b for w in wins)


def off_cores(wins):
    """(begin, end) of each off window shrunk by its guards; the first starts at 0, the last ends at None."""
    out, prev = [], 0
    for w in wins:
        out.append((prev, w.beg - w.g_beg))
        if w.end is None:
            return out
        prev = w.end + w.g_end
    out.append((prev, None))
    return out


def judge(  # noqa: C901 - one block per judged property
    wins, api, gpu, *, full, primary="kernel", launch_counts=None, pmc_ids=None, holes_judged=True
):
    """[(check, ok, detail)] for one run. full: records of the primary GPU domain without the period; launch_counts:
    {HIP launch name: allowed kernel counts} (None: not judged)."""
    out = []
    prim = [g for g in gpu if g.kind == primary]
    out.append(
        (
            "collection_period_cut",
            0 < len(prim) < full,
            f"{len(prim)} of {full} {primary} records inside {len(wins)} windows (0: nothing recorded inside; "
            f"{full}: the windows excluded nothing)",
        )
    )
    by_id = {a.rid: a for a in api}
    # host records outside the windows
    off = collections.defaultdict(list)
    ranges = 0
    for a in api:
        if "RANGE" in a.category:
            ranges += 1
            continue
        gi = off_gap(wins, a.start)
        if gi is not None:
            off[(gi, a.tid)].append(a)
    tolerated = {k: v[0].rid for k, v in off.items() if len(v) == 1}
    many = {k: v for k, v in off.items() if len(v) > 1}
    worst = max(many.items(), key=lambda kv: len(kv[1]), default=None)
    out.append(
        (
            "collection_period_api_outside",
            not many,
            f"{sum(map(len, off.values()))} API records in off windows; tolerated one in-flight call per thread and "
            f"off window: {len(tolerated)}; more than one: {len(many)}"
            + (
                f" (off window {worst[0][0]} thread {worst[0][1]}: {len(worst[1])}, first {worst[1][0].name})"
                if worst
                else ""
            )
            + (f"; ROCTx ranges not judged: {ranges}" if ranges else ""),
        )
    )
    # GPU records outside the windows, per record kind
    first = wins[0].beg - wins[0].g_beg if wins else 0
    for kind in GPU_KINDS:
        recs = [g for g in gpu if g.kind == kind]
        if not recs:
            continue
        via_call = early = bad_call = 0
        for g in recs:
            a = by_id.get(g.launcher) if g.launcher is not None else None
            if a is not None:
                via_call += 1
                gi = off_gap(wins, a.start)
                if gi is not None and tolerated.get((gi, a.tid)) != a.rid:
                    bad_call += 1
            elif g.start < first:
                early += 1
        out.append(
            (
                f"collection_period_gpu_outside_{kind}",
                not (bad_call or early),
                f"{len(recs)} {kind} records: launched outside the windows {bad_call} (of {via_call} with a launching "
                f"call), started before the first window {early}",
            )
        )
    # inside exact
    # with launch counts (the HIP runtime API was traced) the check is made even when the API records are empty:
    # then no launch call is inside the windows and it fails
    if launch_counts is not None:
        out.append(_launches_exact(wins, api, gpu, by_id, launch_counts))
    if pmc_ids is not None:
        kid = {g.dispatch_id for g in gpu if g.kind == "kernel"}
        pid = set(pmc_ids)
        out.append(
            (
                "collection_period_pmc_matches_kernels",
                bool(kid) and kid == pid,
                f"kernel records {len(kid)}, dispatches with counter rows {len(pid)}, without rows {len(kid - pid)}, "
                f"rows without a kernel record {len(pid - kid)}",
            )
        )
    if holes_judged:
        out.append(_holes_on_off_windows(wins, [g for g in prim if g.dispatch_id is not None]))
    return out


def _hip_call(a, by_id, by_tid):
    """The HIP launch call a launching API record belongs to: itself, an ancestor (rocpd parent ids), or the HIP
    launch call on its thread that holds it in time (CSV has no parent ids)."""
    cur, hops = a, 0
    while cur is not None and hops < 64:
        if cur.name in HIP_LAUNCH:
            return cur
        cur, hops = by_id.get(cur.parent) if cur.parent is not None else None, hops + 1
    return next((c for c in by_tid.get(a.tid, []) if c.start <= a.start <= c.end), None)


def _captured(api):
    """rids of launch calls made during a stream capture; a thread whose first capture call in the trace ends a
    capture was capturing from the start of the trace (its begin fell outside the windows)."""
    out, by_tid = set(), collections.defaultdict(list)
    for a in api:
        if a.name in HIP_LAUNCH | CAPTURE_BEGIN | CAPTURE_END:
            by_tid[a.tid].append(a)
    for calls in by_tid.values():
        calls.sort(key=lambda a: a.start)
        first = next((a.name for a in calls if a.name in CAPTURE_BEGIN | CAPTURE_END), "")
        on = first in CAPTURE_END
        for a in calls:
            if a.name in CAPTURE_BEGIN:
                on = True
            elif a.name in CAPTURE_END:
                on = False
            elif on:
                out.add(a.rid)
    return out


def _launches_exact(wins, api, gpu, by_id, launch_counts):
    captured = _captured(api)
    by_tid = collections.defaultdict(list)
    for a in api:
        if a.name in HIP_LAUNCH and a.rid not in captured:
            by_tid[a.tid].append(a)
    per = collections.Counter()
    for g in gpu:
        if g.kind == "kernel" and g.launcher in by_id:
            c = _hip_call(by_id[g.launcher], by_id, by_tid)
            if c is not None:
                per[c.rid] += 1
    calls = [c for v in by_tid.values() for c in v if c.name in launch_counts and in_core(wins, c.start, c.end)]
    if not calls and any(a.name.startswith("hip") for a in api):
        # HIP API records exist, but no launch call lies wholly inside a window (timing): nothing to compare
        return (
            "collection_period_launches_exact",
            True,
            "0 launch calls inside the windows: not judged (HIP API records exist; no launch call lies wholly "
            "inside a window)",
        )
    wrong = [c for c in calls if per[c.rid] not in launch_counts[c.name]]
    first = (
        f": first {wrong[0].name} with {per[wrong[0].rid]} kernel records "
        f"(allowed {sorted(launch_counts[wrong[0].name])})"
        if wrong
        else ""
    )
    return (
        "collection_period_launches_exact",
        bool(calls) and not wrong,
        f"{len(calls)} launch calls inside the windows, wrong kernel count {len(wrong)}{first}"
        + (f"; launches during a stream capture not judged: {len(captured)}" if captured else ""),
    )


def _holes_on_off_windows(wins, recs):
    """Each hole in the recorded dispatch ids needs its own off window between the records around it."""
    recs = sorted(recs, key=lambda g: g.dispatch_id)
    cores = off_cores(wins)
    holes = [(a, b) for a, b in itertools.pairwise(recs) if b.dispatch_id > a.dispatch_id + 1]
    used, unmatched = -1, 0
    for a, b in holes:
        for i in range(used + 1, len(cores)):
            lo, hi = cores[i]
            if lo < b.start and (hi is None or hi > a.start - LAUNCH_LAG_NS):
                used = i
                break
        else:
            unmatched += 1
    return (
        "collection_period_dispatch_holes",
        bool(recs) and not unmatched,
        f"{len(recs)} dispatch ids, {len(holes)} holes, holes not on an off window {unmatched}",
    )
