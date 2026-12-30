# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""torch.profiler completeness on HIP-graph replay: the one check of the sessions ``drivers/graph_profile_sessions.py``
runs (``drivers/torch_graph_profile.py`` in several processes). Used by the PyTorch sub-area's graph replay case and by
the known-bad control of this sub-area, so the control checks the same code.

The expected session set: process "small" (4, 16 and 64 nodes) once, process "big" (256 to 2,048 nodes) once per
repeat, and process "delay" (256 to 2,048 nodes with a 20 ms wait before the stop) twice; each process records a graph
and an eager session per size. ``graph_check`` fails the check on

- a process that did not exit 0 (``node_helper.exit_status``: a crash, a hang at its time limit, a process not started),
- a session of the set that is missing (a process that died before its later sizes, a lost delay control),
- a graph session without a stop delay that lost at most one replay's kernels (the stop/flush race: records of the
  last replay that arrive after a single flush are dropped; ``race``),
- any other loss: with the delay, more than one replay, or an eager session (``lost``).
"""

from __future__ import annotations

import collections
import re

from tests.common.profiler.node_helper.exit_status import crash_blocks, judge_exit

SMALL = (4, 16, 64)
BIG = (256, 512, 1024, 2048)
DELAY_RUNS = 2

LINE = re.compile(
    r"TORCH_GRAPH mode=(graph|eager) nodes=(\d+) replays=\d+ expected=(\d+) got=(\d+)(?: delay_ms=(\d+))?"
)
RUN = re.compile(r"^GRAPH_RUN set=(\w+) run=(\d+) rc=(\S+)(.*)$", re.M)


def expected_sessions(repeats: int) -> collections.Counter:
    """{session key: count} of the full set for *repeats* big processes (keys 'graph_256', 'eager_4_delay', ...)."""
    want: collections.Counter = collections.Counter()
    for mode in ("graph", "eager"):
        for n in SMALL:
            want[f"{mode}_{n}"] += 1
        for n in BIG:
            want[f"{mode}_{n}"] += repeats
            want[f"{mode}_{n}_delay"] += DELAY_RUNS
    return want


def _rc(v: str) -> int | None:
    try:
        return int(v)
    except ValueError:
        return None


def _run_failures(text: str, runs: list) -> tuple[list[str], dict]:
    """(processes that did not exit 0, {process: the crash lines the runner printed after it})."""
    failed, crashes = [], {}
    blocks = crash_blocks(text)
    for tag, n, rc, rest in runs:
        c = judge_exit(_rc(rc), profiled=True, where=f"{tag}{n}")
        if c:
            failed.append(f"{tag}{n}:{'not_started' if 'not_started' in rest else c.check}(rc={rc})")
            lines = next((v for k, v in blocks.items() if k.startswith(f"GRAPH_RUN set={tag} run={n} ")), [])
            if lines:
                crashes[f"{tag}{n}"] = " | ".join(lines)[:900]
    return failed, crashes


def graph_check(text: str) -> tuple[str, dict]:
    """('PASS' | 'FAIL' | 'NONE', evidence) of the sessions' output. 'NONE': neither a TORCH_GRAPH nor a GRAPH_RUN line.
    Evidence: ``sessions``, ``short_<key>`` (short/total), ``run_failed`` (processes that did not exit 0), ``missing``
    (sessions of the set not recorded, as key:got/want), ``race`` (the stop/flush race), ``lost`` (other losses)."""
    text = text or ""
    m = LINE.findall(text)
    runs = RUN.findall(text)
    if not m and not runs:
        return "NONE", {}
    sess: dict = collections.defaultdict(lambda: [0, 0])
    race, lost = [], []
    for mode, n, e, g, d in m:
        n, e, g, d = int(n), int(e), int(g), int(d or 0)
        key = f"{mode}_{n}" + ("_delay" if d else "")
        sess[key][1] += 1
        if g == e:
            continue
        sess[key][0] += 1
        item = f"{key}:{g}/{e}"
        (race if mode == "graph" and not d and 0 <= e - g <= n else lost).append(item)
    failed, crashes = _run_failures(text, runs)
    repeats = sum(1 for tag, *_ in runs if tag == "big")
    want = expected_sessions(repeats)
    got = {k: t for k, (_s, t) in sess.items()}
    missing = [f"{k}:{got.get(k, 0)}/{w}" for k, w in sorted(want.items()) if got.get(k, 0) < w]
    if not runs:
        missing.insert(0, "process_results(no_GRAPH_RUN_lines)")
    elif not repeats:
        missing.insert(0, "big_processes(none_run)")
    ev: dict = {f"short_{k}": f"{s}/{t}" for k, (s, t) in sorted(sess.items()) if s or k.startswith("graph_")}
    ev["sessions"] = len(m)
    ev["processes"] = len(runs)
    if failed:
        ev["run_failed"] = ",".join(failed[:8])
    for k, v in list(crashes.items())[:3]:
        ev[f"crash_{k}"] = v  # where the process died: its signature (stack frames, glog lines, pool release)
    if missing:
        ev["missing"] = ",".join(missing[:8]) + (f",+{len(missing) - 8}" if len(missing) > 8 else "")
    if lost:
        ev["lost"] = ",".join(lost[:6])
    if race:
        ev["race"] = ",".join(race[:6])
    return ("FAIL" if failed or missing or lost or race else "PASS"), ev
