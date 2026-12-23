# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Profiler cost per traced event, measured on the node in the same session: the reference timing cases judge against.

rocprofiler-sdk publishes no per-dispatch or per-call cost (its documentation and skills give none), so a timing case
whose workload is launch-bound measures one here instead of using a fixed table: two small loops run on the test's GPU
without a profiler and under the case's exact profiler options (same environment, same queue path), and their records
under the profiler are counted:

- dispatch loop: one tiny kernel N times (PyTorch ``x.add_(1)``; HIP ``api_overhead_bench launch``);
- call loop: one cheap HIP runtime call N times without a kernel (PyTorch ``torch.cuda.current_stream().query()``, i.e.
  ``hipStreamQuery``; HIP ``api_overhead_bench streamquery``);
- graph loop (PyTorch only, ``measure(graph=True)``): a captured GPU graph of GRAPH_NODES tiny kernels replayed, for
  cases whose kernels run as graph nodes (one iteration = one kernel node).

From the added time per iteration and the records per iteration (start-up records included, so records per iteration
are slightly over-estimated):

  call_us     = call loop's added time per iteration / its API records per iteration (0 when no API is traced)
  dispatch_us = dispatch loop's added time per iteration - its API records per iteration x call_us
  graph_us    = graph loop's added time per kernel node - its API records per node x call_us

A loop whose added time is below NOISE_FLOOR (1%) of its unprofiled time per iteration gives no reference
(``unmeasurable``: the cases report INCONCLUSIVE instead of allowing a cost of 0). This holds for the call loop too
when the profiler traces its API calls (at least 0.5 API records per iteration); when it traces none, call_us is 0.

A workload's reference cost is kernels x dispatch_us + API records x call_us, both counted in the workload's own trace
(``Reference.cost_us``). ``judge()`` FAILs only when the added time is above REF_FACTOR (2) times the reference plus the
unprofiled noise; above twice the reference but within the noise is INCONCLUSIVE. The tier limit in percent is reported
by the cases, not judged. A loop that fails without a profiler makes the reference unknown (the case's INFRA_ERROR); a
loop that fails under the profiler is a finding of the case.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import re

REF_FACTOR = 2.0
TORCH_ITERS = 20000
BENCH_ITERS = 20000
GRAPH_NODES = 64
NOISE_FLOOR = 0.01

# one process per loop: kind (dispatch | call | graph) and iterations come from argv; prints one REFLOOP line (graph:
# per kernel node, iterations = kernel nodes run)
TORCH_LOOP = """
import statistics, sys, time
import torch
kind, n, nodes = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 64
x = torch.zeros(1, device="cuda")
s = torch.cuda.current_stream()
per = 1
if kind == "graph":
    side = torch.cuda.Stream()
    side.wait_stream(s)
    with torch.cuda.stream(side):
        for _ in range(3):
            x.add_(1)
    s.wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(nodes):
            x.add_(1)
    step, per = g.replay, nodes
elif kind == "dispatch":
    step = lambda: x.add_(1)
else:
    step = lambda: s.query()
warm, reps_n = max(1, 1000 // per), max(1, n // per)
for _ in range(warm):
    step()
torch.cuda.synchronize()
reps = []
for _ in range(5):
    t = time.perf_counter()
    for _ in range(reps_n):
        step()
    torch.cuda.synchronize()
    reps.append((time.perf_counter() - t) / (reps_n * per) * 1e9)
print(f"REFLOOP kind={kind} iters={(warm + 5 * reps_n) * per} ns_per_iter={statistics.median(reps):.1f}", flush=True)
"""
REFLOOP = re.compile(r"^REFLOOP kind=(\w+) iters=(\d+) ns_per_iter=([0-9.]+)", re.M)
BENCH = re.compile(r"^BENCH op=(\w+) threads=\d+ count=(\d+) ns_per_op=([0-9.]+)", re.M)
BENCH_OP = {"dispatch": "launch", "call": "streamquery"}


def loop_argv(which: str, *, python: str | None = None, bench: str | None = None, n: int | None = None) -> list[str]:
    """The loop command: the PyTorch loop with *python*, else api_overhead_bench at *bench*."""
    if python:
        return [python, "-c", TORCH_LOOP, which, str(n or TORCH_ITERS), str(GRAPH_NODES)]
    if which == "graph":
        raise ValueError("the graph loop needs PyTorch (python)")
    if not bench:
        raise ValueError("loop_argv needs python (PyTorch loop) or bench (api_overhead_bench)")
    return [bench, BENCH_OP[which], str(n or BENCH_ITERS)]


def parse_loop(output: str) -> tuple[float, int] | None:
    """(ns per iteration, iterations including warm-up) of a loop's output, None when it printed no result."""
    m = REFLOOP.search(output or "")
    if m:
        return float(m.group(3)), int(m.group(2))
    m = BENCH.search(output or "")
    if m:
        n = int(m.group(2))
        return float(m.group(3)), 5 * n + n // 10 + 1  # api_overhead_bench: n/10 + 1 warm-up iterations, 5 timed reps
    return None


def trace_counts(records: Mapping[str, Mapping[str, int]] | None) -> dict[str, int] | None:
    """{kernel, api} from a records scan (trace_records.records): the first format that has records, rocpd first."""
    for fmt in ("rocpd", "csv", "json"):
        r = (records or {}).get(fmt)
        if r and not r.get("unreadable"):
            return {"kernel": int(r.get("kernel", 0)), "api": int(r.get("api", 0))}
    return None


@dataclass
class Reference:
    """dispatch_us / call_us / graph_us (None when unknown); problem: why it is unknown; profiled_failed: a loop failed
    under the profiler (a finding of the case, not an environment problem); unmeasurable: the profiler added no
    measurable time in a loop (the cases report INCONCLUSIVE, not a cost of 0)."""

    dispatch_us: float | None = None
    call_us: float | None = None
    graph_us: float | None = None
    problem: str = ""
    profiled_failed: bool = False
    unmeasurable: bool = False
    raw: dict = field(default_factory=dict)

    @property
    def known(self) -> bool:
        return self.dispatch_us is not None and self.call_us is not None

    def cost_us(self, kernels: float, api: float = 0.0) -> float | None:
        """Reference cost of a step with *kernels* dispatches and *api* traced API records."""
        if not self.known:
            return None
        return max(self.dispatch_us or 0.0, 0.0) * kernels + max(self.call_us or 0.0, 0.0) * api

    def text(self) -> str:
        if self.problem:
            return f"reference unknown: {self.problem}"
        g = "" if self.graph_us is None else f", {self.graph_us} us per graph kernel node"
        return f"measured {self.dispatch_us} us per dispatch and {self.call_us} us per traced API call{g}"


def _floor(which: str, d: Mapping) -> str:
    """Why the loop's added time is not measurable ('' when it is): below NOISE_FLOOR of its unprofiled time."""
    if d["added_ns"] >= NOISE_FLOOR * d["none_ns"]:
        return ""
    unit = "kernel node" if which == "graph" else "launch"
    return (
        f"the profiler adds no measurable time per {unit} in the {which} reference loop (added {d['added_ns']} ns of "
        f"{d['none_ns']} ns, below {NOISE_FLOOR:.0%})"
    )


def _call_us(c: Mapping) -> tuple[float, str]:
    """(us per traced API call, why it is not measurable): 0 when the call loop traces no API (fewer than 0.5 records
    per iteration); a traced loop below the noise floor gives no value."""
    if c["api_per_iter"] < 0.5:
        return 0.0, ""
    why = _floor("call", c)
    return (0.0, why) if why else (round(max(c["added_ns"], 0.0) / c["api_per_iter"] / 1e3, 4), "")


def compute(runs: Mapping[str, Mapping[str, object]]) -> Reference:
    """Reference from the loop runs: runs[which] = {"none": output, "prof": output, "none_rc", "prof_rc", "records":
    trace_counts of the profiled run}; which in dispatch, call and optionally graph (pure, offline-testable)."""
    ref = Reference(raw={})
    per: dict[str, dict] = {}
    for which in ("dispatch", "call", *(("graph",) if "graph" in runs else ())):
        r = runs.get(which) or {}
        a, b = parse_loop(str(r.get("none") or "")), parse_loop(str(r.get("prof") or ""))
        if r.get("none_rc", 0) != 0 or a is None:
            ref.problem = f"the {which} reference loop failed without a profiler (rc {r.get('none_rc')})"
            return ref
        if r.get("prof_rc", 0) != 0 or b is None:
            ref.problem = f"the {which} reference loop failed under the profiler (rc {r.get('prof_rc')})"
            ref.profiled_failed = True
            return ref
        counts = r.get("records")
        if not isinstance(counts, Mapping) and which == "call":
            # options that trace no API write nothing for a loop without kernels; no records = no API cost counted,
            # which can only make the reference smaller
            counts = {"kernel": 0, "api": 0}
        if not isinstance(counts, Mapping):
            ref.problem = f"the {which} reference loop wrote no readable trace under the profiler"
            ref.profiled_failed = True
            return ref
        iters = max(b[1], 1)
        per[which] = {
            "none_ns": round(a[0], 1),
            "added_ns": round(b[0] - a[0], 1),
            "kernels_per_iter": round(int(counts.get("kernel", 0)) / iters, 3),
            "api_per_iter": round(int(counts.get("api", 0)) / iters, 3),
        }
    if per["dispatch"]["kernels_per_iter"] < 0.5:
        ref.problem = (
            f"the dispatch loop recorded {per['dispatch']['kernels_per_iter']} kernels per launch under the profiler"
        )
        ref.profiled_failed = True
        ref.raw = per
        return ref
    ref.raw = per
    call_us, why = _call_us(per["call"])
    if why:
        ref.problem, ref.unmeasurable = why, True
        return ref
    ref.call_us = call_us
    d = per["dispatch"]
    why = _floor("dispatch", d)
    if why:
        ref.problem, ref.unmeasurable, ref.call_us = why, True, None
        return ref
    ref.dispatch_us = round(
        max((d["added_ns"] / 1e3 - d["api_per_iter"] * ref.call_us) / d["kernels_per_iter"], 0.0), 4
    )
    g = per.get("graph")
    if g is not None:
        if g["kernels_per_iter"] < 0.5:
            ref.problem = f"the graph loop recorded {g['kernels_per_iter']} kernels per graph node under the profiler"
            ref.profiled_failed = True
            return ref
        why = _floor("graph", g)
        if why:
            ref.problem, ref.unmeasurable = why, True
            return ref
        ref.graph_us = round(
            max((g["added_ns"] / 1e3 - g["api_per_iter"] * ref.call_us) / g["kernels_per_iter"], 0.0), 4
        )
    return ref


def measure(
    ctx,
    prefix: Callable[[str], Sequence[str]],
    *,
    label: str,
    python: str | None = None,
    bench: str | None = None,
    env: Mapping[str, str] | None = None,
    n: int | None = None,
    timeout: float = 900.0,
    graph: bool = False,
) -> Reference:
    """Run the loops without a profiler and under ``prefix(out_dir)`` (the case's profiler command up to and including
    ``--``) on the node, count the profiled runs' records, and compute the reference (see the module docstring).
    *graph*: also the graph-replay loop (PyTorch only)."""
    runs: dict[str, dict] = {}
    for which in ("dispatch", "call", *(("graph",) if graph else ())):
        argv = loop_argv(which, python=python, bench=bench, n=n)
        r0 = ctx.run(argv, cwd=ctx.work, timeout=timeout, env=dict(env or {}), label=f"{label}_ref_{which}_none")
        out = ctx.path(f"{label}_ref_{which}")
        r1 = ctx.run(
            [*prefix(out), *argv],
            cwd=ctx.work,
            timeout=timeout,
            env=dict(env or {}),
            scan=out,
            scan_opts={"kernel_names": False, "records": True},
            label=f"{label}_ref_{which}_prof",
        )
        runs[which] = {
            "none": r0.output,
            "none_rc": r0.rc,
            "prof": r1.output,
            "prof_rc": r1.rc,
            "records": trace_counts((r1.scan or {}).get("records")),
        }
        ctx.rm(out)
    ref = compute(runs)
    ctx.log(f"{label} reference: {ref.text()} {ref.raw}")
    return ref


def judge(added_us: float | None, ref_cost_us: float | None, noise_us: float = 0.0, factor: float = REF_FACTOR) -> dict:
    """{state, allowed_us}: state ok (within factor x the reference), band (above it but within the noise), over
    (above factor x reference + noise: FAIL), unknown (a value is missing)."""
    if added_us is None or ref_cost_us is None:
        return {"state": "unknown", "allowed_us": None}
    allowed = factor * max(ref_cost_us, 0.0)
    if added_us <= allowed:
        state = "ok"
    elif added_us <= allowed + max(noise_us, 0.0):
        state = "band"
    else:
        state = "over"
    return {"state": state, "allowed_us": round(allowed, 3)}
