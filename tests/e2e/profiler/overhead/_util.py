# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared helpers of the overhead cases: the statistics every case uses (same definitions in every case, so numbers
from different cases compare), result-line parsing, node-side trace readers and PyTorch / multi-GPU preconditions.

Statistics, as the cases' oracles define them:

- ``med``: the median of a run list, taking the lower middle value of an even count (2 runs: the smaller one).
- ``spread_pct``: 100 * (max / min - 1) over the unprofiled runs (the run-to-run noise an excess is judged against).
- ``pct_slower``: 100 * (profiled / unprofiled - 1) for a time; ``pct_fewer``: 100 * (unprofiled / profiled - 1) for
  a rate (throughput, iterations per second); both positive when profiling costs.
- verdicts: the area's rounds (``_rounds``: Student-t interval on the paired per-round ratios of the jobs' values or
  median steps); ``span_of`` / ``window_records`` count trace records inside a driver's timed steps and ``phases`` /
  ``phase_report`` give start-up and finalization apart from the steady state.

Every percentage is rounded as the case reports it before it is compared with its limit.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import json
import math
import os
import random
import re
import statistics
from typing import Any

from tests.common.profiler.node import library_path
from tests.common.profiler.node_helper import exit_status
from tests.common.profiler.verdict import FAIL, INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict, exit_findings
from tests.e2e.profiler import _reference_cost as reference_cost, _rounds as rounds
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler._torch_env import torch_precondition

# Fraction of kernel records a traced run may hold fewer than the run with the most for the same work (one job's ranks,
# one mode's runs): ranks of a data-parallel job and repeated runs launch the same kernels, up to initialisation work.
KERNEL_LOSS_TOL = 0.02

# Launch-bound cases judge their added time against the profiler cost per kernel dispatch and per traced API call that
# the area's _reference_cost measures on the node in the same session under the case's own profiler options
# (rocprofiler-sdk publishes no per-dispatch figure): FAIL only above twice that reference plus the unprofiled noise;
# the tier limit (5%, 15%) is reported.


def num(v) -> float | None:
    """A finite float from a result field, else None."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def nums(values: Iterable) -> list[float]:
    return [x for x in (num(v) for v in values) if x is not None]


def med(values: Iterable) -> float | None:
    """Median as the oracles define it: the lower middle value of an even count; None without values."""
    v = sorted(nums(values))
    return v[(len(v) + 1) // 2 - 1] if v else None


def mean(values: Iterable) -> float | None:
    v = nums(values)
    return round(sum(v) / len(v), 3) if v else None


def spread_pct(values: Iterable, nd: int = 2) -> float:
    """100 * (max / min - 1), rounded; 0 for fewer than one positive value."""
    v = nums(values)
    if not v or min(v) <= 0:
        return 0.0
    return round2(100 * (max(v) / min(v) - 1), nd)


def round2(x: float, nd: int = 2) -> float:
    """x rounded as printf("%.<nd>f") prints it."""
    return float(f"{x:.{nd}f}")


def pct_slower(base: float | None, prof: float | None, nd: int = 2) -> float | None:
    """Time metric: 100 * (prof / base - 1), rounded; None when either is missing or base is not positive."""
    if base is None or prof is None or base <= 0:
        return None
    return round2(100 * (prof / base - 1), nd)


def pct_fewer(base: float | None, prof: float | None, nd: int = 2) -> float | None:
    """Rate metric: 100 * (base / prof - 1), rounded; None when either is missing or prof is not positive."""
    if base is None or prof is None or prof <= 0:
        return None
    return round2(100 * (base / prof - 1), nd)


def job_order(items: Sequence, tag: str) -> list:
    """*items* (the jobs of one round, unprofiled ones included) in the area's seeded random order (``_rounds.order``:
    ROCM_TEST_PROFILER_SEED, else one seed per session, and the round's *tag*)."""
    return rounds.order(items, tag)


def span_of(line: str | None) -> tuple[int, int] | None:
    """(t0, t1) of a driver's ``measure_boot_ns=<t0>:<t1>`` (CLOCK_BOOTTIME of its timed steps), None when absent."""
    v = field(line, "measure_boot_ns")
    a, _, b = v.partition(":")
    if a.isdigit() and b.isdigit() and 0 < int(a) <= int(b):
        return int(a), int(b)
    return None


def window_records(ctx: CaseContext, out: str, line: str | None) -> dict[str, dict]:
    """{rank or process dir: {kernel, api, kernel_all}}: trace records inside the driver's timed steps (``span_of``);
    {} when the line has no span."""
    sp = span_of(line)
    if sp is None:
        return {}
    return records(ctx, "rank_window", out, str(sp[0]), str(sp[1])).get("per_dir", {})


def phases(line: str | None, duration: float | None) -> dict[str, float | None]:
    """{startup_s, finalize_s}: process start to the first timed step (the driver's ``startup_s``, slowest rank), and
    the job's time after the driver's result line (job duration - the driver's ``run_s``: interpreter and profiler
    finalization, trace writing)."""
    st, rs = num(field(line, "startup_s")), num(field(line, "run_s"))
    fin = round(duration - rs, 3) if duration is not None and rs is not None and rs >= 0 else None
    return {"startup_s": st if st is not None and st >= 0 else None, "finalize_s": fin}


def phase_report(jobs: Sequence[Mapping], modes: Iterable[str], base: str = "none") -> tuple[dict, list[str]]:
    """Evidence and one reported line per mode: median start-up and finalization seconds of its jobs and the added
    seconds against the unprofiled jobs (reported apart from the steady-state verdict, never judged)."""
    ev: dict = {}
    lines = []
    b = {k: med(j.get(k) for j in jobs if j.get("mode") == base) for k in ("startup_s", "finalize_s")}
    for m in modes:
        v = {k: med(j.get(k) for j in jobs if j.get("mode") == m) for k in ("startup_s", "finalize_s")}
        ev.update({f"{m}_startup_s": v["startup_s"], f"{m}_finalize_s": v["finalize_s"]})
        if m != base and v["startup_s"] is not None and b["startup_s"] is not None:
            fin = (
                round(v["finalize_s"] - b["finalize_s"], 3)
                if v["finalize_s"] is not None and b["finalize_s"] is not None
                else None
            )
            lines.append(
                f"{m}: start-up {v['startup_s']} s ({round(v['startup_s'] - b['startup_s'], 3):+} s), finalization "
                f"{v['finalize_s']} s ({fin if fin is None else f'{fin:+}'} s) against unprofiled; reported apart from "
                "the steady state"
            )
    return ev, lines


def kernel_loss(counts: Mapping[str, int | float | None], tol: float = KERNEL_LOSS_TOL) -> list[str]:
    """Problems of traced runs that ran the same work (ranks of one job, runs of one mode): a run with no kernel
    records, or with fewer than (1 - tol) of the reference run (records lost). The reference is the median of three or
    more runs (one rank may launch a few kernels more, e.g. rank 0's logging), else the run with the most."""
    bad = [f"{k}_no_kernel_records" for k, n in counts.items() if not n or n <= 0]
    have = {k: n for k, n in counts.items() if n and n > 0}
    if have:
        mid = statistics.median(have.values()) if len(have) >= 3 else max(have.values())
        bad += [f"{k}_kernel_records_lost_{int(n)}_of_{int(mid)}" for k, n in have.items() if n < (1 - tol) * mid]
    return bad


def rank_counts(per_dir: Mapping[str, int], n: int) -> dict[str, int]:
    """Kernel records of the *n* processes with the most (the ranks: a helper process a rank forks writes an output
    directory too, often empty), with a missing rank as 0 records."""
    out = dict(sorted(per_dir.items(), key=lambda kv: -kv[1])[:n])
    for i in range(n - len(out)):
        out[f"missing_rank_{i + 1}"] = 0
    return out


def reference(
    ctx: CaseContext, flags: Sequence[str], *, label: str, python: str | None = None, bench: str | None = None
):
    """The measured per-event reference of a mode (``_reference_cost.measure``): the dispatch and call loops on the
    case's first GPU, without a profiler and under ``rocprofv3 <flags>``, PyTorch with *python*, else api_overhead_bench
    at *bench*."""
    gpu = (ctx.facts().get("rocr_visible_devices") or "0").split(",")[0]
    return reference_cost.measure(
        ctx,
        lambda out: [ctx.rocprofv3, *flags, "-d", out, "-o", "run", "--"],
        label=label,
        python=python,
        bench=bench,
        env={"ROCR_VISIBLE_DEVICES": gpu},
    )


_FIELD_CACHE: dict[str, re.Pattern] = {}


def field(line: str | None, key: str) -> str:
    """Value of ``key=`` in a result line (the last occurrence, after a space or at the start), else ''."""
    if not line:
        return ""
    pat = _FIELD_CACHE.setdefault(key, re.compile(rf"(?:^|\s){re.escape(key)}=(\S*)"))
    m = pat.findall(line)
    return m[-1] if m else ""


def first_line(text: str, prefix: str) -> str:
    """First output line starting with prefix (as grep -m1 '^prefix'), else ''."""
    for line in text.splitlines():
        if line.startswith(prefix):
            return line
    return ""


def master_port(base: int, span: int) -> int:
    """A rendezvous port as the launchers pick one: base + a random offset below span."""
    return base + random.randrange(span)  # nosec B311 - a port number, not a secret


# ---------------------------------------------------------------- node side


def drivers(ctx: CaseContext, *parts: str) -> str:
    """Node path inside the staged drivers directory."""
    return ctx.staged_path("drivers", *parts)


def log_tails(ctx: CaseContext, pattern: str, lines: int = 40) -> str:
    """The last lines of every node file matching the shell glob *pattern* (server logs of a failed start)."""
    r = ctx.sh(f'for f in {pattern}; do [ -f "$f" ] && {{ echo "== $f"; tail -n {lines} "$f"; }}; done')
    return r.stdout[-8000:] if r.ok else ""


def tool_json(ctx: CaseContext, script: str, *args: str, timeout: float = 600.0) -> dict:
    """The last JSON line a drivers/ script printed, as a dict; {} when it printed none."""
    out = ctx.tool(
        script,
        *args,
        base=ctx.staged["drivers"],
        timeout=timeout,
        label=f"{script.split('.')[0]}_{args[0] if args else ''}",
    )
    for line in reversed(out.splitlines()):
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                break
    return {}


def records(ctx: CaseContext, *args: str) -> dict:
    """Output of drivers/records.py (trace readers) as a dict; {} when it printed no JSON."""
    return tool_json(ctx, "records.py", *args)


def visible_gpus(ctx: CaseContext) -> list[str]:
    """ROCr indices of the GPUs this test may use: the framework's ROCR_VISIBLE_DEVICES, else every GPU of the node."""
    v = (ctx.facts().get("rocr_visible_devices") or "").strip()
    if v:
        return [x for x in v.split(",") if x]
    return [str(i) for i in range(int(ctx.hw().get("gpu_count") or 1))]


def ranks(ctx: CaseContext, cap: int = 8) -> int:
    """Ranks of a one-node job: one per usable GPU, at most cap."""
    return min(cap, len(visible_gpus(ctx)))


def app_library_path(ctx: CaseContext) -> str:
    """Give the case's node commands the node's own LD_LIBRARY_PATH behind ``<rock>/lib``, as a framework application
    environment has it (the area's rule, ``library_path``, without its compiler runtime entry): the area's default also
    puts ``lib/llvm/lib`` in front, which some framework images do not survive under rocprofv3 (the profiled process
    crashes before the workload starts)."""
    r = ctx.node.executor.run("printenv LD_LIBRARY_PATH", timeout=60)
    own = r.stdout.strip().splitlines()[-1] if r.ok and r.stdout.strip() else ""
    ctx.node.base_env["LD_LIBRARY_PATH"] = library_path(ctx.node.rock_dir, own, compiler_runtime=False)
    return ctx.node.base_env["LD_LIBRARY_PATH"]


def torch_check(ctx: CaseContext, extra_import: str = "", what: str = "") -> Verdict | None:
    """None when the PyTorch environment can run the case, else the verdict, by the area's one PyTorch rule
    (``_torch_env.torch_precondition``): PyTorch missing or not a ROCm build is UNSUPPORTED; an import that raises, a
    probe that crashes or a ROCm PyTorch that sees no GPU is the environment (INFRA_ERROR); a PyTorch on another HIP
    than the profiler under test, or a stack that cannot be compared, is UNSUPPORTED with the reason. *extra_import*
    (Python code) must run too: a module or name the installed version lacks is UNSUPPORTED, any other failure
    INFRA_ERROR."""
    app_library_path(ctx)
    return torch_precondition(ctx, ("torch",), extra_import, what)


def busy_pids(ctx: CaseContext, max_s: float, gpus: Sequence[str] | None = None) -> list[int]:
    """Processes still holding device memory or a queue on the test's GPUs (or *gpus*) after waiting up to max_s."""
    idx = ",".join(gpus if gpus is not None else visible_gpus(ctx))
    out = ctx.tool("gpu_busy.py", str(max_s), idx, base=ctx.staged["drivers"], timeout=max_s + 120, label="gpu_busy")
    for line in reversed(out.splitlines()):
        if line.startswith("{"):
            try:
                return list(json.loads(line).get("pids", []))
            except ValueError:
                break
    return []


# Queue path of profiled runs. A framework image may set ROCPROFILER_QUEUE_INTERPOSITION=0 (a documented setting), which
# puts every profiled process on the queue-replacement path; without it a kernel trace uses the inline path, where
# results can differ. Cases run the environment's setting and, when it turns the inline path off, the same profiled
# mode again with the variable unset ("<mode>_inline"), and name the path of each number. The environment's own path is
# judged; the extra inline run is reported, not judged (qi_reported): the environment chose not to use that path.
# Without the setting the inline path is the default path and every failure on it is judged.


def qi_env(ctx: CaseContext) -> str:
    return (ctx.facts().get("profiler_env") or {}).get("ROCPROFILER_QUEUE_INTERPOSITION", "unset")


def qi_off(value: str) -> bool:
    return value.lower() in ("0", "false", "off", "no")


def qi_paths(value: str) -> list[str]:
    return ["image", "inline"] if qi_off(value) else ["image"]


def qi_label(path: str, value: str) -> str:
    if path == "inline" or not qi_off(value):
        return "inline"
    return f"legacy(ROCPROFILER_QUEUE_INTERPOSITION={value})"


def qi_mode(mode: str, path: str) -> str:
    return f"{mode}_inline" if path == "inline" else mode


def qi_unset(path: str) -> tuple[str, ...]:
    """Variables a run on this path removes from the environment."""
    return ("ROCPROFILER_QUEUE_INTERPOSITION",) if path == "inline" else ()


INLINE_ITEM = re.compile(r"(^|_)inline(?![A-Za-z0-9])")


def qi_inline_item(item: str) -> bool:
    """True for an item of the extra inline-path run ('kernel_inline', 'graphs_kernel_inline', 'kernel_inline_...')."""
    return bool(INLINE_ITEM.search(item.split("=", 1)[0]))


def qi_reported(items: Iterable, value: str) -> tuple[list, list[str]]:
    """(judged, reported lines) of *items* (strings, or Findings named by where or detail): when the environment turns
    the inline path off, the extra inline run's items are reported, not judged; otherwise every item is judged."""
    if not qi_off(value):
        return list(items), []
    judged, rep = [], []
    for it in items:
        name = it if isinstance(it, str) else (it.where or it.detail)
        if not qi_inline_item(name):
            judged.append(it)
            continue
        text = (
            it
            if isinstance(it, str)
            else f"{it.where or it.detail}: {it.check}" + (f": {it.detail}" if it.where else "")
        )
        rep.append(
            f"{text}: inline path, which this environment turns off (ROCPROFILER_QUEUE_INTERPOSITION={value}, a "
            "documented rocprofiler-sdk setting); reported, not judged"
        )
    return judged, rep


SERVER_ERROR = r"malloc\(\)|double free|corrupted|Aborted|Segmentation fault|[Ss]ignal [0-9]+|Traceback|Error"


def log_first_errors(ctx: CaseContext, pattern: str, lines: int = 8) -> str:
    """The first allocator, signal and error lines of every node file matching the shell glob *pattern* (the cause of a
    failed server start is often before the tail)."""
    grep = f"grep -m {lines} -E {json.dumps(SERVER_ERROR)}"
    r = ctx.sh(f'for f in {pattern}; do [ -f "$f" ] && {{ echo "== $f"; {grep} "$f"; }}; done')
    return r.stdout[-4000:] if r.ok else ""


def hf_env() -> dict[str, str]:
    """HF_HUB_CACHE from ROCM_TEST_PROFILER_HF_HUB (the node's Hugging Face cache with the test models), if set."""
    v = os.environ.get("ROCM_TEST_PROFILER_HF_HUB", "")
    return {"HF_HUB_CACHE": v} if v else {}


def work_scale(cu_count: int) -> float:
    """CUs / 228 (the smallest validated Instinct part), clamped to 0.05..1; 1 when the CU count is unknown. Proxy and
    micro workloads scale their step counts by it so a run takes about as long on a small GPU; shapes stay."""
    return min(1.0, max(0.05, cu_count / 228)) if cu_count else 1.0


def scaled(n: int, floor: int, cu_count: int, power: float = 1.0) -> int:
    """n * work_scale ** power, at least floor."""
    return max(floor, int(n * work_scale(cu_count) ** power))


def torchrun(ctx: CaseContext, n: int, prefix: Sequence[str], args: Sequence[str], port: tuple[int, int]) -> list[str]:
    """A one-node torchrun command line (``python -m torch.distributed.run``) whose workers each run under *prefix*
    (``rocprofv3 ... --``; the prefix wraps every worker, not the launcher, so each rank sees RANK and WORLD_SIZE)."""
    return [
        ctx.torch_python,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node",
        str(n),
        "--master_port",
        str(master_port(*port)),
        "--no-python",
        *prefix,
        ctx.torch_python,
        *args,
    ]


TPROF_TRACE_ITEMS = re.compile(r"tprof_trace|torch_trace|tprof_run.*_traces|tprof_ranks_with_kernels")
GAP_MIN_S = 1.0


def tprof_known(item: str, gap: float) -> str | None:
    """'kineto_clock_gap' for a failed item about torch.profiler traces without GPU kernels on a host that was suspended
    since boot (CLOCK_BOOTTIME more than 1 s ahead of CLOCK_MONOTONIC), else None."""
    return "kineto_clock_gap" if gap > GAP_MIN_S and TPROF_TRACE_ITEMS.search(item) else None


def free_gb(ctx: CaseContext, path: str) -> float | None:
    """Free space (GB) of the filesystem holding *path* on the node, None when df gives none."""
    r = ctx.sh(f"df -Pk {path} | tail -1")
    parts = r.stdout.split() if r.ok else []
    return round(int(parts[3]) / 2**20, 1) if len(parts) > 3 and parts[3].isdigit() else None


def du_bytes(ctx: CaseContext, path: str) -> int | None:
    r = ctx.sh(f"du -sb {path} 2>/dev/null | cut -f1")
    return int(r.stdout.strip()) if r.ok and r.stdout.strip().isdigit() else None


def gpu_count_check(ctx: CaseContext, n: int, need: int) -> Verdict | None:
    if n < need:
        return Verdict(UNSUPPORTED, reason=f"needs {need} GPUs, this test has {n}")
    return None


def evidence_line(**kv) -> str:
    return " ".join(f"{k}={v}" for k, v in kv.items())


def bad_list(items: Sequence[str]) -> str:
    return ",".join(items)


def gap_known(gap: float) -> str | None:
    """'kineto_clock_gap' on a host suspended since boot (clock gap over GAP_MIN_S), else None: the known defect of a
    torch.profiler window without GPU events."""
    return "kineto_clock_gap" if gap > GAP_MIN_S else None


def exit_finding(
    rc: int | None, where: str, *, text: str = "", hung: bool = False, known: Iterable = ()
) -> Finding | None:
    """The area's exit-status rule (``node_helper.exit_status``) for a profiled run: None when it exited 0, else the
    finding (``run_failed``, ``hung`` or ``no_exit_status``; tagged with a key of *known* only on its signature)."""
    c = exit_status.judge_exit(rc, profiled=True, where=where, text=text, hung=hung, known=known)
    return exit_findings([c])[0] if c else None


def control_failed(
    jobs: Iterable[Mapping],
    unprofiled: Iterable[str] = ("none",),
    *,
    ok: Callable[[Any], bool] | None = None,
    where: Callable[[Any], str] | None = None,
) -> Verdict | None:
    """INFRA_ERROR when an unprofiled (control) job failed: it exited non-zero, was stopped or gave no exit status, or
    (*ok* False) gave no valid result. The test then cannot judge the profiler (the area's exit-status rule): never a
    profiler finding. None when every control job ran."""
    ctl = set(unprofiled)
    name: Callable[[Any], str] = where or (lambda j: f"{j.get('mode')}_{j.get('round')}")
    failed = []
    for j in jobs:
        if j.get("mode") not in ctl:
            continue
        c = exit_status.judge_exit(j.get("rc"), profiled=False, where=name(j))
        if c is not None:
            failed.append(f"{c.where}: {c.detail}")
        elif ok is not None and not ok(j):
            failed.append(f"{name(j)}: exit 0 without a valid result")
    if not failed:
        return None
    return Verdict(INFRA_ERROR, reason="unprofiled run failed (the profiler is not judged): " + "; ".join(failed[:6]))


def clock_gap_checked(v: Verdict, gap: float) -> Verdict:
    """Mark the clock-gap known defect (it needs a host suspended since boot): checked when the gap is over GAP_MIN_S
    and the oracle judged (PASS or FAIL), not applicable otherwise, so a fix shows as "not reproduced" only where it
    could."""
    if v.status not in (PASS, FAIL):
        return v
    if gap > GAP_MIN_S:
        v.mark_checked("kineto_clock_gap")
    else:
        v.mark_not_applicable("kineto_clock_gap", f"host not suspended since boot (clock gap {gap:.3f} s)")
    return v
