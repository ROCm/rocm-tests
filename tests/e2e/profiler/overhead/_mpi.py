# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""MPI launch settings and the two-unprofiled-runs judgment of the one-node HPC application cases.

Applications (rocHPCG, rocHPL, LAMMPS, WarpX, Laghos) are located on the node through ROCM_TEST_PROFILER_* variables and
never shipped with the tests; a case whose application is not set or not executable is a TEST PLATFORM skip.

Judgment (``hpc_rounds`` and ``fom_judge``): the area's rounds (``_rounds``): one discarded unprofiled warm-up job, then
rounds of the unprofiled job and every gated profiled mode in a seeded random order per round (5 rounds by default:
single-solve benchmarks need 5 runs per mode; 2 more while an interval straddles its limit); modes that are only
reported (counters on one rank, one profiled rank) run once after the rounds. A mode's overhead is the paired interval
(Student-t on the per-round ratios) of the application's figure of merit (rate: 100 * (unprofiled / profiled - 1); time:
100 * (profiled / unprofiled - 1)): PASS when its upper end is within the limit, FAIL when its lower end is above it,
else INCONCLUSIVE. A failed unprofiled job is INFRA_ERROR (the profiler is not judged); a profiled job that exits
non-zero is ``run_failed`` (``hung`` at its time limit).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import os
import posixpath

from tests.common.profiler.verdict import Finding, Verdict
from tests.e2e.profiler import _rounds as rounds
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import control_failed, exit_finding, med, tool_json


def app_path(ctx: CaseContext, var: str) -> str:
    """Node path of an application from the controller variable *var*, or '' when unset or not executable there."""
    p = os.environ.get(var, "")
    return p if p and ctx.sh(f"test -x {p}").ok else ""


def which(ctx: CaseContext, name: str) -> str:
    r = ctx.sh(f"command -v {name}")
    return r.stdout.strip().splitlines()[-1] if r.ok and r.stdout.strip() else ""


def ompi_ucx(ctx: CaseContext, mpirun: str) -> bool:
    """True when the Open MPI next to *mpirun* has the UCX PML (then it runs GPU-aware)."""
    info = posixpath.join(posixpath.dirname(mpirun), "ompi_info")
    return ctx.sh(f"{info} 2>/dev/null | grep -q 'MCA pml: ucx'").ok


def mpi_transport(ctx: CaseContext, mpirun: str) -> tuple[str, list[str], dict[str, str]]:
    """(gpu_aware on/off, mpirun arguments, environment): UCX when available, else shared memory with ob1."""
    if ompi_ucx(ctx, mpirun):
        return "on", ["--mca", "pml", "ucx", "--mca", "btl", "^vader,tcp,openib,uct"], {}
    return "off", [], {"OMPI_MCA_btl": "self,vader", "OMPI_MCA_pml": "ob1"}


def topo(ctx: CaseContext) -> dict:
    return tool_json(ctx, "node_topo.py", "topo")


def bind_ppr(n: int, numa_nodes: int) -> list[str]:
    """Ranks spread evenly over the NUMA nodes when they divide the rank count, else unbound."""
    if numa_nodes and n % numa_nodes == 0:
        return ["--map-by", f"ppr:{n // numa_nodes}:numa", "--bind-to", "numa"]
    return ["--bind-to", "none"]


def bind_blocks(numas: list[int]) -> list[str]:
    """Bind rank r to GPU r's NUMA node when the GPUs come in equal NUMA blocks in index order, else unbound."""
    blocks: list[tuple[int, int]] = []
    for x in numas:
        if blocks and blocks[-1][0] == x:
            blocks[-1] = (x, blocks[-1][1] + 1)
        else:
            blocks.append((x, 1))
    sizes = {c for _, c in blocks}
    distinct = [b for b, _ in blocks]
    if numas and len(sizes) == 1 and len(distinct) == len(set(distinct)) and numas[0] != -1:
        return ["--map-by", f"ppr:{sizes.pop()}:numa", "--bind-to", "numa"]
    return ["--bind-to", "none"]


def mpirun_cmd(mpirun: str, n: int, args: list[str], exports: tuple[str, ...] = ()) -> list[str]:
    x = [y for k in ("PATH", "LD_LIBRARY_PATH", "HSA_DISABLE_COREDUMP_ON_EXCEPTION", *exports) for y in ("-x", k)]
    return [mpirun, "-np", str(n), *args, *x]


def hpc_rounds(
    log: Callable[[str], None],
    gated: Sequence[str],
    once: Sequence[str],
    job: Callable[[str, int], dict],
    judge: Callable[[list], Verdict],
    *,
    tag: str,
    default_rounds: int = 5,
    warmup: Sequence[str] = ("none",),
) -> tuple[list[dict], Verdict]:
    """Rounds of "none" and the *gated* modes (``_rounds.run_rounds``, ROCM_TEST_PROFILER_REPEATS rounds, default
    *default_rounds*, 2 more while an interval straddles its limit), then each *once* mode once (round 1); returns
    (jobs, judge(jobs))."""
    n = max(rounds.MIN_ROUNDS, repeats(default_rounds))
    jobs, _ = rounds.run_rounds(
        log, ("none", *gated), job, judge, warmup=warmup, tag=tag, min_rounds=n, rounds_cap=n + 2
    )
    for m in once:
        log(f"reported mode, once after the rounds: {m}")
        jobs.append(job(m, 1))
    return jobs, judge(jobs)


def fom_judge(
    jobs: Sequence[Mapping],
    gated: Mapping[str, float],
    *,
    kind: str = "rate",
    ev: Mapping | None = None,
    reported_modes: Sequence[str] = (),
    findings: Sequence[Finding] = (),
    reported: Sequence[str] = (),
    steps_key: str | None = None,
    not_judged: Sequence[str] = (),
    control: Sequence[str] = ("none",),
) -> Verdict:
    """The verdict of HPC jobs ({"mode", "round", "rc", "fom", "problems": [why the job is not valid]}): a *control*
    (unprofiled) job that fails or has a problem is INFRA_ERROR (the profiler is not judged); a profiled job's non-zero
    exit is ``run_failed`` (``hung`` at its time limit; the area's exit-status rule), its other problems are
    findings; each gated mode's figure of merit against the unprofiled jobs' (``_rounds.evaluate``; with *steps_key*,
    the median of the jobs' per-step times); *reported_modes* are compared too but only reported; *not_judged* items
    make the verdict INCONCLUSIVE when nothing failed."""
    bad = list(findings)
    ctl = control_failed(jobs, control, ok=lambda j: not j.get("problems"))
    if ctl is not None:
        ctl.evidence = dict(ev or {})
        return ctl
    for j in jobs:
        where = f"{j['mode']}_{j['round']}"
        f = exit_finding(j.get("rc", 0), where) if j.get("mode") not in control else None
        if f is not None:
            bad.append(Finding(f.where, f.check, "; ".join([f.detail, *(j.get("problems") or ())])))
            continue
        bad += [Finding(where, "failed", p) for p in j.get("problems") or ()]
    ok = [j for j in jobs if not j.get("problems")]
    e = dict(ev or {})
    e["fom_none"] = med(j.get("fom") for j in ok if j["mode"] == "none")
    comps = {
        f"{m}_overhead": rounds.evaluate(ok, "none", m, "fom", lim, kind=kind, steps_key=steps_key)
        for m, lim in gated.items()
    }
    rep = list(reported)
    for m in reported_modes:
        c = rounds.evaluate(ok, "none", m, "fom", None, kind=kind, steps_key=steps_key)
        e.update(rounds.evidence(f"{m}_overhead", c))
        rep.append(f"{m}: {c['text']} (reported only)")
    return rounds.conclude(bad, comps, evidence_=e, reported=rep, not_judged=not_judged)
