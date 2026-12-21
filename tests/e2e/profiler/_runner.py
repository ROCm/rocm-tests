# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run one profiler case and turn its verdict into the test outcome."""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable, Mapping
import functools
import pathlib
import types

import pytest

from tests.common.profiler import gpu_idle
from tests.common.profiler.node import Stall
from tests.common.profiler.node_helper.stacks import fork_handler
from tests.common.profiler.verdict import BLOCKED, FAIL, INCONCLUSIVE, INFRA_ERROR, PASS, Finding, Verdict, conclude
from tests.e2e.profiler import _hf
from tests.e2e.profiler._constants import CONDITIONAL_KNOWN, FORK_HANDLER_KEY, LEFTOVER_WAIT_S, ProfilerCase
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler._subarea import case_module, conditional_known, intermittent_known, known_defects


def run_case(ctx: CaseContext) -> None:
    """Case verdict, then the stalls the case did not handle (HUNG findings), then the GPU-process checks: a PASS whose
    own processes still held the GPU after the test is INCONCLUSIVE (the PASS may hide a hang); other new GPU processes
    on the test's GPU are recorded as evidence, those on the node's other GPUs (other jobs) only reported. A sub-area's
    case module comes from the sub-area's package and its findings may also use the sub-area's known defects."""
    module = case_module(ctx.case, ctx.subarea)
    known = known_defects(ctx.subarea)
    v = hf_blocked(ctx) or case_verdict(module, ctx)
    v.evidence["idle_check"] = ctx.idle_before.get("idle_check", "")
    if ctx.idle_before.get("pids"):
        v.evidence["gpu_processes_at_start"] = ctx.idle_before["pids"]
    v = stall_verdict(v, ctx.node.unhandled_stalls(), known)
    v = not_started_verdict(v, ctx.node.not_started)
    elsewhere: list[int] = []
    wait = LEFTOVER_WAIT_S if ctx.node.kfd_leftovers else 10.0
    new = gpu_idle.leftovers(ctx.node, ctx.idle_before, wait_s=wait, elsewhere=elsewhere)
    if new:
        v.evidence["gpu_processes_after_test"] = new
    if elsewhere:
        v.evidence["new_gpu_processes_elsewhere_on_the_node"] = elsewhere
    if ctx.node.kfd_leftovers:
        v.evidence["runs_whose_processes_kept_the_gpu"] = ctx.node.kfd_leftovers
        if v.status == PASS:
            v = Verdict(
                INCONCLUSIVE,
                reason=f"processes of the test still held the GPU after their run: " f"{ctx.node.kfd_leftovers}",
                reported=v.reported,
                evidence=v.evidence,
            )
    expected = expected_known(ctx.case, module, known, conditional_known(ctx.subarea))
    conclude(v, known, expected=expected, item=ctx.test_item, intermittent=intermittent_known(ctx.subarea))


def hf_blocked(ctx: CaseContext) -> Verdict | None:
    """BLOCKED when the Hugging Face files of the case are not in the node's cache (``_hf``), checked before it runs."""
    models = _hf.models_of(ctx.case.id, ctx.case.module)
    miss = _hf.missing(ctx.sh, models) if models else []
    return Verdict(BLOCKED, reason=_hf.blocked_reason(miss).removeprefix("BLOCKED: ")) if miss else None


def case_verdict(module: types.ModuleType, ctx: CaseContext) -> Verdict:
    """The case module's verdict. After a stalled run the case's later steps may break on the missing result: an
    exception or pytest.fail then becomes a FAIL that the stall's HUNG finding explains (stall_verdict)."""
    try:
        return module.run(ctx)
    except (Exception, pytest.fail.Exception) as e:
        if not ctx.node.unhandled_stalls():
            raise
        return Verdict(FAIL, reason=f"the case stopped after a stalled run: {e.__class__.__name__}: {str(e)[:500]}")


def stall_verdict(v: Verdict, stalls: list[Stall], known_defects: Mapping[str, str]) -> Verdict:
    """Every stall the case did not handle (``ProfilerNode.claim_stall``) becomes a HUNG finding: the known fork-handler
    deadlock only when a fork child's recorded stack is in rocprofiler-sdk's fork handler, else new. A PASS, FAIL or
    skip status becomes FAIL (a stall never passes or skips); an INFRA_ERROR keeps its status and names the stalls."""
    if not stalls:
        return v
    ev = dict(v.evidence, stalled_runs=[(st.label, st.why) for st in stalls])
    if v.status == INFRA_ERROR:
        names = "; ".join(f"{st.label}: {st.detail()}" for st in stalls)
        return Verdict(INFRA_ERROR, reason=f"{v.reason}; stalled runs: {names}", reported=v.reported, evidence=ev)
    found = [
        Finding(
            st.label,
            "HUNG",
            st.detail(),
            FORK_HANDLER_KEY if fork_handler(st.stacks) and FORK_HANDLER_KEY in known_defects else None,
        )
        for st in stalls
    ]
    if v.status not in (PASS, FAIL):
        ev["verdict_before_stall"] = f"{v.status}: {v.reason}"
    return Verdict(
        FAIL,
        reason=v.reason,
        findings=[*v.findings, *found],
        reported=v.reported,
        evidence=ev,
        metrics=v.metrics,
        checked=v.checked,
        not_applicable=v.not_applicable,
    )


@functools.cache
def _strings(path: str) -> frozenset[str]:
    tree = ast.parse(pathlib.Path(path).read_text())
    return frozenset(n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str))


def module_strings(module: types.ModuleType) -> frozenset[str]:
    """Every string literal of *module*'s source."""
    return _strings(str(module.__file__))


def expected_known(
    case: ProfilerCase,
    module: types.ModuleType,
    known_defects: Mapping[str, str],
    conditional: Iterable[str] = CONDITIONAL_KNOWN,
) -> tuple[str, ...]:
    """Known-defect keys *case* can report: its ``known`` when it declares them, else the keys of *known_defects* its
    *module* names as string literals, without the *conditional* keys (tagged only under a node condition)."""
    if case.known is not None:
        return tuple(case.known)
    return tuple(sorted((module_strings(module) & set(known_defects)) - set(conditional)))


def known_key_problems(
    cases: Iterable[ProfilerCase],
    module_of: Callable[[ProfilerCase], types.ModuleType],
    known_defects: Mapping[str, str],
    conditional: Iterable[str] = CONDITIONAL_KNOWN,
) -> list[str]:
    """Offline check of the expected keys of *cases*: every declared key is in *known_defects*, and a module that
    several cases share names no key (its keys would be every sharing case's): such cases declare ``known``."""
    problems = []
    users: dict[str, list[ProfilerCase]] = {}
    for c in cases:
        users.setdefault(c.module, []).append(c)
        problems += [
            f"{c.id}: known key {k!r} is not in the known-defect table" for k in c.known or () if k not in known_defects
        ]
    for name, cs in users.items():
        if len(cs) < 2:
            continue
        derived = expected_known(ProfilerCase("", name, ""), module_of(cs[0]), known_defects, conditional)
        problems += [
            f"{c.id}: module {name} is shared and names {list(derived)}; declare known="
            for c in cs
            if derived and c.known is None
        ]
    return problems


def not_started_verdict(v: Verdict, not_started: list[tuple[str, int, str]]) -> Verdict:
    """INFRA_ERROR instead of PASS, FAIL or INCONCLUSIVE when a command of the test never ran (exit 126/127 with a
    loader, exec or lookup message, ``ProfilerNode.not_started``): its result says nothing about the profiler."""
    if not not_started or v.status not in (PASS, FAIL, INCONCLUSIVE):
        return v
    return Verdict(
        INFRA_ERROR,
        reason="a command of the test could not start, the profiler was not judged: "
        + "; ".join(f"{lbl} (exit {rc}): {msg}" for lbl, rc, msg in not_started[:3]),
        reported=v.reported,
        evidence=dict(v.evidence, commands_that_did_not_start=not_started, verdict_before=v.status),
    )
