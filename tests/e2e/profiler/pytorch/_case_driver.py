# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A driver case: preconditions, then ``drivers/<case.driver>`` on the node, judged by its verdict line (``_driver``).

Driver arguments: ``{python}`` = the PyTorch interpreter (the node's python3 for cases without PyTorch), ``{out}`` = the
case's output directory. A case with ``gpu2`` runs on two GPUs: the first is the GPU under test, the second is passed
as PROFILER_TEST_GPU2 (the driver builds its own visible-device masks from them).
"""

from __future__ import annotations

import pytest

from tests.common.profiler.priv import require_root_or_sudo
from tests.common.profiler.verdict import UNSUPPORTED, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler._subarea import known_defects
from tests.e2e.profiler.pytorch._driver import LINE, driver_env, parse, with_driver_rc
from tests.e2e.profiler.pytorch._torch_check import stack_note, torch_precondition


def run(ctx: CaseContext) -> Verdict:
    case = ctx.case
    if case.torch and case.py_modules:
        pre = torch_precondition(ctx, case.py_modules)
        if pre:
            return pre
    facts = ctx.facts()
    if case.root:
        require_root_or_sudo(facts, f"{case.id} attaches to running processes")
    env = driver_env(ctx)
    env.update(dict(case.driver_env))
    if case.gpu2:
        gpus = [g for g in str(facts.get("rocr_visible_devices", "")).split(",") if g]
        if len(gpus) < 2:
            return Verdict(UNSUPPORTED, reason=f"needs two GPUs, the test has {len(gpus)}")
        env.update(ROCR_VISIBLE_DEVICES=gpus[0], PROFILER_TEST_GPU2=gpus[1])
    py = ctx.torch_python if case.torch else ctx.node.python
    out = ctx.path("out")
    args = [a.format(python=py, out=out) for a in case.driver_args]
    rr = ctx.run(
        [py, ctx.staged_path("drivers", case.driver), *args],
        cwd=ctx.work,
        timeout=case.driver_timeout,
        env=env,
        no_core=True,
        label=case.driver.removesuffix(".py"),
    )
    if rr.timed_out:
        pytest.fail(f"HUNG: {case.id}: the driver reached its {case.driver_timeout:.0f} s limit")
    v = with_driver_rc(parse(rr.output, set(known_defects(ctx.subarea))), rr.rc, bool(LINE.search(rr.output)))
    if case.torch and case.py_modules:
        v.evidence["stack_check"] = stack_note(ctx, case.py_modules)
    return v
