# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the exit-status rule in 13 and 21 (their drivers return every run's status) and the tier of 97.
No GPU required."""

from __future__ import annotations

import importlib
import pathlib

import pytest

from tests.common.profiler.verdict import FAIL, INFRA_ERROR, PASS
from tests.e2e.profiler.perturbation._cases import CASES

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

DRIVERS = pathlib.Path(__file__).resolve().parents[1] / "drivers"


def _mod(name: str):
    return importlib.import_module(f"tests.e2e.profiler.perturbation.{name}")


def _run(where, rc, profiled=True):
    return {"rc": rc, "profiled": profiled, "where": where, "text": ""}


def test_21_judges_every_runs_exit_status():
    m = _mod("_case_pmc_idle_clock")
    modes = ["none", "kernel", "pmc"]
    res = {"modes": {x: {"clk": 2100} for x in modes}, "runs": [_run("none", 0, False), _run("kernel", 0)]}
    assert m.judge(res, modes).status == PASS
    res["runs"].append(_run("pmc", 139))
    v = m.judge(res, modes)
    assert v.status == FAIL
    assert [(f.where, f.check) for f in v.findings] == [("pmc", "run_failed")]
    res["runs"] = [_run("none", 1, False)]
    assert m.judge(res, modes).status == INFRA_ERROR
    assert 'out["runs"].append' in (DRIVERS / "pmc_idle_clock.py").read_text()


def test_13_judges_every_runs_exit_status():
    m = _mod("_case_cu_mask_queue_path")
    modes = ["none", "kernel"]
    env = {f"{mm}.{v}": [10.0, 10.0] if v == "plain" else [40.0, 40.0] for mm in modes for v in ("plain", "hsa")}
    env.update({f"{mm}.roc_global": [40.0, 40.0] for mm in modes})
    res = {"stream": {mm: [4.0, 4.0, 4.0] for mm in modes}, "env": env, "runs": [_run("none.cumask.1", 0, False)]}
    assert m.judge(res, modes, 16, 304, 8).status == PASS
    res["runs"].append(_run("kernel.hsa.envmask.2", 134))
    v = m.judge(res, modes, 16, 304, 8)
    assert v.status == FAIL
    assert [f.check for f in v.findings] == ["run_failed"]
    res["runs"] = [_run("none.cumask.1", 139, False)]
    assert m.judge(res, modes, 16, 304, 8).status == INFRA_ERROR
    src = (DRIVERS / "cu_mask_queue_path.py").read_text()
    assert src.count("judged(n.run(") == 2


def test_97_runs_weekly():
    assert next(c for c in CASES if c.id == "rpo_97_kfd_process_visibility").ci == "weekly"


def test_64_without_rccl_tests_is_not_applicable():
    """rccl-tests ship only in a -tests build of ROCm: like the SDK's test sources, UNSUPPORTED (missing-tool rule)."""
    import types

    m = _mod("_case_attach_ready_collectives")
    ctx = types.SimpleNamespace(node=types.SimpleNamespace(rock_dir="/r"), sh=lambda c: types.SimpleNamespace(ok=False))
    v = m.run(ctx)
    assert v.status == "UNSUPPORTED"
    assert "-tests build" in v.reason
