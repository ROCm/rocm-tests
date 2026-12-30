# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the overhead area's ROCTx binding (only the build under test, a missing library reported), the
launch-script mode of 88 and the tiers of 07, 08 and 31. No GPU required."""

from __future__ import annotations

import importlib
import pathlib
import sys

import pytest

from tests.e2e.profiler.overhead._cases import CASES

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

DRIVERS = pathlib.Path(__file__).resolve().parents[1] / "drivers"


def test_roctx_binding_takes_only_the_build_under_test(monkeypatch, tmp_path):
    monkeypatch.setenv("ROCM_PATH", str(tmp_path / "rock"))
    monkeypatch.delenv("ROCM_HOME", raising=False)
    monkeypatch.setenv("PROFILER_TEST_DISABLE_ROCTX", "1")
    sys.path.insert(0, str(DRIVERS))
    try:
        rx = importlib.import_module("rocprof_overhead.roctx")
        rx = importlib.reload(rx)
    finally:
        sys.path.remove(str(DRIVERS))
    cands = list(rx._candidate_paths())
    assert cands[0].startswith(str(tmp_path / "rock" / "lib"))
    assert not any(c.startswith("/opt/rocm") for c in cands)
    assert not any("/" not in c for c in cands)  # no bare names (the loader's search path)
    assert rx.library_path().startswith("missing: disabled")


@pytest.mark.parametrize(
    "cid",
    ["rpo_07_overhead_host_queue_buffer", "rpo_08_overhead_forced_queue_replacement", "rpo_31_tprof_vs_rocprofv3"],
)
def test_pytorch_overhead_cases_that_skip_in_every_ci_cell_run_weekly(cid):
    assert next(c for c in CASES if c.id == cid).ci == "weekly"


def test_hpl_launch_script_copy_is_for_the_node_user_only():
    src = (DRIVERS / "hpl_tools.py").read_text()
    assert "os.chmod(dst, 0o700)" in src
    assert "0o755" not in src
