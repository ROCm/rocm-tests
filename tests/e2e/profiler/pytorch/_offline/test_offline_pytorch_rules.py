# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks that the PyTorch drivers take the ROCTx library of the ROCm build under test only (c1b and the
sub-area's binding). No GPU required."""

from __future__ import annotations

import pathlib

import pytest

from tests.e2e.profiler.pytorch import _lab_oracles as lo

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

DRIVERS = pathlib.Path(__file__).resolve().parents[1] / "drivers"


def test_c1b_takes_roctx_only_from_rocm_path():
    src = (DRIVERS / "c1b_allreduce.py").read_text()
    assert "/opt/rocm" not in src
    assert "_rocm_sdk" not in src
    assert "/proc/self/maps" not in src
    assert "library_missing=" in src
    v, ev = lo.c1b()("c1b roctx_library_missing=1\nc1b mode=none run1 rc=0 elapsed=1s sizes=6\n")
    assert v == "INFRA_ERROR"
    assert "ROCm build under test" in ev["reason"]


def test_subarea_roctx_binding_never_searches_other_installs():
    src = (DRIVERS / "roctx.py").read_text()
    assert "/opt/rocm/lib" not in src.split('"""', 2)[2]
    assert "find_library" not in src
    assert "yield name\n" not in src
