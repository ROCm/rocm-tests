# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline check of the combination cases' tiers: a case that reads a Perfetto trace is weekly. No GPU required."""

from __future__ import annotations

import pytest

from tests.e2e.profiler.combinations import _cases

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]


def test_uc8_runs_weekly():
    assert "rpo_348_profiling_recipe_UC8" not in _cases.NIGHTLY
    assert next(c for c in _cases.CASES if c.id == "rpo_348_profiling_recipe_UC8").ci == "weekly"
