# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the GRBM_GUI_ACTIVE check of the combinations runner (MX4, S2): zeros at GPU performance level
'auto' on a GPU where rocprofiler-sdk warns about it (RDNA without KFD profiler interface v2) are documented counter
clock gating, reported and not judged; at profile_standard, manual or without the warning they fail. No GPU
required."""

from __future__ import annotations

import importlib
import pathlib
import sys

import pytest

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "drivers"))
fc = importlib.import_module("feature_combo_run")

WARN = (
    "W1216 23:49:33.943382 1433781 controller.cpp:98] Agent 1 (renderD128) has power_dpm_force_performance_level="
    "'{lvl}'. Set it to 'profile_standard' (e.g. via 'amd-smi set --perf-level STABLE_STD') for stable GPU counter "
    "collection. Please refer to the rocprofv3 documentation, 'Setting GPU performance level for PMC profiling' "
    "section, for more information."
)


def _grbm(busy, log):
    ch = fc.Checks()
    fc.REPORTED.clear()
    fc.grbm_check(ch, busy, log)
    return ch.failed(), list(fc.REPORTED)


def test_zeros_at_auto_with_the_sdk_warning_are_reported_not_judged():
    failed, rep = _grbm([0, 0, 5, 7], WARN.format(lvl="auto"))
    assert failed == []
    assert len(rep) == 1
    assert "2 of 4 dispatches" in rep[0]
    assert "'auto'" in rep[0]


def test_zeros_fail_at_other_levels_or_without_the_warning():
    for log in (WARN.format(lvl="manual"), WARN.format(lvl="profile_peak"), "", "no warning here"):
        failed, rep = _grbm([0, 5], log)
        assert [f[0] for f in failed] == ["pmc_grbm_positive"], log
        assert rep == []
    # no zeros: passes whatever the level
    assert _grbm([3, 5], WARN.format(lvl="auto")) == ([], [])
    assert _grbm([], WARN.format(lvl="auto")) == ([], [])
