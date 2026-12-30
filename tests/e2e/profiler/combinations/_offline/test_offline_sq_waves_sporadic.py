# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the sporadic SQ_WAVES miscount key of MX4, MX5 and S2 on gfx1151: one or two wrong dispatches (not
explained by restored waves) out of at least 1,000 judged are the known defect; more, fewer judged dispatches, another
GPU or another combination stay new. The counts are those of Strix Halo CI jobs on the 2026-12-17 nightly (1 of 2,160
in MX4 and MX5, 1 of 1,534 in S2). No GPU required."""

from __future__ import annotations

import importlib
import pathlib
import sys

import pytest

from tests.e2e.profiler.combinations._cases import COMBO_KNOWN, KNOWN_DEFECTS

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "drivers"))
fc = importlib.import_module("feature_combo_run")
KEY = "sq_waves_sporadic_miscount"


def test_declared_for_mx4_and_mx5():
    assert KEY in KNOWN_DEFECTS
    assert KEY in COMBO_KNOWN["MX4"]
    assert KEY in COMBO_KNOWN["MX5"]
    assert KEY in COMBO_KNOWN["S2"]


def test_known_only_for_one_or_two_wrong_dispatches_on_gfx1151():
    assert fc.sq_waves_sporadic("MX4", "gfx1151", 1, 2160)
    assert fc.sq_waves_sporadic("MX5", "gfx1151", 2, 2160)
    assert not fc.sq_waves_sporadic("MX4", "gfx1151", 3, 2160)  # more: a systematic miscount
    assert not fc.sq_waves_sporadic("MX4", "gfx1151", 0, 2160)
    assert fc.sq_waves_sporadic("S2", "gfx1151", 1, 1534)
    assert not fc.sq_waves_sporadic("S2", "gfx1151", 3, 1534)
    assert not fc.sq_waves_sporadic("MX4", "gfx1151", 1, 999)  # too few judged to call it sporadic
    assert not fc.sq_waves_sporadic("MX4", "gfx942", 1, 2160)
    assert not fc.sq_waves_sporadic("UC6", "gfx1151", 1, 2160)


def test_restored_waves_are_not_wrong():
    by = {
        13: {"SQ_WAVES": 18072, "SQ_WAVES_RESTORED": 0},
        72: {"SQ_WAVES": 0, "SQ_WAVES_RESTORED": 0},
        9: {"SQ_WAVES": 33000, "SQ_WAVES_RESTORED": 232},
    }
    wrong, preempted, _ = fc.sq_waves_off(by, {13: 32768, 72: 32768, 9: 32768}, "SQ_WAVES_RESTORED")
    assert wrong == [13, 72]
    assert preempted == [9]
