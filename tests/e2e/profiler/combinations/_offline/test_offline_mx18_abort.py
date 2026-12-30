# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of MX18's known abort: SPM with --collection-period and kernel tracing aborting while rocprofv3
writes its rocpd database (exit 134 with the std::out_of_range / unordered_map::at lines). Only that signature is the
known defect; another abort, another signal or another combination stays new. The console excerpt is a recorded MI350X
run on the 2026-12-16 build. No GPU required."""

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

KEY = "spm_collection_period_abort"
ABORT = (
    "W1217 02:28:19.136825 3556270 simple_timer.cpp:55] SQLite3 generation :: rocpd_kernel_dispatch    :: "
    "    0.007547 sec\n"
    "terminate called after throwing an instance of 'std::out_of_range'\n"
    "  what():  unordered_map::at\n"
    "W1217 02:28:19.139880 3556292 tool.cpp:4957] [PPID=3556269][PID=3556270][TID=3556292][signal_finalization_worker] "
    "rocprofv3 finalizing after signal 6...\n"
)


def test_mx18_declares_the_key():
    assert KEY in COMBO_KNOWN["MX18"]
    assert KEY in KNOWN_DEFECTS


def test_known_only_with_the_abort_signature():
    assert fc.exit_known("MX18", 134, False, ABORT, []) == KEY
    assert fc.exit_known("MX18", -6, False, ABORT, []) == KEY
    assert fc.known_abort("MX18", 134, ABORT) == KEY
    # another exit, another throw, no message or another combination: new
    assert fc.exit_known("MX18", 139, False, ABORT, []) == ""
    other = ABORT.replace("unordered_map::at", "vector::_M_range_check")
    assert fc.exit_known("MX18", 134, False, other, []) == ""
    assert fc.exit_known("MX18", 134, False, "Aborted\n", []) == ""
    assert fc.exit_known("MX3", 134, False, ABORT, []) == ""
