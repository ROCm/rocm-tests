# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of MX1's gfx1151 thread-trace fault key: a stopped MX1 run on gfx1151 is the known multi-kernel
thread-trace fault only with a kernel-log page fault at the thread-trace address or rocprofv3's queue-sync timeout line;
another combination, another GPU, a run that exited, or neither line keeps it new. No GPU required."""

from __future__ import annotations

import importlib
import pathlib
import sys

import pytest

from tests.e2e.profiler.combinations._cases import COMBO_KNOWN

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "drivers"))
fc = importlib.import_module("feature_combo_run")

KLOG = [
    "[  1.0] amdgpu 0000:c4:00.0: amdgpu: [gfxhub] page fault (src_id:0 ring:40 vmid:8 pasid:5915)",
    "[  1.0] amdgpu 0000:c4:00.0: amdgpu:  Process feat_app pid 4242 thread feat_app pid 4242",
    "[  1.0] amdgpu 0000:c4:00.0: amdgpu:   in page starting at address 0x0000700000000000 from client 10",
]
SYNC = "W1217 00:00:00.1 1 queue.cpp:1889] Timeout while waiting for queue sync: 1 kernels still active"
KEY = "att_multi_kernel_fault"


def test_mx1_declares_the_key():
    assert KEY in COMBO_KNOWN["MX1"]
    assert sorted(fc.ATT_FAULT_COMBOS) == ["MX1"]


def test_known_only_on_a_stopped_gfx1151_mx1_run_with_its_signature():
    assert fc.att_fault_known("MX1", "gfx1151", 124, False, "", KLOG) == KEY
    assert fc.att_fault_known("MX1", "gfx1151", None, True, SYNC, []) == KEY
    assert fc.att_fault_known("MX1", "gfx1151", 137, False, SYNC, None) == KEY
    # neither line, another address, an exit, another GPU or another combination: not the key
    assert fc.att_fault_known("MX1", "gfx1151", 124, False, "", []) == ""
    other = [*KLOG[:2], KLOG[2].replace("0x0000700000000000", "0x00007f0000001000")]
    assert fc.att_fault_known("MX1", "gfx1151", 124, False, "", other) == ""
    assert fc.att_fault_known("MX1", "gfx1151", 0, False, SYNC, KLOG) == ""
    assert fc.att_fault_known("MX1", "gfx1151", -11, False, SYNC, KLOG) == ""
    assert fc.att_fault_known("MX1", "gfx942", 124, False, SYNC, KLOG) == ""
    assert fc.att_fault_known("MX16", "gfx1151", 124, False, SYNC, KLOG) == ""
