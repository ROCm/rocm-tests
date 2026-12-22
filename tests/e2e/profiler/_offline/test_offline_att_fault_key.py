# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of rpo_303's known gfx1151 thread-trace fault: a hung default --att run is the known defect only on
gfx1151 and only with its signature (the traced process's page fault at the thread-trace address, or rocprofv3's
queue-sync timeout line). No GPU required."""

from __future__ import annotations

import pytest

from tests.e2e.profiler import _case_att_kernel_selection as sel
from tests.e2e.profiler._constants import KNOWN_DEFECTS

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

KLOG = [
    "amdgpu 0000:c4:00.0: [gfxhub] page fault (src_id:0 ring:40 vmid:8 pasid:5915)",
    "amdgpu 0000:c4:00.0:  Process att_sel pid 133772 thread att_sel pid 133772",
    "amdgpu 0000:c4:00.0:   in page starting at address 0x0000700000000000 from client 10",
    "amdgpu 0000:c4:00.0: GCVM_L2_PROTECTION_FAULT_STATUS:0x00841650",
]
SYNC = "W1205 12:00:00.1 1 queue.cpp:1889] Timeout while waiting for queue sync: 1 kernels still active"


def test_fault_lines_are_the_traced_process_at_the_thread_trace_address():
    assert sel.att_fault_lines(KLOG, [133772]) == [KLOG[2].strip()]
    assert sel.att_fault_lines(KLOG, [1]) == []  # another process's fault
    other = [*KLOG[:2], "amdgpu 0000:c4:00.0:   in page starting at address 0x00007f0000001000 from client 10"]
    assert sel.att_fault_lines(other, [133772]) == []


def test_hang_is_known_only_on_gfx1151_with_the_signature():
    key = sel.ATT_FAULT_KEY
    assert key in KNOWN_DEFECTS
    lines = sel.att_fault_lines(KLOG, [133772])
    assert sel.att_fault_known("gfx1151", lines, "") == key
    assert sel.att_fault_known("gfx1151", [], SYNC) == key  # no readable kernel log: the console line
    assert sel.att_fault_known("gfx1151", [], "") is None  # no signature: new
    assert sel.att_fault_known("gfx942", lines, SYNC) is None  # another GPU: new
    v = sel.hung_default_run(124, True, sel.own_faults(KLOG, [133772]), key)
    assert [f.known for f in v.findings] == [key]
    v = sel.hung_default_run(124, True, [], None)
    assert [f.known for f in v.findings] == [None]
