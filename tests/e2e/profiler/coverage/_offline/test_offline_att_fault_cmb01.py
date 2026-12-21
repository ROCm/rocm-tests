# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of cmb_01's gfx1151 thread-trace fault key: a CRASH row of a thread-trace pair is the known
multi-kernel thread-trace fault only on gfx1151, only when its run stopped at the time limit, and only with the
driver's evidence line showing a page fault at the thread-trace address or the queue-sync timeout. No GPU required."""

from __future__ import annotations

import pytest

from tests.e2e.profiler.coverage import _cases, _oracles as o
from tests.e2e.profiler.coverage._lab import to_verdict

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

KEY = "att_multi_kernel_fault"


def _text(gfx="gfx1151", rc=124, fault=2, sync=1, other_crash=False):
    lines = [
        f"lab_gfx={gfx}",
        f"combo att+iter fmt=- rc={rc} wall_s=300.0 irq=0 dmesg_new=8 files[] kernels[] errors=0 done=False",
        f"combo_att_signature att+iter fmt=- fault_addr={fault} queue_sync_timeout={sync}",
        "PAIRS: {'OK': 270, 'CRASH': " + str(2 if other_crash else 1) + "}",
        f"  CRASH   att+iter         rc={rc} wall=300.0 ",
    ]
    if other_crash:
        lines.append("  CRASH   kt+pmc           rc=-11 wall=3.0 ")
    return "\n".join(lines) + "\n"


def test_cmb01_declares_the_key():
    case = next(c for c in _cases.CASES if c.sid == "cmb_01")
    assert case.known == (KEY,)


def test_hung_att_pair_on_gfx1151_with_the_signature_is_known():
    v, ev = o.combo_oracle("pairs")(_text())
    assert v == "FAIL"
    assert "new" not in ev
    case = next(c for c in _cases.CASES if c.sid == "cmb_01")
    assert [f.known for f in to_verdict(case, v, dict(ev)).findings] == [KEY]
    assert o.combo_oracle("pairs")(_text(fault=0, sync=1))[1].get("new") is None  # the console line alone


def test_without_the_signature_or_elsewhere_it_stays_new():
    for kw in ({"fault": 0, "sync": 0}, {"gfx": "gfx942"}, {"rc": -11}):
        v, ev = o.combo_oracle("pairs")(_text(**kw))
        assert v == "FAIL", kw
        assert "att+iter" in ev.get("new", ""), kw
    # a known hang next to another crash: the other crash stays new
    v, ev = o.combo_oracle("pairs")(_text(other_crash=True))
    assert "kt+pmc" in ev["new"]
    assert "att+iter" not in ev["new"]
