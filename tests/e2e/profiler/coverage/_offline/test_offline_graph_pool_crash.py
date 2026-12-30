# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the graph cases' signal-pool crash key (g_01, g_04, g_06): a traced graph run killed by SIGSEGV
is the known signal-pool crash only when the crash lines the driver kept after it name rocprofiler-sdk's pool release;
a crash without them, or any other bad run, stays new. No GPU required."""

from __future__ import annotations

import pytest

from tests.e2e.profiler._constants import SIGNAL_POOL_RELEASE
from tests.e2e.profiler.coverage import _cases, _oracles as o
from tests.e2e.profiler.coverage._lab import to_verdict

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

BASE = """bare chain 64 256 | mode=chain launched=16512 host_us_per_node=1.469 |
kernel chain 64 256 | mode=chain launched=16512 host_us_per_node=4.138 | records=16512 missing=0 end<=start=0
pmc chain 256 64 |  | NO_TRACE rc=139
{crash}bare eager 256 64 | mode=eager launched=16896 host_us_per_node=1.457 |
pmc eager 256 64 | mode=eager launched=16896 host_us_per_node=81.811 | records=16896 missing=0 end<=start=0
"""
POOL = "  crash: PC: @     0x7e513d1952f4  (unknown)  rocprofiler::common::container::pool<>::release()\n"


def test_g01_crash_in_the_signal_pool_is_known():
    v, ev = o.graph_oracle("g_01")(BASE.format(crash="  crash: *** SIGSEGV received at time=1 ***\n" + POOL))
    assert v == "FAIL"
    assert "new" not in ev
    assert ev["known"][0].startswith(SIGNAL_POOL_RELEASE.key + ":1_runs")
    case = next(c for c in _cases.CASES if c.sid == "g_01")
    assert SIGNAL_POOL_RELEASE.key in case.known
    assert [f.known for f in to_verdict(case, v, dict(ev)).findings] == [SIGNAL_POOL_RELEASE.key]


def test_g01_crash_without_the_frame_or_another_failure_stays_new():
    v, ev = o.graph_oracle("g_01")(BASE.format(crash="  crash: *** SIGSEGV received at time=1 ***\n"))
    assert v == "FAIL"
    assert "known" not in ev
    assert ev["new"].startswith("pmc_chain_256_64")
    # a lost record next to a pool crash: the crash is known, the loss new
    lost = BASE.format(crash=POOL).replace(
        "records=16896 missing=0 end<=start=0", "records=16890 missing=6 end<=start=0"
    )
    v, ev = o.graph_oracle("g_01")(lost)
    assert v == "FAIL"
    assert ev["known"]
    assert ev["new"].startswith("pmc_eager_256_64")
