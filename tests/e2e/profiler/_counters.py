# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared pieces of the counter cases: counter availability, waves per fixed dispatch, counter statistics, output
files."""

from __future__ import annotations

import json

from tests.common.profiler.hw_profile import counter
from tests.common.profiler.verdict import INFRA_ERROR, UNSUPPORTED, Verdict
from tests.e2e.profiler._context import CaseContext


def need_counters(ctx: CaseContext, *names: str) -> Verdict | None:
    """INFRA_ERROR when rocprofv3-avail failed (counters unknown), UNSUPPORTED when this GPU lacks one of the
    counters."""
    hw = ctx.hw()
    if hw.get("avail_ok") is False:
        return Verdict(INFRA_ERROR, reason=f"rocprofv3-avail failed ({hw.get('avail_error')})")
    for n in names:
        if not counter(n, hw):
            return Verdict(UNSUPPORTED, reason=f"counter {n} not on {hw.get('gfx')}")
    return None


def fixed_waves(hw: dict) -> int:
    """Waves of pmc_fixed's and spi_streams' kernel (304 workgroups x 256 threads): 1,216 at wave size 64."""
    return 304 * 256 // int(hw.get("wave_size") or 64)


def counter_stats(ctx: CaseContext, d: str, name: str, kernel: str = "") -> dict:
    """n, mode, min, max, ... of one counter's values in a CSV output directory ({} when unreadable)."""
    try:
        return json.loads(ctx.tool("profile_tools.py", "counter", d, name, kernel))
    except ValueError:
        return {}


def stat_int(stats: dict, key: str) -> int:
    """int(stats[key]), -1 when absent (the shell's `int(j.get(key, -1))`)."""
    try:
        return int(stats.get(key, -1))
    except (TypeError, ValueError):
        return -1


def first_file(scan: dict | None, suffix: str) -> str:
    """Relative path of the first file (sorted) ending with suffix in a scan, '' without one."""
    return next((f for f in sorted((scan or {}).get("files", [])) if f.endswith(suffix)), "")
