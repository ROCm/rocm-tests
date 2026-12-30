# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Read the node helper's scan of a rocprofv3 output directory (CSV kernel names, CSV line counts, rocpd counts)."""

from __future__ import annotations

import collections
import re


def norm_kernel(name: str) -> str:
    """Kernel name without arguments and without the code-object descriptor suffix (.kd, ' [clone .kd]')."""
    return re.sub(r"(\.kd| \[clone \.kd\])$", "", name.split("(")[0])


def kernel_records(scan: dict | None) -> collections.Counter:
    """Normalized kernel names over every *kernel_trace.csv of the scan."""
    c: collections.Counter = collections.Counter()
    for name, n in ((scan or {}).get("kernel_names") or {}).items():
        c[norm_kernel(name)] += n
    return c


def raw_kernel_names(scan: dict | None) -> dict[str, int]:
    return dict((scan or {}).get("kernel_names") or {})


def rocpd_total(scan: dict | None, table: str) -> int:
    """Sum of count(*) of a table over every readable database (unreadable ones count 0)."""
    return sum(t.get(table, 0) for t in ((scan or {}).get("rocpd") or {}).values() if isinstance(t.get(table), int))


def subdir_of(relpath: str) -> str:
    return relpath.split("/", 1)[0] if "/" in relpath else ""
