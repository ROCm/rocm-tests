# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Structure checks of rocprofv3 rocpd databases (``*.db`` from ``--output-format rocpd``).

Record counting is done by ``node_helper.trace_records`` (``rocpd_count``, ``has_rocpd_schema``, run on the node); this
module checks the database's content on the coordinator, using the same read-only queries. Standard library only.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
import sqlite3

from tests.common.profiler.node_helper.trace_records import has_rocpd_schema, rocpd_count
from tests.common.profiler.validators.base import Checks


def check_rocpd_db(path: str | Path, checks: Checks) -> bool:
    """Content of one rocpd database. Returns True when every check passes."""
    path = Path(path)
    before = len(checks.findings)
    try:
        db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        checks.check("rocpd opens", False, f"{path.name}: cannot open: {exc}")
        return False

    with contextlib.closing(db):
        if not has_rocpd_schema(db):
            checks.check("rocpd schema", False, f"{path.name}: no rocpd table or view (empty or half-written file)")
            return False

        processes, _ = rocpd_count(db, ["select count(*) from processes"])
        checks.check("rocpd processes non-empty", processes >= 1, f"{path.name}: processes has {processes} rows")

        kernels, _ = rocpd_count(db, ["select count(*) from kernels"])
        if kernels > 0:
            symbols, _ = rocpd_count(db, ["select count(*) from kernel_symbols"])
            objects, _ = rocpd_count(db, ["select count(*) from code_objects"])
            checks.check(
                "rocpd kernel symbols present",
                symbols >= 1,
                f"{path.name}: kernels has {kernels} rows but kernel_symbols is empty",
            )
            checks.check(
                "rocpd code objects present",
                objects >= 1,
                f"{path.name}: kernels has {kernels} rows but code_objects is empty",
            )
            reversed_, _ = rocpd_count(db, ["select count(*) from kernels where start > end"])
            checks.check(
                "rocpd kernel timestamps ordered",
                reversed_ == 0,
                f"{path.name}: {reversed_} kernel rows with start > end",
            )
    return len(checks.findings) == before


def check_rocpd_output(directory: str | Path, checks: Checks) -> bool:
    """Check every ``*.db`` under *directory*; True when all of them pass."""
    files = sorted(Path(directory).rglob("*.db"))
    checks.check("rocpd files present", bool(files), f"no *.db under {directory}")
    if not files:
        return False
    before = len(checks.findings)
    for f in files:
        check_rocpd_db(f, checks)
    return len(checks.findings) == before
