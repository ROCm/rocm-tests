# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Structure checks of rocprofv3 CSV output (the ``--output-format csv`` files).

Record counting is done by ``node_helper.trace_records`` (run on the node); this module checks the files' structure and
content on the coordinator: required columns, positive dispatch ids, ordered timestamps, numeric counter values.
Standard library only.
"""

from __future__ import annotations

import csv
from pathlib import Path

from tests.common.profiler.node_helper.trace_records import CSV_API, CSV_KINDS, csv_rows
from tests.common.profiler.validators.base import Checks

TRACE_COLUMNS = ("Domain", "Function", "Process_Id", "Thread_Id", "Correlation_Id", "Start_Timestamp", "End_Timestamp")
KERNEL_COLUMNS = ("Dispatch_Id", "Kernel_Name", "Agent_Id", "Start_Timestamp", "End_Timestamp")
COPY_COLUMNS = ("Source_Agent_Id", "Destination_Agent_Id", "Start_Timestamp", "End_Timestamp")
COUNTER_COLUMNS = ("Dispatch_Id", "Kernel_Name", "Counter_Name", "Counter_Value")

# required columns and timestamp columns per record kind (kind names as in trace_records.CSV_KINDS)
REQUIRED: dict[str, tuple[str, ...]] = {
    "kernel": KERNEL_COLUMNS,
    "copy": COPY_COLUMNS,
    "counter_rows": COUNTER_COLUMNS,
    "marker": TRACE_COLUMNS,
    "api": TRACE_COLUMNS,
}
TIMED = frozenset({"kernel", "copy", "marker", "api"})


def kind_of(path: Path) -> str | None:
    """The record kind of a CSV output file, by its name (same rule as trace_records.csv_counts)."""
    kind = next((k for suffix, k in CSV_KINDS if path.name.endswith(suffix)), None)
    if kind is None and "pc_sampling" in path.name:
        kind = "pc_sample"
    if kind is None and path.name.endswith(CSV_API):
        kind = "api"
    return kind


def check_csv_file(path: str | Path, checks: Checks) -> bool:
    """Structure of one CSV output file: required columns, rows parse, and (per kind) the content rules."""
    path = Path(path)
    kind = kind_of(path)
    if kind is None or kind not in REQUIRED:
        return True  # not a kind this module checks (e.g. agent_info, pc_sampling)

    try:
        rows = csv_rows(path)
    except (OSError, csv.Error) as exc:
        checks.check(f"csv readable {kind}", False, f"{path.name}: cannot be parsed: {exc}")
        return False
    if not rows:
        checks.check(f"csv has rows {kind}", False, f"{path.name}: no data rows")
        return False

    missing = [c for c in REQUIRED[kind] if c not in rows[0]]
    before = len(checks.findings)
    checks.check(f"csv columns {kind}", not missing, f"{path.name}: missing columns {missing}")
    if missing:
        return False

    if kind == "kernel":
        bad = sum(1 for r in rows if not (r["Dispatch_Id"] or "").isdigit() or int(r["Dispatch_Id"]) <= 0)
        checks.check("csv dispatch ids positive", bad == 0, f"{path.name}: {bad} rows with Dispatch_Id <= 0")
    if kind == "counter_rows":
        bad = sum(1 for r in rows if not _is_number(r["Counter_Value"]))
        checks.check("csv counter values numeric", bad == 0, f"{path.name}: {bad} non-numeric Counter_Value rows")
    if kind in TIMED:
        bad = sum(1 for r in rows if not _ordered(r["Start_Timestamp"], r["End_Timestamp"]))
        checks.check(
            "csv timestamps ordered", bad == 0, f"{path.name}: {bad} rows with Start_Timestamp > End_Timestamp"
        )
    return len(checks.findings) == before


def check_csv_output(directory: str | Path, checks: Checks) -> bool:
    """Check every CSV output file under *directory*; returns True when all of them pass."""
    files = sorted(Path(directory).rglob("*.csv"))
    checks.check("csv files present", bool(files), f"no CSV files under {directory}")
    if not files:
        return False
    before = len(checks.findings)
    for f in files:
        check_csv_file(f, checks)
    return len(checks.findings) == before


def _is_number(text: str | None) -> bool:
    try:
        float(text or "")
    except ValueError:
        return False
    return True


def _ordered(start: str | None, end: str | None) -> bool:
    try:
        return int(start or "") <= int(end or "")
    except ValueError:
        return False
