# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Perfetto trace (``.pftrace`` / ``.proto``) query and validation helpers.

Uses ``node_helper.trace_processor.provision`` to locate ``trace_processor_shell`` — no ``perfetto`` pip package and no
duplicate binary discovery. Runs SQL queries against the shell binary and parses CSV output with the standard library.
Works for both ``rocprofv3`` (``.pftrace``) and ``rocprof-systems`` (``.proto`` / ``.pftrace``) traces.
"""

from __future__ import annotations

from collections.abc import Sequence
import csv
import io
from pathlib import Path
import subprocess

from tests.common.profiler.node_helper import trace_processor
from tests.common.profiler.validators.assertions import find_trace_files
from tests.common.profiler.validators.base import Checks


class TraceProcessorUnavailableError(RuntimeError):
    """Raised when ``trace_processor_shell`` is not available on the host."""


def resolve_trace_processor(tp_path: str | Path | None = None, *, download: bool = False) -> str:
    """Return an executable ``trace_processor_shell`` path, or raise :class:`TraceProcessorUnavailableError`."""
    if tp_path is not None:
        p = Path(tp_path)
        if p.is_file():
            return str(p)
        raise TraceProcessorUnavailableError(f"trace_processor_shell not found at {p}")
    info = trace_processor.provision(download=download)
    if not info["path"]:
        raise TraceProcessorUnavailableError(info["reason"] or "trace_processor_shell not available")
    return info["path"]


def query_trace(
    trace_path: str | Path,
    sql: str,
    *,
    tp_path: str | Path | None = None,
    timeout: float = 60.0,
    download: bool = False,
) -> list[dict[str, str]]:
    """Run one SQL query against a Perfetto trace via ``trace_processor_shell`` and return rows as dicts."""
    tp = resolve_trace_processor(tp_path, download=download)
    proc = subprocess.run(
        [tp, "--query-string", sql, str(trace_path)],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()[:300]
        raise RuntimeError(f"trace_processor_shell failed (rc={proc.returncode}): {detail}")
    return list(csv.DictReader(io.StringIO(proc.stdout)))


def check_perfetto_trace(
    trace_path: str | Path,
    checks: Checks,
    *,
    tp_path: str | Path | None = None,
    min_slices: int = 1,
    required_categories: Sequence[str] = (),
    timeout: float = 60.0,
    download: bool = False,
) -> bool:
    """Validate one Perfetto trace's slice table: non-empty, non-negative durations, and optional categories."""
    path = Path(trace_path)
    before = len(checks.findings)
    if not path.is_file() or path.stat().st_size == 0:
        checks.check("perfetto file present", False, f"{path.name}: missing or empty")
        return False

    try:
        rows = query_trace(
            path,
            "SELECT COUNT(*) AS n, SUM(CASE WHEN dur < 0 THEN 1 ELSE 0 END) AS neg FROM slice",
            tp_path=tp_path,
            timeout=timeout,
            download=download,
        )
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        checks.check("perfetto query", False, f"{path.name}: {exc}")
        return False

    total = int(rows[0]["n"]) if rows and rows[0].get("n") else 0
    neg = int(rows[0]["neg"]) if rows and rows[0].get("neg") else 0
    checks.check("perfetto slice count", total >= min_slices, f"{path.name}: {total} slices, expected >= {min_slices}")
    checks.check("perfetto non-negative durations", neg == 0, f"{path.name}: {neg} slices with dur < 0")

    if required_categories:
        try:
            cat_rows = query_trace(
                path,
                "SELECT DISTINCT category FROM slice WHERE category IS NOT NULL",
                tp_path=tp_path,
                timeout=timeout,
                download=download,
            )
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            checks.check("perfetto categories query", False, f"{path.name}: {exc}")
            return False
        present = {r.get("category", "") for r in cat_rows}
        missing = [c for c in required_categories if c not in present]
        checks.check("perfetto required categories", not missing, f"{path.name}: missing categories {missing}")

    return len(checks.findings) == before


def check_perfetto_output(
    directory: str | Path,
    checks: Checks,
    *,
    tp_path: str | Path | None = None,
    min_slices: int = 1,
    required_categories: Sequence[str] = (),
    timeout: float = 60.0,
    download: bool = False,
) -> bool:
    """Validate every ``.pftrace`` / ``.proto`` trace under *directory*."""
    files = find_trace_files(directory)
    checks.check("perfetto files present", bool(files), f"no .pftrace/.proto files under {directory}")
    if not files:
        return False
    before = len(checks.findings)
    for f in files:
        check_perfetto_trace(
            f,
            checks,
            tp_path=tp_path,
            min_slices=min_slices,
            required_categories=required_categories,
            timeout=timeout,
            download=download,
        )
    return len(checks.findings) == before
