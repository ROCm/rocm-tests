# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Shared runner for the prebuilt ``benchmark_*`` executables (hipCUB, rocThrust, rocRAND).

All of them are built on the same benchmark harness and take the same command
line: ``--size``, ``--csv-out``, ``--json-out``, ``--filter`` and so on. A run
passes when the executable exits 0 and writes a CSV file with at least one
result row. No performance threshold is applied.

Set ``PRIMBENCH_EXTRA_ARGS`` to append extra arguments to every run, for example
``--min-gpu-temp 0 --max-gpu-temp 90`` on a machine whose idle temperature is
outside the default 50-60 C window.
"""

from __future__ import annotations

import csv
import logging
import os
import pathlib
import shlex

logger = logging.getLogger(__name__)

EXE = ".exe" if os.name == "nt" else ""
NULL_DEVICE = "NUL" if os.name == "nt" else "/dev/null"
RUN_TIMEOUT_SECS = 900.0


def full_sweep() -> bool:
    """Return True when ``PRIMBENCH_FULL_SWEEP=1`` asks for every installed benchmark."""
    return os.environ.get("PRIMBENCH_FULL_SWEEP", "").strip() == "1"


def discover(bin_dir: pathlib.Path, prefix: str) -> list[str]:
    """Return the names (without suffix) of the installed executables that start with ``prefix``."""
    return sorted(p.name[: -len(EXE)] if EXE else p.name for p in bin_dir.glob(f"{prefix}*{EXE}") if p.is_file())


def _quote(value: str) -> str:
    return f'"{value}"' if os.name == "nt" else shlex.quote(value)


def _csv_rows(path: pathlib.Path) -> int:
    """Return the number of data rows (lines after the header) in the CSV file, 0 if it is missing."""
    if not path.is_file():
        return 0
    with path.open(newline="", encoding="utf-8", errors="replace") as fh:
        return max(sum(1 for _ in csv.reader(fh)) - 1, 0)


def run_benchmarks(
    names: list[str],
    *,
    label: str,
    bin_dir: pathlib.Path,
    target_executor,
    binary_cmd,
    out_dir: pathlib.Path,
    console_log: pathlib.Path,
    extra_args: str = "",
) -> None:
    """Run every benchmark in ``names`` and fail with the list of those that did not pass."""
    missing = [n for n in names if not (bin_dir / f"{n}{EXE}").is_file()]
    if missing:
        raise AssertionError(f"{label}: benchmark executables not found in {bin_dir}: {', '.join(missing)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    extra = " ".join(filter(None, [extra_args, os.environ.get("PRIMBENCH_EXTRA_ARGS", "").strip()]))
    failures: list[str] = []
    with console_log.open("w", encoding="utf-8") as log_fh:
        for name in names:
            csv_path = out_dir / f"{name}.csv"
            csv_path.unlink(missing_ok=True)
            args = f"--json-out {NULL_DEVICE} --csv-out {_quote(str(csv_path))} {extra}".strip()
            result = target_executor.run(
                binary_cmd(str(bin_dir / f"{name}{EXE}"), args),
                timeout=RUN_TIMEOUT_SECS,
            )
            rows = _csv_rows(csv_path)
            log_fh.write(f"=== {name} (exit_code={result.exit_code}, csv_rows={rows}) ===\n{result.stdout}\n")
            if result.stderr.strip():
                log_fh.write(f"--- stderr ---\n{result.stderr}\n")
            log_fh.flush()
            if not result.ok:
                failures.append(f"{name}: exit code {result.exit_code}")
            elif rows == 0:
                failures.append(f"{name}: no result rows in {csv_path.name}")

    logger.info("[primbench] %s: %d benchmark(s), %d failed", label, len(names), len(failures))
    assert names, f"{label}: no benchmarks selected"
    assert not failures, f"{label}: {len(failures)} of {len(names)} benchmark(s) failed:\n" + "\n".join(
        f"  -> {f}" for f in failures[:10]
    )
