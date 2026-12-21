# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared ``AMD_LOG_LEVEL=7`` log and crash/fatal-signature checks.

Used by rocprofv3, rocprof-systems and rocprof-compute tests when scanning tool output or ``AMD_LOG_LEVEL=7`` logs for
hardware exceptions, GPU hangs, crashes, RCCL errors and profiler-fatal signatures.
"""

from __future__ import annotations

from pathlib import Path
import re

from tests.common.profiler.validators.base import Checks

CRASH_PATTERNS: tuple[str, ...] = (
    "Segmentation fault",
    "SIGSEGV",
    "SIGABRT",
    "Aborted",
    "core dumped",
)

RCCL_ERROR_PATTERNS: tuple[str, ...] = (
    "NCCL WARN",
    "NCCL ERROR",
    "unhandled system error",
)

# Profiler-fatal signatures. SIGSEGV is intentionally omitted here because it is already in CRASH_PATTERNS and both
# checkers run over the same content.
PROFILER_FATAL_PATTERNS: tuple[str, ...] = (
    "Check failed: info && ctx",
    "ring_buffer: munmap failed",
    "munmap failed: Invalid argument",
    "mmap failed with errno 22",
    "Timeout while waiting for queue sync",
)


def validate_amd_log(log_path: str | Path) -> set[str]:
    """Scan an ``AMD_LOG_LEVEL=7`` log file for HW exceptions, GPU hangs, general failures and profiler fatals.

    Returns a set of error strings (empty set means clean).
    """
    try:
        content = Path(log_path).read_text(encoding="latin-1")
    except OSError:
        return {"Failed to read the AMD log level output file"}

    hw_exceptions = re.findall(r"\n(.*HW\sException.*)\n", content)
    gpu_hangs = re.findall(r"\n(.*GPU\sHang.*)\n", content)
    general_failures = re.findall(r"\n(.*FAILED:.*)\n", content)
    errors = {*hw_exceptions, *gpu_hangs, *general_failures}
    for pattern in PROFILER_FATAL_PATTERNS:
        if pattern in content:
            errors.add(f"Profiler-fatal signature detected: '{pattern}' found in output")
    return errors


def extract_result_file_paths(log_path: str | Path) -> list[str]:
    """Extract unique ``Opened result file: <path>`` entries from an AMD log."""
    files: set[str] = set()
    with open(log_path, encoding="latin-1") as fh:
        for line in fh:
            match = re.search(r"Opened result file:\s+(\S+)", line)
            if match:
                files.add(match.group(1))
    return sorted(files)


def extract_guids_from_log(log_path: str | Path) -> dict[str, str]:
    """Extract ``file path -> UUID`` mappings from an AMD log."""
    guids: dict[str, str] = {}
    with open(log_path, encoding="latin-1") as fh:
        for line in fh:
            match = re.search(r"Opened result file:\s+(?P<FileName>\S+)\s\(UUID=(?P<GUID>.*)\)", line)
            if match:
                guids[match.group("FileName").strip()] = match.group("GUID").strip()
    return guids


def _check_patterns(
    content: str, patterns: tuple[str, ...], check_name: str, label: str, checks: Checks | None
) -> bool:
    hits = [p for p in patterns if p in content]
    if checks is not None:
        for pattern in hits:
            checks.check(check_name, False, f"{label}: '{pattern}' found in output")
        if not hits:
            checks.check(check_name, True, "")
    return not hits


def check_for_crashes(content: str, checks: Checks | None = None) -> bool:
    """Check output/log content for crash indicators (segfault, abort, core dump)."""
    return _check_patterns(content, CRASH_PATTERNS, "no crashes", "Crash detected", checks)


def check_for_rccl_errors(content: str, checks: Checks | None = None) -> bool:
    """Check output/log content for RCCL errors or warnings."""
    return _check_patterns(content, RCCL_ERROR_PATTERNS, "no RCCL errors", "RCCL error detected", checks)


def check_for_profiler_fatals(content: str, checks: Checks | None = None) -> bool:
    """Check output/log content for known profiler-fatal signatures."""
    return _check_patterns(
        content,
        PROFILER_FATAL_PATTERNS,
        "no profiler fatals",
        "Profiler-fatal signature detected",
        checks,
    )
