# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Output checks every profiler suite needs: files, text, JSON keys, trace events, Perfetto names.

Each check returns True when it holds. When it does not, it records a failed check on the given
:class:`~tests.common.profiler.validators.base.Checks` (if any) and returns False; with ``checks=None`` it only returns
the bool, so a test can also use it as a plain condition. Nothing here knows a tool: the same helpers check rocprofv3
output directories, rocprof-sys traces and rocprof-compute workload directories.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import glob
import os
from pathlib import Path
import re
from typing import Any

from tests.common.profiler.validators.base import Checks

# AMDGPU kernel-descriptor symbols (``_Z...kd``): kineto's demangler does not strip the ".kd" suffix before demangling,
# so they pass through unchanged on both the roctracer and the rocprofiler-sdk backends. Accepted as an upstream gap,
# not counted as a profiler regression.
_KD_KERNEL_DESC_RE = re.compile(r"^_Z.+\.kd$")

_SCAN_CHUNK = 8 << 20  # bytes read per step when scanning a trace for names


def _record(checks: Checks | None, name: str, passed: bool, detail: str = "") -> bool:
    if checks is not None:
        checks.check(name, passed, detail)
    return passed


# ---------------------------------------------------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------------------------------------------------


def find_output_files(directory: str | os.PathLike[str], suffixes: str | Iterable[str]) -> list[str]:
    """Sorted non-hidden files under *directory* (recursive) whose suffix is in *suffixes*, e.g. ``(".proto",)``;
    an empty list when the directory does not exist."""
    wanted = {suffixes} if isinstance(suffixes, str) else set(suffixes)
    root = Path(directory)
    if not root.exists():
        return []
    return sorted(str(p) for p in root.rglob("*") if p.is_file() and not p.name.startswith(".") and p.suffix in wanted)


def find_trace_files(directory: str | os.PathLike[str]) -> list[str]:
    """Perfetto trace files (``.proto`` and ``.pftrace``) under *directory*."""
    return find_output_files(directory, (".proto", ".pftrace"))


def find_rocpd_files(directory: str | os.PathLike[str]) -> list[str]:
    """rocpd database files (``.db``) under *directory*."""
    return find_output_files(directory, (".db",))


def check_file_exists(path: str | os.PathLike[str], min_size: int = 0, checks: Checks | None = None) -> bool:
    """*path* exists and, with *min_size* > 0, has at least that many bytes."""
    p = Path(path)
    if not p.exists():
        return _record(checks, "file exists", False, f"File does not exist: {path}")
    if min_size > 0 and p.stat().st_size < min_size:
        return _record(
            checks, "file exists", False, f"File too small: {path} ({p.stat().st_size} bytes, expected >= {min_size})"
        )
    return _record(checks, "file exists", True)


def check_file_nonempty(path: str | os.PathLike[str], checks: Checks | None = None) -> bool:
    """*path* exists and is not empty."""
    return check_file_exists(path, min_size=1, checks=checks)


def check_files_match_pattern(
    directory: str | os.PathLike[str], pattern: str, min_count: int = 1, checks: Checks | None = None
) -> bool:
    """At least *min_count* files in *directory* match the glob *pattern* (``**`` is not recursive here)."""
    matches = glob.glob(os.path.join(directory, pattern))
    if len(matches) < min_count:
        return _record(
            checks,
            "files match pattern",
            False,
            f"Expected >= {min_count} files matching '{pattern}' in {directory}, found {len(matches)}",
        )
    return _record(checks, "files match pattern", True)


# ---------------------------------------------------------------------------------------------------------------------
# Text and JSON
# ---------------------------------------------------------------------------------------------------------------------


def check_regex_in_text(text: str, pattern: str, must_match: bool = True, checks: Checks | None = None) -> bool:
    """*pattern* is found in *text* (``must_match``) or is not found in it (``not must_match``)."""
    found = re.search(pattern, text) is not None
    if must_match and not found:
        return _record(checks, "regex in text", False, f"Pattern '{pattern}' not found in text")
    if not must_match and found:
        return _record(checks, "regex in text", False, f"Pattern '{pattern}' unexpectedly found in text")
    return _record(checks, "regex in text", True)


def check_json_has_keys(data: Mapping[str, Any], keys: Sequence[str], checks: Checks | None = None) -> bool:
    """*data* has every key in *keys*."""
    missing = [k for k in keys if k not in data]
    if missing:
        return _record(checks, "json keys", False, f"Missing keys in JSON data: {missing}")
    return _record(checks, "json keys", True)


# ---------------------------------------------------------------------------------------------------------------------
# Trace events (Chrome trace JSON, as torch.profiler and rocprof-sys write it)
# ---------------------------------------------------------------------------------------------------------------------


def check_events_have_category(
    events: Iterable[Mapping[str, Any]], category: str, checks: Checks | None = None
) -> bool:
    """At least one event has ``cat`` equal to *category*."""
    if not any(e.get("cat") == category for e in events):
        return _record(checks, "events category", False, f"No events found with category '{category}'")
    return _record(checks, "events category", True)


def check_no_mangled_names(
    events: Iterable[Mapping[str, Any]], name_key: str = "name", checks: Checks | None = None
) -> bool:
    """No event name looks like a C++ mangled symbol (``_Z``); AMDGPU kernel descriptors (``_Z...kd``) are accepted."""
    accepted_kd = 0
    mangled: list[str] = []
    for event in events:
        name = event.get(name_key, "")
        if not (isinstance(name, str) and name.startswith("_Z")):
            continue
        if _KD_KERNEL_DESC_RE.match(name):
            accepted_kd += 1
        else:
            mangled.append(name)
    if mangled:
        return _record(
            checks,
            "no mangled names",
            False,
            f"Found {len(mangled)} unexpected mangled names (sample: {mangled[:3]}); "
            f"{accepted_kd} AMDGPU kernel-descriptor (.kd) symbols accepted.",
        )
    return _record(checks, "no mangled names", True)


# ---------------------------------------------------------------------------------------------------------------------
# Perfetto traces
# ---------------------------------------------------------------------------------------------------------------------


def names_in_file(path: str | os.PathLike[str], names: Iterable[str]) -> set[str]:
    """Which of *names* (ASCII) occur as bytes in the file.

    Perfetto stores interned strings (API names, counter track names, categories) as UTF-8 in the protobuf, so a byte
    scan confirms whether a name was captured without a protobuf dependency. The file is read in chunks, with an
    overlap of the longest name minus one byte so a name that crosses a chunk boundary is still found; the scan stops
    when every name has been seen.
    """
    needles = {n: n.encode() for n in names}
    if not needles:
        return set()
    keep = max(len(b) for b in needles.values()) - 1
    found: set[str] = set()
    tail = b""
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(_SCAN_CHUNK)
            if not chunk:
                break
            data = tail + chunk
            found |= {n for n, b in needles.items() if n not in found and b in data}
            if len(found) == len(needles):
                break
            tail = data[-keep:] if keep > 0 else b""
    return found


def check_proto_contains(
    path: str | os.PathLike[str], names: str | Sequence[str], must_match: bool = True, checks: Checks | None = None
) -> bool:
    """A Perfetto ``.proto`` / ``.pftrace`` has all *names* (``must_match``) or none of them (``not must_match``)."""
    wanted = [names] if isinstance(names, str) else list(names)
    p = Path(path)
    if not p.exists():
        return _record(checks, "proto contains", False, f"File does not exist: {path}")
    try:
        found = names_in_file(p, wanted)
    except OSError as exc:
        return _record(checks, "proto contains", False, f"Could not read {path}: {exc}")
    if must_match:
        missing = [n for n in wanted if n not in found]
        if missing:
            return _record(checks, "proto contains", False, f"Expected name(s) not found in {p.name}: {missing}")
        return _record(checks, "proto contains", True)
    present = [n for n in wanted if n in found]
    if present:
        return _record(checks, "proto contains", False, f"Unexpected name(s) found in {p.name}: {present}")
    return _record(checks, "proto contains", True)
