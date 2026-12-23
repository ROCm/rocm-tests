# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Fail unless a rocprof CSV or JSON trace shows the HWQ launches.

A non-empty file is not enough. ``fma_kernel`` must occur at least
``streams * kernels`` times across the whole of every trace file, and the
trace must name more than one queue id. A trace with no queue-id field
fails closed. Binary pftrace files are ignored.
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys

_TRACE_SUFFIXES = (".csv", ".json")
_QUEUE_KEYS = {"queueid", "hwqueueid", "hsaqueueid"}


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _is_queue_field(name: str) -> bool:
    key = _key(name)
    return key in _QUEUE_KEYS or key.endswith("queueid")


def _queue_ids_csv(text: str) -> set[str] | None:
    """Return queue ids from a CSV, or None when it has no queue-id column."""
    rows = list(csv.reader(text.splitlines()))
    if not rows:
        return None
    column = next((i for i, name in enumerate(rows[0]) if _is_queue_field(name)), None)
    if column is None:
        return None
    return {row[column].strip() for row in rows[1:] if len(row) > column and row[column].strip()}


def _queue_ids_json(node: object, found: set[str]) -> None:
    if isinstance(node, dict):
        for name, value in node.items():
            if _is_queue_field(str(name)) and value not in (None, ""):
                found.add(str(value).strip())
            else:
                _queue_ids_json(value, found)
    elif isinstance(node, list):
        for item in node:
            _queue_ids_json(item, found)


class _TraceError(Exception):
    """A trace file could not be read or parsed."""


def _queue_ids(path: str, text: str) -> set[str] | None:
    """Return queue ids from one trace, or None when it has no queue-id field."""
    if path.lower().endswith(".csv"):
        return _queue_ids_csv(text)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise _TraceError(f"{path} is not JSON: {exc}") from exc
    found: set[str] = set()
    _queue_ids_json(payload, found)
    return found or None


def _scan(root: str) -> list[tuple[int, set[str] | None]]:
    """Return ``(fma_kernel occurrences, queue ids)`` for every non-empty trace under *root*."""
    traces = []
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            if not name.lower().endswith(_TRACE_SUFFIXES):
                continue
            path = os.path.join(dirpath, name)
            try:
                with open(path, encoding="utf-8", errors="replace") as handle:
                    text = handle.read()
            except OSError as exc:
                raise _TraceError(f"Could not read {path}: {exc}") from exc
            if text.strip():
                traces.append((text.count("fma_kernel"), _queue_ids(path, text)))
    return traces


def main() -> int:
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    streams = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    kernels = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    minimum = streams * kernels
    if not os.path.isdir(root):
        print(f"Not a directory: {root}", file=sys.stderr)
        return 1
    try:
        traces = _scan(root)
    except _TraceError as exc:
        print(exc, file=sys.stderr)
        return 1

    kernel_count = sum(count for count, _ in traces)
    id_sets = [ids for _, ids in traces if ids is not None]
    queue_ids: set[str] = set().union(*id_sets)
    print(f"fma_kernel_count: {kernel_count}")
    print(f"queue_id_count: {len(queue_ids)}")
    if not traces:
        print("No analyzable trace files found.")
        return 1
    if kernel_count < minimum:
        print(
            f"fma_kernel occurred {kernel_count} times; need at least {minimum} "
            f"({streams} streams x {kernels} kernels).",
            file=sys.stderr,
        )
        return 1
    if not id_sets:
        print("Trace has no queue-id field.", file=sys.stderr)
        return 1
    if len(queue_ids) < 2:
        print(
            f"Trace has {len(queue_ids)} queue id; DEBUG_HIP_DYNAMIC_QUEUES=2 needs more than one.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
