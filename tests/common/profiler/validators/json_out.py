# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Structure checks of rocprofv3 JSON output (``*results.json`` from ``--output-format json``).

Record counting is done by ``node_helper.trace_records.json_counts``; this module checks the file's structure:
one process, at least one agent, a positive producing pid. Standard library only.
"""

from __future__ import annotations

import json
from pathlib import Path

from tests.common.profiler.validators.base import Checks

TOOL_KEY = "rocprofiler-sdk-tool"


def check_json_results(path: str | Path, checks: Checks) -> bool:
    """Structure of one rocprofv3 results JSON file. Returns True when every check passes."""
    path = Path(path)
    before = len(checks.findings)
    try:
        data = json.loads(path.read_text(errors="replace"))
    except (OSError, ValueError) as exc:
        checks.check("json parses", False, f"{path.name}: {exc}")
        return False

    tools = data.get(TOOL_KEY) if isinstance(data, dict) else None
    checks.check("json has tool section", isinstance(tools, list) and bool(tools), f"{path.name}: no {TOOL_KEY} list")
    if not isinstance(tools, list) or not tools:
        return False

    # The first element is the one validated; several elements mean several processes in one file.
    checks.check("json single process", len(tools) == 1, f"{path.name}: {len(tools)} process elements, expected 1")
    tool = tools[0] if isinstance(tools[0], dict) else {}
    agents = tool.get("agents") or []
    checks.check(
        "json agents present", len(agents) >= 1, f"{path.name}: agents has {len(agents)} entries, expected >= 1"
    )
    pid = (tool.get("metadata") or {}).get("pid")
    checks.check(
        "json metadata pid positive",
        isinstance(pid, int) and not isinstance(pid, bool) and pid > 0,
        f"{path.name}: metadata.pid = {pid!r}, expected a positive int",
    )
    return len(checks.findings) == before


def check_json_output(directory: str | Path, checks: Checks) -> bool:
    """Check every ``*results.json`` under *directory*; True when all of them pass."""
    files = sorted(f for f in Path(directory).rglob("*.json") if f.name.endswith("results.json"))
    checks.check("json files present", bool(files), f"no *results.json under {directory}")
    if not files:
        return False
    before = len(checks.findings)
    for f in files:
        check_json_results(f, checks)
    return len(checks.findings) == before
