# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Helpers shared by the amd-smi CLI subtests.

Every call runs the ``amd_smi_binary`` fixture's ``<rock_dir>/bin/amd-smi`` on the
target node with the ``ld_path`` fixture's ``LD_LIBRARY_PATH`` and fails the test
when amd-smi exits non-zero.
"""

from __future__ import annotations

import dataclasses
import json
import re
import shlex
from typing import Any

_SECTION_RE = re.compile(r"^(?:([A-Z]+):\s*(\d+)|([A-Z]+)\s+(\d+):)\s*$")


def run_amd_smi(executor, amd_smi: str, ld_path: dict, args: str) -> str:
    """Return the stdout of ``amd-smi <args>``; fail when amd-smi exits non-zero."""
    library_path = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    result = executor.run(f"env LD_LIBRARY_PATH={library_path} {amd_smi} {args}", timeout=300.0)
    output = (result.stdout or "") + (result.stderr or "")
    assert result.ok, f"amd-smi {args} failed (exit={result.exit_code}):\n{output[-2500:]}"
    return result.stdout or ""


def gpu_records(doc: Any) -> list[dict]:
    """GPU records of an amd-smi JSON document (newer amd-smi also has ``nic_data``)."""
    records = doc.get("gpu_data", []) if isinstance(doc, dict) else doc
    if not isinstance(records, list):
        return []
    return [record for record in records if isinstance(record, dict)]


def count_gpus(executor, amd_smi: str, ld_path: dict) -> int:
    """Number of GPUs ``amd-smi list --json`` enumerates."""
    entries = gpu_records(json.loads(run_amd_smi(executor, amd_smi, ld_path, "list --json")))
    count = sum(1 for entry in entries if "gpu" in entry)
    assert count > 0, "amd-smi list --json enumerates no GPU"
    return count


def gpu_sections(output: str) -> dict[int, str]:
    """Text of each top-level ``GPU: N`` section; a ``NIC: N`` or ``CPU: N`` header ends it."""
    sections: dict[int, list[str]] = {}
    current: list[str] | None = None
    for line in output.splitlines():
        match = _SECTION_RE.match(line)
        if match:
            name = match.group(1) or match.group(3)
            index = int(match.group(2) or match.group(4))
            current = sections.setdefault(index, []) if name == "GPU" else None
        elif current is not None:
            current.append(line)
    return {gpu: "\n".join(lines) for gpu, lines in sections.items()}


def has_value(value: Any) -> bool:
    """False for the ``N/A`` (or empty) amd-smi prints when it cannot read a value."""
    return str(value).strip().upper() not in ("NA", "N/A", "")


@dataclasses.dataclass
class SmiTarget:
    """amd-smi on the target node and the ASIC record of every GPU it lists."""

    executor: Any
    amd_smi: str
    rock_dir: str
    ld_path: dict
    asics: list[dict]

    def smi(self, args: str) -> str:
        """Return the stdout of ``amd-smi <args>``."""
        return run_amd_smi(self.executor, self.amd_smi, self.ld_path, args)

    def gpu_count(self) -> int:
        """Number of GPUs ``amd-smi list --json`` enumerates."""
        return count_gpus(self.executor, self.amd_smi, self.ld_path)

    @property
    def arch(self) -> str:
        """TARGET_GRAPHICS_VERSION of the first GPU, for example ``gfx942``."""
        return str(self.asics[0].get("target_graphics_version", ""))

    @property
    def name(self) -> str:
        """Upper-case MARKET_NAME of the first GPU."""
        return str(self.asics[0].get("market_name", "")).upper()


def smi_target(executor, amd_smi: str, rock_dir: str, ld_path: dict) -> SmiTarget:
    """Read the ASIC record of every GPU from ``amd-smi static --asic --json``."""
    doc = json.loads(run_amd_smi(executor, amd_smi, ld_path, "static --asic --json"))
    asics = [record.get("asic") or {} for record in gpu_records(doc)]
    assert asics, "amd-smi static --asic --json lists no GPU"
    return SmiTarget(executor, amd_smi, rock_dir, ld_path, asics)


def physical_gpus(t: SmiTarget) -> list[int]:
    """GPU indices of partition 0, the physical GPUs, from ``amd-smi list --json``."""
    return [
        entry["gpu"]
        for entry in gpu_records(json.loads(t.smi("list --json")))
        if "gpu" in entry and entry.get("partition_id", 0) == 0
    ]
