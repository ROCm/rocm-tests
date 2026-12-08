# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Helpers shared by the amd-smi CLI subtests.

Every call runs the ``amd_smi_binary`` fixture's ``<rock_dir>/bin/amd-smi`` on the
target node with the ``ld_path`` fixture's ``LD_LIBRARY_PATH`` and fails the test
when amd-smi exits non-zero. ``visible_smi_gpus`` finds the amd-smi index of the
GPU(s) reserved for a test.
"""

from __future__ import annotations

import dataclasses
import json
import re
import shlex
from typing import Any

_SECTION_RE = re.compile(r"^(?:([A-Z]+):\s*(\d+)|([A-Z]+)\s+(\d+):)\s*$")
_AGENT_RE = re.compile(r"^\s*Agent\s+\d+\s*$")
_KFD_NODE_PROPERTIES = "/sys/class/kfd/kfd/topology/nodes/{}/properties"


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


def rocminfo_gpu_agents(output: str) -> list[tuple[int, int]]:
    """``(Internal Node ID, BDFID)`` of each GPU agent in ``rocminfo`` output.

    ``Internal Node ID`` is the agent's KFD topology node and ``BDFID`` is that node's
    ``location_id``, the PCI bus, device and function.
    """
    agents: list[dict[str, str]] = []
    for line in output.splitlines():
        if _AGENT_RE.match(line):
            agents.append({})
        elif agents:
            key, sep, value = line.partition(":")
            if sep:
                agents[-1].setdefault(key.strip(), value.strip())
    gpus = [agent for agent in agents if agent.get("Device Type") == "GPU"]
    bad = [agent.get("Name") for agent in gpus if not agent.get("Internal Node ID", "").isdigit()]
    bad += [agent.get("Name") for agent in gpus if not agent.get("BDFID", "").isdigit()]
    assert not bad, f"rocminfo shows GPU agent(s) {bad} without a numeric Internal Node ID and BDFID"
    return [(int(agent["Internal Node ID"]), int(agent["BDFID"])) for agent in gpus]


def kfd_bdf(properties: str, bdfid: int) -> str:
    """The PCI BDF (``dddd:bb:dd.f``) amd-smi shows for a KFD node, from the node's ``properties``.

    amd-smi builds it from the node's ``domain`` and ``location_id``. The ``location_id``
    must equal the rocminfo ``BDFID`` of the agent on the node, or the node is not the agent's.
    """
    props = dict(line.split() for line in properties.splitlines() if len(line.split()) == 2)
    location, domain = props.get("location_id", ""), props.get("domain", "")
    assert location.isdigit(), f"KFD node properties have no location_id:\n{properties}"
    assert domain.isdigit(), f"KFD node properties have no domain:\n{properties}"
    assert int(location) == bdfid, f"KFD node location_id {location} is not the rocminfo BDFID {bdfid}"
    loc = int(location)
    return f"{int(domain):04x}:{(loc >> 8) & 0xFF:02x}:{(loc >> 3) & 0x1F:02x}.{loc & 0x7:x}"


def match_smi_gpu(listed: list[dict], bdf: str, node: int) -> int:
    """amd-smi index of the GPU at PCI ``bdf``; ``node_id`` picks among partitions that share the BDF."""
    matches = [entry for entry in listed if "gpu" in entry and str(entry.get("bdf", "")).lower() == bdf]
    if len(matches) > 1:
        matches = [entry for entry in matches if entry.get("node_id") == node]
    assert len(matches) == 1, f"amd-smi list --json has {len(matches)} GPU(s) at BDF {bdf} (KFD node {node}): {listed}"
    return int(matches[0]["gpu"])


def visible_smi_gpus(executor, amd_smi: str, rock_dir: str, ld_path: dict) -> list[int]:
    """amd-smi indices of the GPUs ``executor`` exposes, matched by PCI BDF.

    rocminfo runs through ``executor`` under the visible-devices mask the framework
    applies (``ROCR_VISIBLE_DEVICES``), so it lists only the GPUs reserved for the test.
    The mask's index need not be amd-smi's, so each GPU is looked up in
    ``amd-smi list --json`` by the BDF of its KFD node.
    """
    library_path = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    rocminfo = shlex.quote(f"{rock_dir.rstrip('/')}/bin/rocminfo")
    result = executor.run(f"env LD_LIBRARY_PATH={library_path} {rocminfo}", timeout=300.0)
    output = (result.stdout or "") + (result.stderr or "")
    assert result.ok, f"rocminfo failed (exit={result.exit_code}):\n{output[-2500:]}"
    agents = rocminfo_gpu_agents(result.stdout or "")
    assert agents, f"rocminfo lists no GPU agent under the test's visible-devices mask:\n{output[-2500:]}"
    listed = gpu_records(json.loads(run_amd_smi(executor, amd_smi, ld_path, "list --json")))
    gpus = []
    for node, bdfid in agents:
        path = _KFD_NODE_PROPERTIES.format(node)
        props = executor.run(f"cat {path}", timeout=60.0)
        assert props.ok, f"cannot read {path} (exit={props.exit_code}):\n{props.stderr or ''}"
        gpus.append(match_smi_gpu(listed, kfd_bdf(props.stdout or "", bdfid), node))
    return sorted(gpus)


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
