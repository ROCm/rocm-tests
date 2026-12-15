# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Helpers shared by the amd-smi CLI subtests.

amd-smi runs on the target node as ``<rock_dir>/bin/amd-smi`` with the ``ld_path``
fixture's ``LD_LIBRARY_PATH``. A subtest judges amd-smi by what it prints, not by its
exit status. Text checks read stdout followed by stderr; JSON and CSV checks read
stdout only, because amd-smi prints notes such as a missing HSMP driver on stderr.

``SmiHost`` holds what the subtests size their checks by: the GPUs ``amd-smi list``
enumerates, the ones this test can use (``owned``), the physical GPUs (partition 0)
and the ASIC of the first GPU rocminfo shows. ``RvsWorkload`` loads one GPU with an
RVS GST sgemm while amd-smi commands run in the background.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import json
import re
import shlex
import time
from typing import Any

import yaml

_SECTION_RE = re.compile(r"^(?:([A-Z]+):\s*(\d+)|([A-Z]+)\s+(\d+):)\s*$")
_AGENT_RE = re.compile(r"^\s*Agent\s+\d+\s*$")
_BDF_TAIL_RE = re.compile(r"([0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f])$")


def smi_result(executor, amd_smi: str, ld_path: dict, args: str, timeout: float = 300.0):
    """``ExecutionResult`` of ``amd-smi <args>``."""
    library_path = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    return executor.run(f"env LD_LIBRARY_PATH={library_path} {amd_smi} {args}", timeout=timeout)


def merged(result) -> str:
    """stdout followed by stderr."""
    return (result.stdout or "") + (result.stderr or "")


def gpu_records(doc: Any) -> list[dict]:
    """GPU records of an amd-smi JSON document (newer amd-smi also has ``nic_data``)."""
    records = doc.get("gpu_data", []) if isinstance(doc, dict) else doc
    if not isinstance(records, list):
        return []
    return [record for record in records if isinstance(record, dict)]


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


def rocminfo_agents(output: str) -> list[dict[str, str]]:
    """Fields of each GPU agent in ``rocminfo`` output (first value of each key)."""
    agents: list[dict[str, str]] = []
    for line in output.splitlines():
        if _AGENT_RE.match(line):
            agents.append({})
        elif agents:
            key, sep, value = line.partition(":")
            if sep:
                agents[-1].setdefault(key.strip(), value.strip())
    return [agent for agent in agents if agent.get("Device Type") == "GPU"]


def _leading_int(value: str) -> int | None:
    match = re.match(r"\s*(\d+)", value or "")
    return int(match.group(1)) if match else None


def _bdf(bdfid: int) -> str:
    return f"{(bdfid >> 8) & 0xFF:02x}:{(bdfid >> 3) & 0x1F:02x}.{bdfid & 0x7:x}"


def owned_gpus(entries: list[dict], ngpus: int, agents: list[dict[str, str]]) -> list[int]:
    """amd-smi indices of the GPUs ROCr can use; every amd-smi GPU if none matches.

    amd-smi lists every GPU on the host while rocminfo sees only the visible ones.
    rocminfo's BDFID has no PCI domain, so GPUs match by bus:device.function, which
    takes every partition at that address.
    """
    all_gpus = list(range(ngpus))
    if not entries:
        return all_gpus
    bdfs = {_bdf(bdfid) for bdfid in (_leading_int(agent.get("BDFID", "")) for agent in agents) if bdfid is not None}
    owned = []
    for entry in entries:
        match = _BDF_TAIL_RE.search(str(entry.get("bdf", "")).strip().lower())
        if match and match.group(1) in bdfs:
            owned.append(int(entry["gpu"]))
    return owned or all_gpus


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", text)[:3])


@dataclasses.dataclass
class SmiHost:
    """amd-smi on the target node and the GPUs the subtests size their checks by."""

    executor: Any
    amd_smi: str
    rock_dir: str
    ld_path: dict
    entries: list[dict]
    ngpus: int
    owned: list[int]
    physical: list[int]
    agents: list[dict[str, str]]

    def result(self, args: str, timeout: float = 300.0):
        return smi_result(self.executor, self.amd_smi, self.ld_path, args, timeout)

    def text(self, args: str, timeout: float = 300.0) -> str:
        """stdout and stderr of ``amd-smi <args>``."""
        return merged(self.result(args, timeout))

    def stdout(self, args: str, timeout: float = 300.0) -> str:
        return self.result(args, timeout).stdout or ""

    @property
    def arch(self) -> str:
        """gfx name of the first GPU agent rocminfo shows."""
        return self.agents[0].get("Name", "") if self.agents else ""

    @functools.cached_property
    def names(self) -> str:
        """Marketing name of the first GPU agent and amd-smi's market name of GPU 0."""
        marketing = self.agents[0].get("Marketing Name", "") if self.agents else ""
        market = ""
        try:
            records = gpu_records(json.loads(self.stdout("static --asic --json -g 0")))
            market = str((records[0].get("asic") or {}).get("market_name", "")) if records else ""
        except ValueError:
            pass
        return f"{marketing}\n{market}"

    def is_product(self, product: str) -> bool:
        """``product`` (for example ``MI300X``) is the GPU's marketing or market name."""
        return re.search(rf"AMD\s*Instinct\s*{product}\b|\b{product}\b", self.names, re.IGNORECASE) is not None

    @property
    def isa(self) -> int:
        """The gfx number read as hex (gfx1100 is 0x1100), so ISA ranges compare in order."""
        try:
            return int(self.arch.removeprefix("gfx"), 16)
        except ValueError:
            return 0

    @property
    def navi(self) -> bool:
        return 0x1030 <= self.isa < 0x1199 or self.arch in ("gfx1200", "gfx1201")

    @property
    def mi300(self) -> bool:
        return self.arch == "gfx942"

    @property
    def mi350(self) -> bool:
        return self.arch == "gfx950"

    @functools.cached_property
    def mi300a(self) -> bool:
        if self.is_product("MI300A"):
            return True
        cpu = self.executor.run("grep -m1 'model name' /proc/cpuinfo", timeout=30.0).stdout or ""
        return "MI300A" in cpu.upper()

    @functools.cached_property
    def apu(self) -> bool:
        """An APU other than MI300A (for example Strix Halo): rocminfo shows APU memory for the GPU."""
        memory = self.agents[0].get("Memory Properties", "") if self.agents else ""
        return "APU" in memory and not self.mi300a

    @functools.cached_property
    def rocm_version(self) -> tuple[int, ...]:
        try:
            records = json.loads(self.stdout("version --json"))
            return _version(str(records[0].get("rocm_version", "")))
        except (ValueError, IndexError, AttributeError, KeyError):
            return ()

    def read_file(self, path: str, retries: int = 4, base_delay: float = 0.25) -> str:
        """Contents of ``path``, retried with backoff while it is empty (amd-smi may not have flushed)."""
        delay = base_delay
        for _ in range(retries):
            out = self.executor.run(f"cat {shlex.quote(path)}", timeout=60.0).stdout or ""
            if out:
                return out
            time.sleep(delay)
            delay *= 2
        return self.executor.run(f"cat {shlex.quote(path)}", timeout=60.0).stdout or ""

    def cat(self, path: str) -> str:
        return self.executor.run(f"cat {shlex.quote(path)}", timeout=60.0).stdout or ""


def smi_host(executor, amd_smi: str, rock_dir: str, ld_path: dict) -> SmiHost:
    """Enumerate the GPUs once for a subtest."""
    entries: list[dict] = []
    with contextlib.suppress(ValueError):
        listed = json.loads(smi_result(executor, amd_smi, ld_path, "list --json").stdout or "")
        entries = [entry for entry in gpu_records(listed) if "gpu" in entry]
    library_path = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    rocminfo = shlex.quote(f"{rock_dir.rstrip('/')}/bin/rocminfo")
    agents = rocminfo_agents(executor.run(f"env LD_LIBRARY_PATH={library_path} {rocminfo}", timeout=300.0).stdout or "")
    ngpus = len(entries) or len(agents)
    physical = [entry["gpu"] for entry in entries if "partition_id" in entry and entry["partition_id"] == 0]
    return SmiHost(
        executor, amd_smi, rock_dir, ld_path, entries, ngpus, owned_gpus(entries, ngpus, agents), physical, agents
    )


class RvsWorkload:
    """An RVS GST sgemm on one GPU while amd-smi commands write to files in the background.

    A snapshot capture starts RVS, waits up to 30 s for amd-smi to list a GPU process,
    starts the commands, gives them 5 s and stops them. Otherwise the commands start
    first and run until RVS finishes. A command with ``--file`` gets the output path
    appended; the others have stdout and stderr redirected to it.
    """

    _POLL_SECONDS = 30
    _POLL_CMD_TIMEOUT = 10.0

    def __init__(self, host: SmiHost, rvs: str, rvs_env: str, tmp_dir: str):
        self.host = host
        self.rvs = rvs
        self.rvs_env = rvs_env
        self.tmp_dir = tmp_dir
        self._runs = 0

    def _conf(self, gpu: int) -> dict | None:
        """GST action sized by the GPU's CUs, or None when rocminfo does not show the GPU."""
        entry = next((e for e in self.host.entries if int(e["gpu"]) == gpu), None)
        if entry is None:
            return None
        agent = next(
            (a for a in self.host.agents if _leading_int(a.get("Internal Node ID", "")) == entry.get("node_id")), None
        )
        cus = _leading_int((agent or {}).get("Compute Unit", ""))
        wave = _leading_int((agent or {}).get("Wavefront Size", ""))
        if not (cus and wave and entry.get("kfd_id") is not None):
            return None
        count = min(4, cus)
        size = cus * wave
        action = {
            "name": "gpu-workload",
            "device": entry["kfd_id"],
            "module": "gst",
            "parallel": True,
            "count": count,
            "duration": count * 2,
            "ramp_interval": count,
            "log_interval": count,
            "target_stress": 100,
            "max_violations": 1,
            "copy_matrix": False,
            "tolerance": 0.01,
            "matrix_size_a": size,
            "matrix_size_b": size,
            "matrix_size_c": size,
            "ops_type": "sgemm",
        }
        return {"actions": [action]}

    def _gpu_process_listed(self, poll_cmd: str, active) -> bool:
        deadline = time.monotonic() + self._POLL_SECONDS
        while True:
            try:
                result = self.host.result(poll_cmd, timeout=self._POLL_CMD_TIMEOUT)
            except TimeoutError:
                result = None
            if result is not None and result.exit_code == 0 and active(result.stdout or ""):
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(1.0)

    def capture(
        self, commands: list[str], gpu: int | None = None, snapshot: bool = True, poll_cmd: str = "process", active=None
    ) -> list[str] | None:
        """Output file of each amd-smi command run under load, or None when RVS cannot be set up."""
        gpu = self.host.owned[0] if gpu is None and self.host.owned else gpu
        conf = self._conf(gpu) if gpu is not None else None
        if conf is None:
            return None
        self._runs += 1
        run_dir = f"{self.tmp_dir}/run{self._runs}"
        conf_path = f"{run_dir}/gst.conf"
        conf_text = shlex.quote(yaml.safe_dump(conf))
        written = self.host.executor.run(
            f"mkdir -p {shlex.quote(run_dir)} && printf '%s' {conf_text} > {shlex.quote(conf_path)}",
            timeout=60.0,
        )
        if not written.ok:
            return None
        library_path = shlex.quote(self.host.ld_path["LD_LIBRARY_PATH"])
        paths, lines = [], []
        for index, command in enumerate(commands):
            path = f"{run_dir}/out{index}.txt"
            paths.append(path)
            smi = f"exec env LD_LIBRARY_PATH={library_path} {self.host.amd_smi} {command}"
            lines.append(
                f"{smi} {shlex.quote(path)} >/dev/null 2>&1"
                if "--file" in command
                else f"{smi} >{shlex.quote(path)} 2>&1"
            )
        rvs_cmd = f"env {self.rvs_env} {shlex.quote(self.rvs)} -c {shlex.quote(conf_path)} --json"
        background = []
        rvs = None
        try:
            if snapshot:
                rvs = self.host.executor.start_background(f"exec {rvs_cmd}", console_label="rvs")
                self._gpu_process_listed(poll_cmd, active or _gpu_process_row)
                background = [self.host.executor.start_background(line, console_label="amd-smi") for line in lines]
                time.sleep(5)
            else:
                background = [self.host.executor.start_background(line, console_label="amd-smi") for line in lines]
                self.host.executor.run(rvs_cmd, timeout=1800.0)
        finally:
            for handle in background:
                handle.stop(timeout=5.0)
            if rvs is not None:
                rvs.stop(timeout=10.0)
        return paths


def _gpu_process_row(output: str) -> bool:
    """A process on any GPU: the RVS name, a process table row, or a PID (name unreadable in a container)."""
    for line in output.splitlines():
        if re.search(r"\brvs\b", line, re.I) or re.match(r"^\s*\|?\s*\d+\s+\d+\s+\S+", line):
            return True
        if re.match(r"^\s*PID:\s*\d+", line):
            return True
    return False
