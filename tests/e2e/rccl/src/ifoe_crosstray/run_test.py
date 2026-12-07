#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Orchestrate and evaluate IFoE RCCL AllGather fabric validation scenarios.

This module runs AllGather benchmarks across IFoE fabric topologies,
validating bandwidth, efficiency, reliability counters, and event streams.

Ported from: Private source witheld.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from dataclasses import asdict, dataclass
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from typing import Any

TEST_NAME = "ifoe_crosstray_rccl_allgather_ifoe_subsystem"
SUBTEST_BY_MODE = {
    "performance": "ifoe_crosstray_rccl_allgather_ifoe_subsystem_mode_performance",
    "compare": "ifoe_crosstray_rccl_allgather_ifoe_subsystem_mode_crypto_toggle",
    "isolation": "ifoe_crosstray_rccl_allgather_ifoe_subsystem_mode_multiprocess",
    "event_stream": "ifoe_crosstray_rccl_allgather_ifoe_subsystem_mode_event_stream",
}
ERROR_COUNTER_MARKERS = (
    "error",
    "dropped",
    "uncorrectable",
    "uncorrected",
    "bad_fcs",
    "truncated",
    "jabber",
    "stomped",
    "poisoned",
    "miss_seq",
)
INFORMATIONAL_ERROR_LEAVES = {
    "crc_errors",
}
COUNTER_COMMANDS = {
    "health": ["show", "device", "health", "--anomalies", "--json"],
    "ifoe": ["show", "station", "statistics", "ifoe", "--json"],
    "fec": ["show", "port", "statistics", "fec", "--json"],
    "ifcp": ["show", "port", "statistics", "ifcp", "--json"],
    "mac": ["show", "port", "statistics", "mac", "--json"],
    "pfc": ["show", "port", "statistics", "pfc", "--json"],
}
ACTIVE_PORTS_PER_IFOE_DEVICE = 18
STATION_ADMIN_ENABLED = {"enabled", "enable", "active"}
STATION_OPER_UP = {"up", "active"}
IFOE_TRAFFIC_LEAVES = {
    "sdp_tx_pack_orig_data",
    "tx_request_pkt_count",
    "tx_response_pkt_count",
    "rx_request_pkt_count",
    "rx_response_pkt_count",
    "tx_encap_pkt_ingress",
    "rx_decap_pkt_egress_req",
    "rx_decap_pkt_egress_rsp",
}
IFCP_TRAFFIC_LEAVES = {"tx_count", "rx_count"}
MAC_TRAFFIC_LEAVES = {"tx_total_good_bytes", "rx_total_good_bytes"}
FAILOVER_LEAVES = {"streams_failover", "stream_remaps_total"}
HOST_FALLBACK_LEAVES = {
    "nonifoe_q_tx_total_bytes",
    "nonifoe_q_tx_total_packets",
    "nonifoe_q_rx_total_bytes",
    "nonifoe_q_rx_total_packets",
}
CRITICAL_EVENT_TYPES = {
    "station-down",
    "port-down",
    "link-down",
    "degrade",
    "degraded",
    "fault",
    "config-phase",
}
LINK_CHANGE_DOWN_STATES = {
    "down",
    "oper_down",
    "link_down",
    "faulted",
    "fault",
    "disabled",
}


@dataclass(frozen=True)
class Scenario:
    """Describe one MPI collective process and its acceptance thresholds."""

    name: str
    group: str
    collective: str
    expected_xrsec: str
    minimum_bus_bandwidth_gbs: float
    minimum_efficiency_percent: float


@dataclass
class ProcessResult:
    """Record one benchmark process outcome and its evidence paths."""

    name: str
    command: list[str]
    return_code: int
    result_file: str
    log_file: str
    passed: bool
    result: dict[str, Any]


def prepare_output_dir(path: Path) -> Path:
    """Create the evidence directory after removing leftover files from a prior run."""

    expanded = path.expanduser()
    if expanded.exists() and expanded.is_symlink():
        raise ValueError(f"refusing to clear symlinked output directory {expanded}")
    target = expanded.resolve()
    cwd = Path.cwd().resolve()
    if target == Path("/") or target == cwd or target in cwd.parents:
        raise ValueError(f"refusing to clear output directory {target}")
    if target.exists():
        if target.is_symlink() or not target.is_dir():
            raise ValueError(f"output path is not a directory: {target}")
        for child in target.iterdir():
            if child.is_symlink() or child.is_file():
                child.unlink()
            elif child.is_dir():
                shutil.rmtree(child)
    target.mkdir(parents=True, exist_ok=True)
    return target


def atomic_json(path: Path, document: Any) -> None:
    """Write a JSON document atomically to avoid incomplete evidence files."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def subtest_name(mode: str) -> str:
    """Return the stable report identity for one runner mode."""

    if mode not in SUBTEST_BY_MODE:
        raise ValueError(f"unknown mode '{mode}'")
    return SUBTEST_BY_MODE[mode]


def _log_error_excerpt(log_file: str | Path, limit: int = 3) -> list[str]:
    """Return the last captured error-like lines from a child log."""

    path = Path(log_file)
    if not path.is_file():
        return []
    text = path.read_bytes()[-8192:].decode("utf-8", errors="replace").replace("\x00", "")
    skip = ("failed opening debug file", "help message help-common-ofi")
    markers = (
        "error",
        "fail",
        "abort",
        "invalid",
        "nccl warn",
        "bootstrap",
        "hip",
        "segfault",
        "signal",
    )
    captured: list[str] = []
    for line in text.splitlines():
        stripped = " ".join(line.split())
        if not stripped:
            continue
        low = stripped.lower()
        if any(token in low for token in skip):
            continue
        if any(token in low for token in markers):
            captured.append(stripped[:240])
    return captured[-limit:]


def _process_failure_detail(process: dict[str, Any]) -> str:
    """Describe one failed benchmark process from its result and log."""

    parts: list[str] = []
    result = process.get("result") or {}
    if isinstance(result, dict):
        for key in ("error", "result_error", "message"):
            if result.get(key):
                parts.append(str(result[key]))
                break
        failed_sizes = [
            str(item.get("bytes"))
            for item in result.get("measurements") or []
            if isinstance(item, dict) and item.get("passed") is False
        ]
        if failed_sizes:
            parts.append(f"failed sizes {', '.join(failed_sizes)}")
    parts.extend(_log_error_excerpt(str(process.get("log_file") or "")))
    return "; ".join(parts) if parts else "no error captured in result or log"


def failure_reasons(document: dict[str, Any], limit: int = 8) -> list[str]:
    """Collect human-readable FAIL reasons from a published summary."""

    if document.get("passed"):
        return []
    reasons: list[str] = []
    if document.get("error"):
        reasons.append(str(document["error"]))
    for process in document.get("processes") or []:
        if not isinstance(process, dict) or process.get("passed"):
            continue
        name = process.get("name", "process")
        return_code = process.get("return_code")
        reasons.append(
            f"process {name} failed (return_code={return_code}): "
            f"{_process_failure_detail(process)}"
        )
    error_deltas = document.get("ifoe_error_deltas") or {}
    if error_deltas:
        by_leaf: dict[str, int] = {}
        for key in error_deltas:
            leaf = str(key).rsplit(".", 1)[-1]
            by_leaf[leaf] = by_leaf.get(leaf, 0) + 1
        leaf_text = ", ".join(f"{count} x {leaf}" for leaf, count in by_leaf.items())
        reasons.append(
            f"IFoE reliability-error counters increased: {leaf_text} "
            "(full paths in summary.json)"
        )
    collection_errors = document.get("counter_collection_errors") or []
    if collection_errors:
        reasons.append("counter collection failed: " + ", ".join(map(str, collection_errors[:8])))
    events = document.get("ifoe_critical_events") or []
    if events:
        sample_events = []
        for event in events[:3]:
            if isinstance(event, dict):
                sample_events.append(
                    str(event.get("event") or event.get("type") or event.get("name") or event)
                )
            else:
                sample_events.append(str(event))
        message = f"critical IFoE events captured ({len(events)}): " + ", ".join(sample_events)
        if len(events) > 3:
            message += f"; ... and {len(events) - 3} more"
        reasons.append(message)
    health = document.get("ifoe_health_delta")
    if isinstance(health, dict) and health.get("passed") is False:
        dropped = len(health.get("dropped_active_ports") or [])
        faults = len(health.get("new_active_faults") or [])
        preflight = health.get("preflight_errors") or []
        details = [f"dropped_active_ports={dropped}", f"new_active_faults={faults}"]
        if preflight:
            details.append("preflight: " + "; ".join(map(str, preflight[:3])))
        reasons.append("IFoE health delta failed: " + ", ".join(details))
    datapath = document.get("ifoe_datapath")
    if isinstance(datapath, dict) and datapath.get("passed") is False:
        parts = [
            f"IFoE traffic delta={datapath.get('ifoe_traffic_delta', 0)}",
            f"IFCP traffic delta={datapath.get('ifcp_traffic_delta', 0)}",
        ]
        if datapath.get("require_traffic"):
            if int(datapath.get("ifoe_traffic_delta") or 0) <= 0:
                parts.append("required IFoE traffic > 0")
            if datapath.get("require_ifcp_traffic") and int(
                datapath.get("ifcp_traffic_delta") or 0
            ) <= 0:
                parts.append("required IFCP traffic > 0 on 2x1P4G")
        for label, key in (
            ("failover", "failover_counter_delta"),
            ("secondary path", "secondary_path_delta"),
            ("non-IFoE queue", "nonifoe_queue_delta"),
        ):
            value = int(datapath.get(key) or 0)
            if value:
                parts.append(f"{label} delta={value} (required 0)")
        reasons.append("IFoE datapath gate failed: " + "; ".join(parts))
    for item in document.get("comparisons") or []:
        if isinstance(item, dict) and item.get("passed") is False:
            reasons.append(
                "XRSEC OFF vs ON failed at "
                f"{item.get('bytes')} bytes: improvement="
                f"{item.get('off_improvement_percent')} "
                "(must be greater than 5%)"
            )
    shown = reasons[:limit]
    extra = len(reasons) - len(shown)
    if extra:
        shown.append(f"... and {extra} more; see summary.json")
    if not shown:
        shown.append("no captured failure detail; see summary.json")
    return shown


def _bytes_label(raw: Any) -> str:
    """Render a byte count as GiB when it is an exact power-of-two gigabyte."""

    try:
        value = int(raw)
    except (TypeError, ValueError):
        return str(raw)
    if value >= 1 << 30 and value % (1 << 30) == 0:
        return f"{value // (1 << 30)} GiB"
    if value >= 1 << 20 and value % (1 << 20) == 0:
        return f"{value // (1 << 20)} MiB"
    return str(value)


def format_openmpi_command(command: list[str] | None) -> str:
    """Render an argv OpenMPI launch line for operator logs."""

    if not command:
        return ""
    return " ".join(shlex.quote(str(part)) for part in command)


def _emit(text: str) -> None:
    """Print operator-facing status without buffering."""

    print(text, flush=True)


def format_gpu_mapping(topology: dict[str, Any]) -> list[str]:
    """Describe hosts, GPU ordinals, and MPI ranks from the topology contract."""

    nodes = topology.get("nodes") or []
    lines = [
        f"  topology     {topology.get('topology')}",
        f"  gpu_count    {topology.get('gpu_count')}",
        f"  hosts        {len(nodes)}",
        f"  mpi_host_spec {topology.get('mpi_host_spec')}",
    ]
    for node in nodes:
        lines.append(
            "  rank_map     "
            f"host={node.get('host')} tray={node.get('tray_id')} "
            f"ranks={node.get('rank_count')} gpu_ids={node.get('gpu_ids')}"
        )
    groups = topology.get("groups") or {}
    for name in ("tray1", "all", "tray2"):
        placements = groups.get(name)
        if not isinstance(placements, list) or not placements:
            continue
        ranks = len(placements)
        hosts = sorted({str(item.get("host")) for item in placements})
        lines.append(f"  group {name:5} ranks={ranks} hosts={','.join(hosts)}")
    return lines


def format_run_banner(
    *,
    mode: str,
    topology: dict[str, Any] | None = None,
    expected_xrsec: str | None = None,
    theoretical_bw: float | None = None,
    network_interface: str | None = None,
    isolation_efficiency: float | None = None,
) -> str:
    """Return the start-of-run identity block (mapping, sizes, fabric)."""

    lines = [
        "======== RUN ========",
        f"test         {TEST_NAME}",
        f"subtest      {subtest_name(mode)}",
        f"mode         {mode}",
    ]
    if topology:
        lines.extend(format_gpu_mapping(topology))
        fabric = topology.get("fabric") or {}
        ifoe = topology.get("ifoe") or {}
        network = topology.get("network") or {}
        lines.extend(
            [
                f"  fabric      switch={fabric.get('switch')} port_mode={fabric.get('port_mode')}",
                f"  xrsec       expected={expected_xrsec} topology={ifoe.get('xrsec')}",
                f"  bootstrap   {network_interface or network.get('interface') or 'unset'}",
                "  messages    min=1G max=16G factor=2 warmups=2 iterations=5",
            ]
        )
        if theoretical_bw is not None:
            min_bw = 0.0 if topology.get("topology") == "1P1G" else 80.0
            min_eff = 0.0 if topology.get("topology") == "1P1G" else 80.0
            lines.append(
                f"  gates       busBW>={min_bw:g} GB/s  efficiency>={min_eff:g}%  "
                f"theoretical={theoretical_bw:g} GB/s"
            )
        if mode == "isolation" and isolation_efficiency is not None:
            lines.append(
                f"  isolation   concurrent AllGather A/B/C  "
                f"efficiency>={isolation_efficiency:g}%"
            )
    lines.append("========")
    return "\n".join(lines)


def format_process_report(processes: list[Any]) -> str:
    """Return expected-vs-actual bandwidth rows for every benchmark process."""

    rows: list[str] = ["======== MEASUREMENTS ========"]
    for process in processes:
        payload = process if isinstance(process, dict) else asdict(process)
        result = payload.get("result") or {}
        world = result.get("world_size", "?")
        collective = result.get("collective", payload.get("name"))
        measurements = result.get("measurements") or []
        rows.append(
            f"process {payload.get('name')}  collective={collective}  "
            f"ranks={world}  return_code={payload.get('return_code')}  "
            f"{'PASS' if payload.get('passed') else 'FAIL'}"
        )
        command = payload.get("command") or []
        if command:
            rows.append(f"  openmpi     {format_openmpi_command(command)}")
        if not measurements:
            rows.append("  (no size measurements captured)")
            continue
        min_bw = 80.0
        min_eff = 80.0
        command = payload.get("command") or []
        if "--min-bus-bw" in command:
            min_bw = float(command[command.index("--min-bus-bw") + 1])
        if "--min-efficiency" in command:
            min_eff = float(command[command.index("--min-efficiency") + 1])
        if result.get("topology") == "1P1G":
            min_bw = 0.0
            min_eff = 0.0
        rows.append(
            f"  {'size':>8}  {'busBW GB/s':>12}  {'min busBW':>10}  "
            f"{'eff %':>8}  {'min eff':>8}  {'mismatch':>8}  result"
        )
        for item in measurements:
            if not isinstance(item, dict):
                continue
            bus = float(item.get("bus_bandwidth_GBs") or 0.0)
            eff = float(item.get("efficiency_percent") or 0.0)
            verdict = "PASS" if item.get("passed") else "FAIL"
            rows.append(
                f"  {_bytes_label(item.get('bytes')):>8}  {bus:12.3f}  {min_bw:10.1f}  "
                f"{eff:8.1f}  {min_eff:8.1f}  {int(item.get('mismatches') or 0):8d}  {verdict}"
            )
    rows.append("========")
    return "\n".join(rows)


def format_compare_report(document: dict[str, Any]) -> str:
    """Return XRSEC OFF vs ON expected-vs-actual rows."""

    minimum = float(document.get("minimum_off_improvement_percent") or 5.0)
    lines = [
        "======== COMPARE ========",
        "compared     XRSEC OFF busBW vs matching XRSEC ON busBW",
        f"expected     OFF improvement > {minimum:g}% at every size",
        f"  {'size':>8}  {'ON GB/s':>12}  {'OFF GB/s':>12}  {'delta %':>10}  "
        f"{'need >':>8}  result",
    ]
    for item in document.get("comparisons") or []:
        if not isinstance(item, dict):
            continue
        on_bw = item.get("on_bus_bandwidth_GBs")
        off_bw = item.get("off_bus_bandwidth_GBs")
        delta = item.get("off_improvement_percent")
        on_text = f"{float(on_bw):12.3f}" if on_bw is not None else f"{'missing':>12}"
        off_text = f"{float(off_bw):12.3f}" if off_bw is not None else f"{'missing':>12}"
        delta_text = (
            f"{float(delta):10.3f}" if isinstance(delta, (int, float)) else f"{'n/a':>10}"
        )
        lines.append(
            f"  {_bytes_label(item.get('bytes')):>8}  {on_text}  {off_text}  "
            f"{delta_text}  {minimum:8.1f}  {'PASS' if item.get('passed') else 'FAIL'}"
        )
    lines.append("========")
    return "\n".join(lines)


def format_gate_report(document: dict[str, Any]) -> str:
    """Return IFoE health, datapath, and event gate expected-vs-actual lines."""

    if document.get("mode") == "compare":
        return ""
    health = document.get("ifoe_health_delta") or {}
    datapath = document.get("ifoe_datapath") or {}
    lines = ["======== IFOE GATES ========"]
    if health:
        dropped = len(health.get("dropped_active_ports") or [])
        faults = len(health.get("new_active_faults") or [])
        lines.append(
            "health       expected=no active-link drop  "
            f"actual dropped={dropped} new_faults={faults}  "
            f"{'PASS' if health.get('passed') else 'FAIL'}"
        )
    if datapath:
        require_ifoe = bool(datapath.get("require_traffic"))
        require_ifcp = bool(datapath.get("require_ifcp_traffic"))
        ifoe_delta = int(datapath.get("ifoe_traffic_delta") or 0)
        ifcp_delta = int(datapath.get("ifcp_traffic_delta") or 0)
        ifoe_need = ">0" if require_ifoe else "n/a"
        ifcp_need = ">0 (2x1P4G)" if require_ifcp else "n/a (1P4G/1P1G)"
        lines.append(f"ifoe traffic expected={ifoe_need}  actual={ifoe_delta}")
        lines.append(f"ifcp traffic expected={ifcp_need}  actual={ifcp_delta}")
        lines.append(
            "path         expected failover=0 secondary=0 non-IFoE=0  "
            f"actual failover={int(datapath.get('failover_counter_delta') or 0)} "
            f"secondary={int(datapath.get('secondary_path_delta') or 0)} "
            f"nonifoe={int(datapath.get('nonifoe_queue_delta') or 0)}  "
            f"{'PASS' if datapath.get('passed') else 'FAIL'}"
        )
    errors = document.get("ifoe_error_deltas") or {}
    informational = document.get("ifoe_informational_deltas") or {}
    lines.append(
        f"mac/fec err  expected=0 increasing counters  actual={len(errors)}"
    )
    if informational:
        lines.append(
            f"crc_errors   informational (not gated)  {len(informational)} counters"
        )
    events = document.get("ifoe_critical_events") or []
    if document.get("mode") == "event_stream":
        lines.append(f"events       expected=0 critical  actual={len(events)}")
    lines.append("========")
    return "\n".join(lines)


def publish_summary(path: Path, document: dict[str, Any], passed: bool) -> None:
    """Write summary.json and print the subtest verdict plus captured FAIL reasons."""

    if not passed:
        document = {**document, "failure_reasons": document.get("failure_reasons") or failure_reasons(document)}
    atomic_json(path, document)
    print(f"SUBTEST {document['subtest']}: {'PASS' if passed else 'FAIL'}", flush=True)
    if not passed:
        for reason in document.get("failure_reasons") or failure_reasons(document):
            print(f"ERROR: {reason}", file=sys.stderr, flush=True)


def load_topology(path: Path) -> dict[str, Any]:
    """Load and enforce the topology fields required by this test."""

    with path.open(encoding="utf-8") as stream:
        topology = json.load(stream)
    if topology.get("schema_version") != "2.0":
        raise ValueError("topology schema_version must be 2.0")
    if topology.get("topology") not in {"1P1G", "1P4G", "2x1P4G"}:
        raise ValueError("unsupported topology")
    fabric = topology.get("fabric", {})
    if fabric.get("switch") != "TH6" or fabric.get("port_mode") != "2x400GE":
        raise ValueError("this test requires TH6 with 2x400GE port mode")
    if not isinstance(topology.get("groups"), dict):
        raise ValueError("topology groups are required")
    return topology


def select_network_interface(
    topology: dict[str, Any], cli_interface: str | None
) -> str | None:
    """Prefer the CLI NIC, otherwise the topology default-route interface."""

    if cli_interface:
        return cli_interface
    network = topology.get("network")
    if not isinstance(network, dict):
        return None
    shared = network.get("interface")
    if shared:
        return str(shared)
    by_host = network.get("by_host") or {}
    unique = [name for name in dict.fromkeys(by_host.values()) if name]
    if len(unique) == 1:
        return str(unique[0])
    if len(unique) > 1:
        detail = ", ".join(f"{host}={name}" for host, name in by_host.items())
        raise ValueError(
            "topology hosts have different bootstrap interfaces "
            f"({detail}); pass --network-interface"
        )
    return None


def validate_xrsec(topology: dict[str, Any], expected: str) -> None:
    """Reject mixed, unknown, or mismatched XRSEC state before traffic starts."""

    actual = topology.get("ifoe", {}).get("xrsec", "unknown")
    if expected not in {"on", "off"}:
        raise ValueError("expected XRSEC state must be on or off")
    if actual != expected:
        raise ValueError(f"XRSEC mismatch: expected {expected}, topology reports {actual}")


def _short_host(host: str) -> str:
    """Return a host name without its DNS suffix."""

    return host.split(".", 1)[0]


def _is_local_host(host: str) -> bool:
    """Return whether a topology host identifies the current machine."""

    local_names = {
        socket.gethostname(),
        socket.getfqdn(),
        _short_host(socket.gethostname()),
    }
    return host in local_names or _short_host(host) in local_names


def _run_json(command: list[str], timeout: int = 30) -> dict[str, Any]:
    """Execute a trusted argument vector and decode its JSON output.

    afmctl exits non-zero when a device reports unequipped ports while still
    emitting the counters for the equipped ones, so a parseable document is
    kept as evidence and only an unreadable payload is a collection failure.
    """

    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError:
        detail = completed.stderr.strip() or completed.stdout.strip() or "no output"
        raise ValueError(f"{command[0]} exited {completed.returncode}: {detail}") from None
    if not isinstance(payload, dict):
        raise ValueError(f"{command[0]} returned a non-object JSON payload")
    if completed.returncode != 0:
        payload = {**payload, "partial_collection_exit_code": completed.returncode}
    return payload


def capture_counters(
    topology: dict[str, Any], output: Path, phase: str
) -> dict[str, Any]:
    """Capture local or SSH-based afmctl evidence for every topology host."""

    hosts = list(dict.fromkeys(node["host"] for node in topology["nodes"]))
    snapshot: dict[str, Any] = {"phase": phase, "hosts": {}}
    for host in hosts:
        host_data: dict[str, Any] = {}
        for label, arguments in COUNTER_COMMANDS.items():
            command = ["sudo", "-n", "afmctl", *arguments]
            if not _is_local_host(host):
                command = ["ssh", "-o", "BatchMode=yes", host, *command]
            try:
                host_data[label] = _run_json(command)
            except (OSError, subprocess.SubprocessError, json.JSONDecodeError, ValueError) as exc:
                host_data[label] = {"collection_error": str(exc)}
        snapshot["hosts"][host] = host_data
    atomic_json(output, snapshot)
    return snapshot


def _flatten_numeric(value: Any, prefix: str = "") -> dict[str, int]:
    """Flatten integer-like JSON leaves into path-keyed counter values."""

    flattened: dict[str, int] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(_flatten_numeric(item, child))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            flattened.update(_flatten_numeric(item, f"{prefix}[{index}]"))
    elif isinstance(value, (int, str)):
        try:
            flattened[prefix] = int(value)
        except (TypeError, ValueError):
            pass
    return flattened


def classify_reliability_deltas(
    before: dict[str, Any], after: dict[str, Any]
) -> tuple[dict[str, int], dict[str, int]]:
    """Split positive reliability deltas into gated errors and informational telemetry."""

    old = _flatten_numeric(before)
    new = _flatten_numeric(after)
    gated: dict[str, int] = {}
    informational: dict[str, int] = {}
    for path, current in new.items():
        leaf = path.rsplit(".", 1)[-1].lower()
        delta = current - old.get(path, current)
        if delta <= 0:
            continue
        if leaf in INFORMATIONAL_ERROR_LEAVES:
            informational[path] = delta
            continue
        if any(marker in leaf for marker in ERROR_COUNTER_MARKERS):
            gated[path] = delta
    return gated, informational


def counter_error_deltas(
    before: dict[str, Any], after: dict[str, Any]
) -> dict[str, int]:
    """Return positive deltas for reliability counters that fail the run."""

    gated, _informational = classify_reliability_deltas(before, after)
    return gated


def _is_true(value: Any) -> bool:
    """Parse afmctl JSON string booleans."""

    return str(value).strip().lower() in {"true", "1", "yes"}


def extract_health_ports(snapshot: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Index health ports as host|bdf|station|port records."""

    ports: dict[str, dict[str, Any]] = {}
    for host, host_data in snapshot.get("hosts", {}).items():
        if not isinstance(host_data, dict):
            continue
        health = host_data.get("health")
        if not isinstance(health, dict) or "collection_error" in health:
            continue
        for device in health.get("device") or []:
            if not isinstance(device, dict):
                continue
            bdf = str(device.get("bdf") or "unknown")
            for station in device.get("stations") or []:
                if not isinstance(station, dict):
                    continue
                station_id = str(station.get("station_id"))
                oper_state = str(station.get("oper_state") or "").lower()
                admin_state = str(station.get("admin_state") or "").lower()
                for port in station.get("ports") or []:
                    if not isinstance(port, dict):
                        continue
                    port_id = str(port.get("port_id"))
                    key = f"{host}|{bdf}|st{station_id}|p{port_id}"
                    speed = port.get("speed") or port.get("speed_gbps") or station.get("bandwidth_gbps")
                    ports[key] = {
                        "host": host,
                        "bdf": bdf,
                        "station_id": station_id,
                        "port_id": port_id,
                        "link_up": _is_true(port.get("link_up")),
                        "fault": _is_true(port.get("fault")),
                        "healthy": _is_true(port.get("healthy")),
                        "link_faults": str(port.get("link_faults") or ""),
                        "admin_state": admin_state,
                        "oper_state": oper_state,
                        "speed": str(speed) if speed is not None else "",
                    }
    return ports


def iter_health_devices(snapshot: dict[str, Any]) -> list[tuple[str, str]]:
    """List every IFoE device in the health payload, including empty inventories."""

    devices: list[tuple[str, str]] = []
    for host, host_data in snapshot.get("hosts", {}).items():
        if not isinstance(host_data, dict):
            continue
        health = host_data.get("health")
        if not isinstance(health, dict) or "collection_error" in health:
            continue
        raw = health.get("device")
        if not isinstance(raw, list) or not raw:
            devices.append((host, ""))
            continue
        for index, device in enumerate(raw):
            if not isinstance(device, dict):
                devices.append((host, f"malformed-{index}"))
                continue
            bdf = str(device.get("bdf") or "").strip() or f"missing-bdf-{index}"
            devices.append((host, bdf))
    return devices


def preflight_active_links(
    snapshot: dict[str, Any], minimum_up_per_device: int = ACTIVE_PORTS_PER_IFOE_DEVICE
) -> list[str]:
    """Require each IFoE device to have the expected number of active links before RCCL."""

    devices = iter_health_devices(snapshot)
    if not devices:
        return ["IFoE health snapshot contains no devices"]
    ports = extract_health_ports(snapshot)
    per_device: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in ports.values():
        per_device.setdefault((record["host"], record["bdf"]), []).append(record)
    errors: list[str] = []
    seen: set[tuple[str, str]] = set()
    for host, bdf in devices:
        key = (host, bdf)
        if key in seen:
            continue
        seen.add(key)
        records = per_device.get(key, [])
        if not records:
            errors.append(
                f"{host}:{bdf or 'unknown'} has no extracted port inventory"
            )
            continue
        up = [item for item in records if item["link_up"]]
        if len(up) < minimum_up_per_device:
            errors.append(
                f"{host}:{bdf} has {len(up)} up ports before RCCL; "
                f"expected at least {minimum_up_per_device} active links"
            )
        flagged_admin: set[str] = set()
        flagged_oper: set[str] = set()
        for item in up:
            station = f"{host}:{bdf} st{item['station_id']}"
            if item["admin_state"] not in STATION_ADMIN_ENABLED and station not in flagged_admin:
                flagged_admin.add(station)
                errors.append(
                    f"{station} admin_state={item['admin_state'] or 'missing'} "
                    "(expected enabled/active)"
                )
            if item["oper_state"] not in STATION_OPER_UP and station not in flagged_oper:
                flagged_oper.add(station)
                errors.append(
                    f"{station} oper_state={item['oper_state'] or 'missing'} "
                    "(expected up/active)"
                )
            speed = item["speed"]
            if speed and "400" not in speed and speed not in {"800", "800.0"}:
                errors.append(
                    f"{host}:{bdf} st{item['station_id']} p{item['port_id']} "
                    f"speed {speed} is not 400G/2x400GE"
                )
    return errors


def evaluate_health_delta(
    before: dict[str, Any],
    after: dict[str, Any],
    minimum_up_per_device: int = ACTIVE_PORTS_PER_IFOE_DEVICE,
) -> dict[str, Any]:
    """Ignore baseline no-phy-link ports; fail only newly degraded active links."""

    before_ports = extract_health_ports(before)
    after_ports = extract_health_ports(after)
    baseline_up = {key: record for key, record in before_ports.items() if record["link_up"]}
    baseline_down = {key: record for key, record in before_ports.items() if not record["link_up"]}
    dropped_active: list[dict[str, Any]] = []
    new_faults: list[dict[str, Any]] = []
    for key, record in baseline_up.items():
        current = after_ports.get(key)
        if current is None:
            dropped_active.append({**record, "reason": "missing_from_post_snapshot"})
            continue
        if not current["link_up"]:
            dropped_active.append({**current, "reason": "active_port_dropped"})
            continue
        if current["admin_state"] not in STATION_ADMIN_ENABLED or current["oper_state"] not in STATION_OPER_UP:
            dropped_active.append({**current, "reason": "station_admin_or_oper_lost"})
            continue
        before_faults = record["link_faults"]
        after_faults = current["link_faults"]
        if after_faults and after_faults != before_faults:
            new_faults.append(
                {**current, "reason": "new_link_faults", "baseline_link_faults": before_faults}
            )
        if current["fault"] and not record["fault"]:
            new_faults.append({**current, "reason": "new_fault_flag"})
    preflight_errors = preflight_active_links(before, minimum_up_per_device)
    passed = not preflight_errors and not dropped_active and not new_faults
    return {
        "minimum_up_ports_per_ifoe_device": minimum_up_per_device,
        "baseline_up_ports": len(baseline_up),
        "baseline_down_ports_ignored": len(baseline_down),
        "preflight_errors": preflight_errors,
        "dropped_active_ports": dropped_active,
        "new_active_faults": new_faults,
        "passed": passed,
    }


def _leaf_name(path: str) -> str:
    """Return the final JSON path component without list indices."""

    return path.rsplit(".", 1)[-1].split("[", 1)[0].lower()


def _sum_matching_deltas(
    before: dict[str, Any], after: dict[str, Any], matcher
) -> tuple[int, dict[str, int]]:
    """Sum positive numeric deltas whose leaf names match the predicate."""

    old = _flatten_numeric(before)
    new = _flatten_numeric(after)
    hits: dict[str, int] = {}
    total = 0
    for path, current in new.items():
        if not matcher(path, _leaf_name(path)):
            continue
        delta = current - old.get(path, current)
        if delta > 0:
            hits[path] = delta
            total += delta
    return total, hits


def evaluate_datapath_invariance(
    before: dict[str, Any],
    after: dict[str, Any],
    *,
    require_traffic: bool,
    require_ifcp_traffic: bool = False,
) -> dict[str, Any]:
    """Prove RCCL used IFoE and stayed on the primary path."""

    def ifoe_traffic(_path: str, leaf: str) -> bool:
        if "nport_2" in _path or "nport_3" in _path:
            return False
        return leaf in IFOE_TRAFFIC_LEAVES or "payl_len" in leaf

    def ifcp_traffic(_path: str, leaf: str) -> bool:
        return ".ifcp." in _path and leaf in IFCP_TRAFFIC_LEAVES

    def mac_traffic(_path: str, leaf: str) -> bool:
        return ".mac." in _path and leaf in MAC_TRAFFIC_LEAVES

    def failover(_path: str, leaf: str) -> bool:
        return leaf in FAILOVER_LEAVES or leaf.startswith("stream_remaps_nport_")

    def secondary(_path: str, leaf: str) -> bool:
        if "nport_2" not in _path and "nport_3" not in _path:
            return False
        return any(token in leaf for token in ("pkt", "payl", "count"))

    def host_fallback(_path: str, leaf: str) -> bool:
        return leaf in HOST_FALLBACK_LEAVES

    ifoe_total, ifoe_hits = _sum_matching_deltas(before, after, ifoe_traffic)
    ifcp_total, ifcp_hits = _sum_matching_deltas(before, after, ifcp_traffic)
    mac_total, mac_hits = _sum_matching_deltas(before, after, mac_traffic)
    failover_total, failover_hits = _sum_matching_deltas(before, after, failover)
    secondary_total, secondary_hits = _sum_matching_deltas(before, after, secondary)
    fallback_total, fallback_hits = _sum_matching_deltas(before, after, host_fallback)
    traffic_ok = True
    if require_traffic:
        traffic_ok = ifoe_total > 0
        if require_ifcp_traffic:
            traffic_ok = traffic_ok and ifcp_total > 0
    path_ok = failover_total == 0 and secondary_total == 0 and fallback_total == 0
    return {
        "require_traffic": require_traffic,
        "require_ifcp_traffic": require_ifcp_traffic,
        "ifoe_traffic_delta": ifoe_total,
        "ifcp_traffic_delta": ifcp_total,
        "mac_good_byte_delta": mac_total,
        "failover_counter_delta": failover_total,
        "secondary_path_delta": secondary_total,
        "nonifoe_queue_delta": fallback_total,
        "ifoe_traffic_hits": ifoe_hits,
        "ifcp_traffic_hits": ifcp_hits,
        "mac_traffic_hits": mac_hits,
        "failover_hits": failover_hits,
        "secondary_path_hits": secondary_hits,
        "nonifoe_queue_hits": fallback_hits,
        "passed": traffic_ok and path_ok,
    }


def _event_field(event: dict[str, Any], keys: tuple[str, ...]) -> str:
    """Return the first present string field from a monitor record."""

    for key in keys:
        if key in event and event[key] is not None:
            return str(event[key]).strip().lower()
    return ""


def event_is_critical(event: Any) -> bool:
    """Return whether a typed monitor record indicates fabric instability."""

    if not isinstance(event, dict):
        return str(event).strip().lower() in CRITICAL_EVENT_TYPES
    if set(event) == {"raw"}:
        return str(event.get("raw") or "").strip().lower() in CRITICAL_EVENT_TYPES
    name = _event_field(event, ("event", "type", "name", "event_type"))
    if name in {"ping-complete", "ping_complete"}:
        return False
    if name in CRITICAL_EVENT_TYPES:
        return True
    if name == "link-change":
        oper = _event_field(event, ("oper_state", "operational_state", "link_state", "state"))
        return oper in LINK_CHANGE_DOWN_STATES
    return False


def load_event_records(path: Path) -> list[Any]:
    """Parse JSONL monitor output. An empty file means no events were emitted."""

    if not path.is_file() or path.stat().st_size == 0:
        return []
    records: list[Any] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            records.append(json.loads(stripped))
        except json.JSONDecodeError:
            records.append({"raw": stripped})
    return records


def classify_event_stream(records: Iterable[Any]) -> list[Any]:
    """Return the subset of monitor records that fail the event-stream gate."""

    return [event for event in records if event_is_critical(event)]


class EventStreamMonitor:
    """Run afmctl event monitoring around an RCCL workload on every topology host."""

    def __init__(self, topology: dict[str, Any], output_dir: Path) -> None:
        self.hosts = list(dict.fromkeys(node["host"] for node in topology["nodes"]))
        self.output_dir = output_dir
        self.sessions: list[dict[str, Any]] = []

    def start(self) -> None:
        """Start one `afmctl monitor events --all` process per topology host."""

        token = f"{TEST_NAME}_{os.getpid()}"
        for host in self.hosts:
            local_path = self.output_dir / f"ifoe_events_{_short_host(host)}.jsonl"
            remote_path = f"/tmp/ifoe_events_{token}_{_short_host(host)}.jsonl"
            if _is_local_host(host):
                command = [
                    "sudo",
                    "-n",
                    "afmctl",
                    "monitor",
                    "events",
                    "--all",
                    "--duration",
                    "0",
                    "-o",
                    str(local_path),
                ]
                process = subprocess.Popen(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                )
                self.sessions.append(
                    {
                        "host": host,
                        "local_path": local_path,
                        "remote_path": None,
                        "process": process,
                        "pid": process.pid,
                    }
                )
            else:
                quoted = shlex.quote(remote_path)
                remote_script = (
                    "sudo -n bash -c "
                    f"'afmctl monitor events --all --duration 0 -o {quoted} "
                    ">/dev/null 2>&1 & echo $!; wait'"
                )
                process = subprocess.Popen(
                    [
                        "ssh",
                        "-o",
                        "BatchMode=yes",
                        host,
                        remote_script,
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                )
                remote_pid = None
                start_error = None
                try:
                    stdout = process.stdout
                    if stdout is None:
                        raise ValueError("ssh stdout is unavailable")
                    line = stdout.readline()
                    remote_pid = int(line.strip())
                except (TypeError, ValueError):
                    start_error = "remote monitor pid was not published"
                session = {
                    "host": host,
                    "local_path": local_path,
                    "remote_path": remote_path,
                    "process": process,
                    "pid": process.pid,
                    "remote_pid": remote_pid,
                }
                if start_error:
                    session["start_error"] = start_error
                self.sessions.append(session)
        time.sleep(1)
        for session in self.sessions:
            process = session.get("process")
            if process is not None and process.poll() is not None:
                stderr = process.stderr.read() if process.stderr else ""
                session["start_error"] = stderr.strip() or f"monitor exited {process.returncode}"

    def stop(self) -> dict[str, Any]:
        """Stop monitors, copy remote logs, and classify critical events."""

        for session in self.sessions:
            host = session["host"]
            pid = session.get("pid")
            process = session.get("process")
            try:
                if session.get("remote_path"):
                    remote_pid = session.get("remote_pid")
                    if remote_pid:
                        subprocess.run(
                            [
                                "ssh",
                                "-o",
                                "BatchMode=yes",
                                host,
                                "sudo",
                                "-n",
                                "kill",
                                "-INT",
                                str(remote_pid),
                            ],
                            check=False,
                            capture_output=True,
                            text=True,
                            timeout=30,
                        )
                    if process is not None and process.poll() is None:
                        process.wait(timeout=10)
                elif process is not None and process.poll() is None and pid:
                    os.killpg(pid, signal.SIGINT)
                    process.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired, ProcessLookupError):
                if process is not None and process.poll() is None:
                    process.kill()
            if session.get("remote_path") and not session.get("start_error"):
                copied = subprocess.run(
                    [
                        "scp",
                        "-o",
                        "BatchMode=yes",
                        f"{host}:{session['remote_path']}",
                        str(session["local_path"]),
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if copied.returncode != 0:
                    session["copy_error"] = copied.stderr.strip() or "failed to copy event log"

        hosts: dict[str, Any] = {}
        critical: list[Any] = []
        collection_errors: list[str] = []
        for session in self.sessions:
            host = session["host"]
            if session.get("start_error"):
                collection_errors.append(f"{host}:monitor:{session['start_error']}")
            if session.get("copy_error"):
                collection_errors.append(f"{host}:copy:{session['copy_error']}")
            records = load_event_records(session["local_path"])
            host_critical = classify_event_stream(records)
            critical.extend(host_critical)
            hosts[host] = {
                "event_file": str(session["local_path"]),
                "event_count": len(records),
                "critical_count": len(host_critical),
            }
        evidence = {
            "hosts": hosts,
            "critical_events": critical,
            "collection_errors": collection_errors,
        }
        atomic_json(self.output_dir / "ifoe_events_summary.json", evidence)
        return evidence


def _group_host_spec(topology: dict[str, Any], group: str) -> tuple[int, str]:
    """Build an OpenMPI host specification for one topology group."""

    placements = topology["groups"].get(group)
    if not isinstance(placements, list) or not placements:
        raise ValueError(f"topology has no non-empty group named {group}")
    counts: dict[str, int] = {}
    for placement in placements:
        host = str(placement["host"])
        counts[host] = counts.get(host, 0) + 1
    return len(placements), ",".join(f"{host}:{count}" for host, count in counts.items())


def find_mpirun(explicit: str | None) -> str:
    """Locate OpenMPI even when its package bin directory is not on PATH."""

    if explicit:
        return explicit
    discovered = shutil.which("mpirun")
    if discovered:
        return discovered
    packaged = Path("/usr/lib64/openmpi/bin/mpirun")
    if packaged.is_file():
        return str(packaged)
    raise FileNotFoundError("mpirun was not found; load the OpenMPI environment")


def _parse_mca(setting: str) -> tuple[str, str]:
    """Validate one OpenMPI ``key=value`` override supplied on the command line."""

    key, separator, value = setting.partition("=")
    key, value = key.strip(), value.strip()
    if not separator or not key or not value:
        raise argparse.ArgumentTypeError(f"--mpi-mca expects key=value, got {setting!r}")
    if not re.fullmatch(r"[A-Za-z0-9_]+", key):
        raise argparse.ArgumentTypeError(f"invalid MCA parameter name {key!r}")
    return key, value


def build_command(
    mpirun: str,
    binary: Path,
    topology_file: Path,
    topology: dict[str, Any],
    scenario: Scenario,
    theoretical_bandwidth_gbs: float,
    result_file: Path,
    network_interface: str | None,
    mca_settings: Iterable[tuple[str, str]] = (),
) -> list[str]:
    """Construct one shell-free OpenMPI command for a benchmark scenario."""

    rank_count, host_spec = _group_host_spec(topology, scenario.group)
    command = [
        mpirun,
        "-np",
        str(rank_count),
        "-H",
        host_spec,
        "--map-by",
        "slot",
        "--oversubscribe",
    ]
    if os.geteuid() == 0:
        command.append("--allow-run-as-root")
    if network_interface:
        command.extend(["--mca", "btl_tcp_if_include", network_interface])
    for key, value in mca_settings:
        command.extend(["--mca", key, value])
    command.extend(
        [
            str(binary),
            "--topology-file",
            str(topology_file),
            "--group",
            scenario.group,
            "--collective",
            scenario.collective,
            "--expected-xrsec",
            scenario.expected_xrsec,
            "--min-bytes",
            "1G",
            "--max-bytes",
            "16G",
            "--factor",
            "2",
            "--warmups",
            "2",
            "--iterations",
            "5",
            "--min-bus-bw",
            str(scenario.minimum_bus_bandwidth_gbs),
            "--theoretical-bw",
            str(theoretical_bandwidth_gbs),
            "--min-efficiency",
            str(scenario.minimum_efficiency_percent),
            "--output",
            str(result_file),
        ]
    )
    return command


def _benchmark_environment(output_dir: Path, network_interface: str | None) -> dict[str, str]:
    """Return the RCCL environment shared by all benchmark processes."""

    environment = os.environ.copy()
    environment["NCCL_DEBUG"] = "INFO"
    environment["NCCL_DEBUG_SUBSYS"] = "INIT,NET,COLL"
    environment["NCCL_DEBUG_FILE"] = str(output_dir / "rccl_%h_%p.log")
    environment["HSA_FORCE_FINE_GRAIN_PCIE"] = "1"
    if network_interface:
        environment["NCCL_SOCKET_IFNAME"] = network_interface
    return environment


def _read_process_result(
    scenario: Scenario,
    command: list[str],
    return_code: int,
    result_file: Path,
    log_file: Path,
) -> ProcessResult:
    """Load one child result and combine file-level and process-level status."""

    result: dict[str, Any] = {}
    if result_file.is_file():
        try:
            result = json.loads(result_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            result = {"result_error": "invalid benchmark JSON"}
    passed = return_code == 0 and result.get("passed") is True
    return ProcessResult(
        scenario.name,
        command,
        return_code,
        str(result_file),
        str(log_file),
        passed,
        result,
    )


def run_scenarios(
    scenarios: Iterable[Scenario],
    *,
    concurrent: bool,
    mpirun: str,
    binary: Path,
    topology_file: Path,
    topology: dict[str, Any],
    theoretical_bandwidth_gbs: float,
    output_dir: Path,
    network_interface: str | None,
    mca_settings: Iterable[tuple[str, str]] = (),
) -> list[ProcessResult]:
    """Run scenarios sequentially or concurrently and collect every result."""

    environment = _benchmark_environment(output_dir, network_interface)
    prepared: list[tuple[Scenario, list[str], Path, Path]] = []
    for scenario in scenarios:
        result_file = output_dir / f"{scenario.name}.json"
        log_file = output_dir / f"{scenario.name}.log"
        command = build_command(
            mpirun,
            binary,
            topology_file,
            topology,
            scenario,
            theoretical_bandwidth_gbs,
            result_file,
            network_interface,
            mca_settings,
        )
        prepared.append((scenario, command, result_file, log_file))

    _emit("======== OPENMPI ========")
    _emit(f"  mpirun      {mpirun}")
    if network_interface:
        _emit(f"  env         NCCL_SOCKET_IFNAME={network_interface}")
    for scenario, command, _result_file, _log_file in prepared:
        _emit(f"  process     {scenario.name}")
        _emit(f"  command     {format_openmpi_command(command)}")
    _emit("========")

    if not concurrent:
        results: list[ProcessResult] = []
        for scenario, command, result_file, log_file in prepared:
            with log_file.open("w", encoding="utf-8") as log:
                completed = subprocess.run(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=environment,
                    check=False,
                )
            results.append(
                _read_process_result(
                    scenario, command, completed.returncode, result_file, log_file
                )
            )
        return results

    running: list[
        tuple[Scenario, list[str], Path, Path, Any, subprocess.Popen[str]]
    ] = []
    for scenario, command, result_file, log_file in prepared:
        log = log_file.open("w", encoding="utf-8")
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=environment,
            text=True,
        )
        running.append((scenario, command, result_file, log_file, log, process))
    results = []
    for scenario, command, result_file, log_file, log, process in running:
        return_code = process.wait()
        log.close()
        results.append(
            _read_process_result(
                scenario, command, return_code, result_file, log_file
            )
        )
    return results


def _compare_result_identities(
    on_result: dict[str, Any], off_result: dict[str, Any]
) -> None:
    """Require compare inputs to be matching XRSEC ON and OFF result files."""

    if "xrsec" not in on_result and "xrsec" not in off_result:
        return
    if on_result.get("xrsec") != "on" or off_result.get("xrsec") != "off":
        raise ValueError(
            "compare requires --on-result xrsec=on and --off-result xrsec=off"
        )
    for key in ("test_name", "topology", "group", "collective", "world_size"):
        if on_result.get(key) != off_result.get(key):
            raise ValueError(
                f"compare inputs differ in {key}: "
                f"on={on_result.get(key)!r} off={off_result.get(key)!r}"
            )


def compare_xrsec_results(
    on_result: dict[str, Any], off_result: dict[str, Any], minimum_delta: float = 5.0
) -> dict[str, Any]:
    """Require XRSEC-OFF bus bandwidth to exceed ON by the configured delta."""

    _compare_result_identities(on_result, off_result)
    on_measurements = {
        int(item["bytes"]): float(item["bus_bandwidth_GBs"])
        for item in on_result.get("measurements", [])
    }
    comparisons: list[dict[str, Any]] = []
    passed = (
        bool(on_result.get("passed", True))
        and bool(off_result.get("passed", True))
        and bool(on_measurements)
    )
    for item in off_result.get("measurements", []):
        size = int(item["bytes"])
        off_bandwidth = float(item["bus_bandwidth_GBs"])
        on_bandwidth = on_measurements.get(size)
        delta = (
            100.0 * (off_bandwidth - on_bandwidth) / on_bandwidth
            if on_bandwidth is not None and on_bandwidth > 0.0
            else -math.inf
        )
        item_passed = math.isfinite(delta) and delta > minimum_delta
        passed = passed and item_passed
        comparisons.append(
            {
                "bytes": size,
                "on_bus_bandwidth_GBs": on_bandwidth,
                "off_bus_bandwidth_GBs": off_bandwidth,
                "off_improvement_percent": delta if math.isfinite(delta) else None,
                "passed": item_passed,
            }
        )
    passed = passed and len(comparisons) == len(on_measurements)
    return {
        "minimum_off_improvement_percent": minimum_delta,
        "comparisons": comparisons,
        "passed": passed,
    }


def _parse_arguments() -> argparse.Namespace:
    """Parse suite, comparison, topology, and evidence options."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=["performance", "isolation", "compare", "event_stream"], required=True
    )
    parser.add_argument("--topology-file", type=Path)
    parser.add_argument(
        "--binary",
        type=Path,
        default=Path("build/ifoe_crosstray_rccl_allgather_ifoe_subsystem"),
    )
    parser.add_argument("--mpirun")
    parser.add_argument("--expected-xrsec", choices=["on", "off"])
    parser.add_argument("--theoretical-bw", type=float, default=100.0)
    parser.add_argument("--isolation-efficiency", type=float, default=60.0)
    parser.add_argument(
        "--network-interface",
        help="RCCL/MPI bootstrap NIC; default is topology network.interface",
    )
    parser.add_argument(
        "--mpi-mca",
        action="append",
        default=[],
        type=_parse_mca,
        metavar="KEY=VALUE",
        help="extra OpenMPI --mca override, repeatable",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--on-result", type=Path)
    parser.add_argument("--off-result", type=Path)
    parser.add_argument("--minimum-xrsec-delta", type=float, default=5.0)
    return parser.parse_args()


def main() -> int:
    """Execute the selected IFoE workflow and publish its summary."""

    args = _parse_arguments()
    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = prepare_output_dir(args.output_dir or Path("results") / timestamp)

    try:
        if args.mode == "compare":
            if not args.on_result or not args.off_result:
                raise ValueError("compare mode requires --on-result and --off-result")
            comparison = compare_xrsec_results(
                json.loads(args.on_result.read_text(encoding="utf-8")),
                json.loads(args.off_result.read_text(encoding="utf-8")),
                args.minimum_xrsec_delta,
            )
            summary = {
                "test_name": TEST_NAME,
                "subtest": subtest_name("compare"),
                "mode": "compare",
                **comparison,
            }
            _emit(format_run_banner(mode="compare"))
            _emit(
                "  compared    OFF "
                f"{args.off_result}  vs ON {args.on_result}"
            )
            _emit(format_compare_report(summary))
            publish_summary(output_dir / "summary.json", summary, comparison["passed"])
            return 0 if comparison["passed"] else 1

        if not args.topology_file or not args.expected_xrsec:
            raise ValueError(
                "performance/isolation/event_stream modes require --topology-file and "
                "--expected-xrsec"
            )
        topology = load_topology(args.topology_file)
        network_interface = select_network_interface(topology, args.network_interface)
        validate_xrsec(topology, args.expected_xrsec)
        _emit(
            format_run_banner(
                mode=args.mode,
                topology=topology,
                expected_xrsec=args.expected_xrsec,
                theoretical_bw=args.theoretical_bw,
                network_interface=network_interface,
                isolation_efficiency=args.isolation_efficiency,
            )
        )
        if not args.binary.is_file():
            raise FileNotFoundError(f"benchmark binary not found: {args.binary}")
        if args.theoretical_bw <= 0.0:
            raise ValueError("--theoretical-bw must be positive")
        mpirun = find_mpirun(args.mpirun)

        before = capture_counters(
            topology, output_dir / "ifoe_counters_before.json", "before"
        )
        preflight_link_errors = preflight_active_links(before)
        if preflight_link_errors:
            shown = preflight_link_errors[:8]
            extra = len(preflight_link_errors) - len(shown)
            message = "; ".join(shown)
            if extra:
                message += f"; ... and {extra} more"
            raise ValueError(message)
        if args.mode in {"performance", "event_stream"}:
            smoke = topology["topology"] == "1P1G"
            scenarios = [
                Scenario(
                    "allgather",
                    "all",
                    "allgather",
                    args.expected_xrsec,
                    0.0 if smoke else 80.0,
                    0.0 if smoke else 80.0,
                )
            ]
            concurrent = False
        else:
            if topology["topology"] != "2x1P4G":
                raise ValueError("isolation mode requires a 2x1P4G topology")
            if args.expected_xrsec != "on":
                raise ValueError("isolation scenarios require XRSEC ON")
            threshold = args.theoretical_bw * args.isolation_efficiency / 100.0
            scenarios = [
                Scenario("process_a_tray1", "tray1", "allgather", "on", threshold, args.isolation_efficiency),
                Scenario("process_b_both", "all", "allgather", "on", threshold, args.isolation_efficiency),
                Scenario("process_c_tray2", "tray2", "allgather", "on", threshold, args.isolation_efficiency),
            ]
            concurrent = True

        monitor = None
        if args.mode == "event_stream":
            monitor = EventStreamMonitor(topology, output_dir.resolve())
            monitor.start()
        try:
            results = run_scenarios(
                scenarios,
                concurrent=concurrent,
                mpirun=mpirun,
                binary=args.binary.resolve(),
                topology_file=args.topology_file.resolve(),
                topology=topology,
                theoretical_bandwidth_gbs=args.theoretical_bw,
                output_dir=output_dir.resolve(),
                network_interface=network_interface,
                mca_settings=args.mpi_mca,
            )
        finally:
            event_evidence = monitor.stop() if monitor else {
                "critical_events": [],
                "collection_errors": [],
            }
        after = capture_counters(
            topology, output_dir / "ifoe_counters_after.json", "after"
        )
        error_deltas, informational_deltas = classify_reliability_deltas(before, after)
        health_delta = evaluate_health_delta(before, after)
        topology_name = topology["topology"]
        datapath = evaluate_datapath_invariance(
            before,
            after,
            require_traffic=topology_name != "1P1G",
            require_ifcp_traffic=topology_name == "2x1P4G",
        )
        collection_errors = [
            f"{phase}:{host}:{label}"
            for phase, snapshot in (("before", before), ("after", after))
            for host, values in snapshot["hosts"].items()
            for label, payload in values.items()
            if isinstance(payload, dict) and "collection_error" in payload
        ]
        collection_errors.extend(event_evidence.get("collection_errors", []))
        passed = (
            bool(results)
            and all(result.passed for result in results)
            and not error_deltas
            and not collection_errors
            and not event_evidence.get("critical_events")
            and health_delta["passed"]
            and datapath["passed"]
        )
        summary = {
            "test_name": TEST_NAME,
            "subtest": subtest_name(args.mode),
            "mode": args.mode,
            "topology": topology["topology"],
            "xrsec": args.expected_xrsec,
            "processes": [asdict(result) for result in results],
            "ifoe_error_deltas": error_deltas,
            "ifoe_informational_deltas": informational_deltas,
            "ifoe_health_delta": health_delta,
            "ifoe_datapath": datapath,
            "counter_collection_errors": collection_errors,
            "ifoe_critical_events": event_evidence.get("critical_events", []),
            "passed": passed,
        }
        _emit(format_process_report(results))
        _emit(format_gate_report(summary))
        publish_summary(output_dir / "summary.json", summary, passed)
        return 0 if passed else 1
    except (OSError, ValueError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        summary = {
            "test_name": TEST_NAME,
            "subtest": subtest_name(args.mode),
            "mode": args.mode,
            "passed": False,
            "error": str(exc),
        }
        publish_summary(output_dir / "summary.json", summary, False)
        return 2


if __name__ == "__main__":
    sys.exit(main())
