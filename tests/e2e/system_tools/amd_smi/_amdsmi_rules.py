# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Pass rules of the amd-smi CLI subtests, applied to amd-smi output.

Each rule returns True when the output passes. A workload row is a process named
``rvs`` (the RVS GST load), or one with a PID whose name amd-smi shows as ``N/A``
(it cannot read process names from another PID namespace, as in a container).
"""

from __future__ import annotations

import ast
import csv
import json
import re

GPU_HEADER_RES = (re.compile(r"GPU:\s+(\d+)"), re.compile(r"GPU\s+(\d+):"))

MONITOR_HEADER_RE = r"GPU\s+NAME\s+PID\s+GTT_MEM\s+CPU_MEM\s+VRAM_MEM\s+MEM_USG\s+CU%\s+SDMA\s+EVICT"
MONITOR_LOG_HEADER_RE = r"\s*TIMESTAMP\s+GPU\s+NAME\s+PID\s+GTT_MEM\s+CPU_MEM\s+VRAM_MEM\s+MEM_USG\s+CU%\s+SDMA\s+EVICT"
MONITOR_LOG_TEMP_HEADER_RE = r"\s*TIMESTAMP\s+GPU\s+XCP\s+GPU_T\s+MEM_T"
# MEM_T may be N/A (no memory temperature sensor, as on an APU); GPU_T must be a number.
MONITOR_LOG_TEMP_ROW_RE = r"\d+\s+\d+\s+\d+\s+\d+\s+°C\s+(?:\d+\s+°C|N/A)"
# EVICT is in seconds ("6 s") from amd-smi 10.1, in milliseconds before.
MONITOR_EVICT_TIME_RE = r"[\d.]+\s+(?:ms|s)"
MONITOR_IDLE_ROW_RE = r"\d+\s+N/A\s+N/A\s+N/A\s+N/A\s+N/A\s+N/A\s+N/A\s+N/A\s+N/A"
MONITOR_LOG_IDLE_ROW_RE = r"\d+\s+\d+\s+N/A\s+N/A\s+N/A\s+N/A\s+N/A\s+N/A\s+N/A\s+N/A\s+N/A"
_MEM = r"\d+\.\d+\s+[GKMB]+"
_WORKLOAD_NAME = r"(?:rvs|\S+/rvs|N/A)"


def _cu(navi: bool) -> str:
    return r"N/A" if navi else r"\d+\.\d+\s+%"


def _busy_row(navi: bool) -> str:
    return rf"\d+\s+.*\s+\d+\s+{_MEM}\s+{_MEM}\s+{_MEM}\s+{_MEM}\s+{_cu(navi)}\s+[\d.]+\s+[a-z]+\s+[\d.]+\s+(?:ms|s)"


# --- Per-GPU text fields -----------------------------------------------------------


def gpu_field_flags(output: str, ngpus: int, fields: dict[str, str]) -> dict[int, dict[str, bool]] | None:
    """``{gpu: {field: seen}}`` for GPUs 0..ngpus-1; None when a header names a GPU past them.

    A line counts toward the last ``GPU: N`` / ``GPU N:`` header above it; before the
    first header it counts toward GPU ``ngpus - 1`` (never GPU 0).
    """
    result = {gpu: dict.fromkeys(fields, False) for gpu in range(ngpus)}
    gpu: str | int | None = ngpus - 1 if ngpus else None
    for line in output.splitlines():
        for header in GPU_HEADER_RES:
            match = header.search(line)
            if match:
                gpu = match.group(1)
        for name, pattern in fields.items():
            if re.search(pattern, line) and gpu:
                if int(gpu) not in result:
                    return None
                result[int(gpu)][name] = True
    return result


def every_gpu_has(output: str, ngpus: int, fields: dict[str, str], gpus: list[int] | None = None) -> bool:
    """Every GPU in ``gpus`` (all ``ngpus`` by default) shows every field."""
    flags = gpu_field_flags(output, ngpus, fields)
    if not flags:
        return False
    try:
        return all(all(flags[gpu].values()) for gpu in (range(ngpus) if gpus is None else gpus)) and bool(
            gpus is None or gpus
        )
    except KeyError:
        return False


def any_gpu_has(output: str, ngpus: int, fields: dict[str, str]) -> bool:
    flags = gpu_field_flags(output, ngpus, fields)
    return bool(flags) and any(all(seen.values()) for seen in flags.values())


# --- JSON and CSV ------------------------------------------------------------------


def json_ok(stdout: str, no_error_in: str | None = None) -> bool:
    """stdout parses as JSON; with ``no_error_in``, the document is non-empty and that text has no ``error``."""
    try:
        doc = json.loads(stdout)
    except (TypeError, ValueError):
        return False
    if no_error_in is None:
        return True
    return bool(doc) and "error" not in no_error_in


def column_counts(output: str, strip_brackets: bool = False) -> set[int]:
    counts = set()
    for line in output.splitlines():
        if strip_brackets:
            line = re.sub(r"\[.*?\]", "", line)
        if "," in line:
            counts.add(len(line.split(",")))
    return counts


def csv_uniform(output: str, strip_brackets: bool = False) -> bool:
    """More than one line and one column count across the lines with a comma."""
    return len(column_counts(output, strip_brackets)) == 1 and len(output.splitlines()) > 1


def csv_two_counts(output: str) -> bool:
    """The monitor CSV layout: more than one line and exactly two column counts."""
    return len(column_counts(output)) == 2 and len(output.splitlines()) > 1


def gpu_csv_table(output: str) -> str:
    """The GPU table of a ``--csv`` run: the ``gpu,...`` header and its GPU rows.

    amd-smi can print other tables in the same run: CPU and core tables with the
    HSMP driver loaded, and NIC tables on hosts with supported NICs.
    """
    lines = output.replace("\r\n", "\n").split("\n")
    start = next((index for index, line in enumerate(lines) if line.lower().startswith("gpu,")), None)
    if start is None:
        return output
    table = [lines[start]]
    for line in lines[start + 1 :]:
        if not line.split(",", 1)[0].strip().isdigit():
            break
        table.append(line)
    return "\n".join(table)


def csv_rows_uniform(table: str) -> bool:
    """No ``error``, a header and a row, and every parsed row as wide as the header."""
    rows = list(csv.reader(table.strip().split("\n")))
    return "error" not in table and len(rows) > 1 and all(len(row) == len(rows[0]) for row in rows)


def _csv_frame(block: str) -> tuple[list[str], list[list[str]]] | None:
    """Header and rows of a CSV block read the way a dataframe reader would; None when a row is wider."""
    lines = [line for line in block.strip().splitlines() if line.strip()]
    if not lines:
        return None
    parsed = list(csv.reader(lines))
    header, rows = parsed[0], parsed[1:]
    if any(len(row) > len(header) for row in rows):
        return None
    return header, [row + [""] * (len(header) - len(row)) for row in rows]


def badpages_csv_ok(output: str) -> bool:
    frame = _csv_frame(output)
    return frame is not None and frame[0] == ["gpu", "retired", "pending", "un_res"] and len(frame[1]) >= 1


# --- Watch output ------------------------------------------------------------------


# A process whose name amd-smi cannot read (a container) shows N/A; it counts only with a PID on the same row.
_UNNAMED_PROCESS_RES = (
    re.compile(r'"name"\s*:\s*"N/A"[^{}]*?"pid"\s*:\s*\d+'),
    re.compile(r"(?:^|[ \t])N/A[ \t]+\d+(?=[ \t]|$)", re.M),
    re.compile(r"(?:^|,)N/A,\d+(?=,|$)", re.M),
)


def _has_rvs_workload(output: str) -> bool:
    if not output:
        return False
    if re.search(r'"name"\s*:\s*"[^"]*rvs', output, flags=re.I):
        return True
    if re.search(r"(?:^|\s)(?:\S+/)?rvs\s+\d+", output, flags=re.I | re.M):
        return True
    if re.search(r"/bin/rvs\s+\d+", output, flags=re.I):
        return True
    if re.search(r"(?:^|,)(?:\S+/)?rvs,\d+", output, flags=re.I | re.M):
        return True
    if any(pattern.search(output) for pattern in _UNNAMED_PROCESS_RES):
        return True
    return len(re.findall(r"\brvs\b", output, flags=re.I)) >= 10


def _watch_file_has_active_rvs(output: str) -> bool:
    if not re.search(r"^\d{10,}\s+\d+\s", output, flags=re.M):
        return False
    cu = re.search(r"(?:^|\s)(?:\S+/)?rvs\s+\d+.*?(\d+\.\d+)\s+%", output, flags=re.I | re.M) or re.search(
        r"(?:^|[ \t])N/A[ \t]+\d+[ \t].*?(\d+\.\d+)\s+%", output, flags=re.M
    )
    return bool(cu and float(cu.group(1)) > 0)


def watch_ok(output: str, rvs_check: bool = False) -> bool:
    """At least 10 timestamps; idle snapshot forms and RVS captures have their own acceptances."""
    stamps = max(
        len(re.findall(r"\bTIMESTAMP\b", output, flags=re.I)),
        len(re.findall(r"^\d{10,}\s+\d+\s", output, flags=re.M)),
        len(re.findall(r"^\d{10,},\d+,", output, flags=re.M)),
    )
    enough = stamps >= 10
    file_rows = bool(
        re.search(r"^\d{10,}\s+\d+\s", output, flags=re.M) or re.search(r"^\d{10,},\d+,", output, flags=re.M)
    )
    if rvs_check:
        has_rvs = _has_rvs_workload(output)
        if has_rvs and (enough or not file_rows):
            return True
        return not enough and _watch_file_has_active_rvs(output)
    if enough and re.search(r"No running processes detected", output, flags=re.I):
        return True
    if not enough and not file_rows and re.search(r"\d+\s+N/A\s+N/A\s+N/A", output):
        return True
    return enough


def timestamps(output: str, pattern: str = r"TIMESTAMP:\s+\d+", flags: int = 0) -> int:
    return len(re.findall(pattern, output, flags=flags))


# --- Monitor tables and logs -------------------------------------------------------


def _header_index(lines: list[str]) -> int | None:
    for line in lines:
        if line and re.search(MONITOR_HEADER_RE, line):
            return lines.index(line) + 1
    return None


def monitor_table_ok(output: str, rows: int | None, navi: bool) -> bool:
    """The process table header, then an idle or busy row on each of the next ``rows`` lines.

    ``rows=None``: any idle or busy line after the header.
    """
    lines = output.splitlines()
    start = _header_index(lines)
    if start is None:
        return False
    good = [bool(re.search(MONITOR_IDLE_ROW_RE, line) or re.search(_busy_row(navi), line)) for line in lines[start:]]
    if rows is None:
        return any(good)
    return len(good) >= rows and all(good[:rows])


def _log_section(lines: list[str]) -> tuple[int | None, str | None]:
    for index, line in enumerate(lines):
        if not line:
            continue
        if re.search(MONITOR_LOG_HEADER_RE, line) or re.search(MONITOR_HEADER_RE, line):
            return index + 1, "process"
        if re.search(MONITOR_LOG_TEMP_HEADER_RE, line):
            return index + 1, "temp"
    return None, None


def monitor_log_ok(output: str, navi: bool, workload: bool = False, snapshot: bool = False) -> bool:
    """``monitor --file`` output: the process table (idle or workload rows) or the temperature layout."""
    lines = output.splitlines()
    start, section = _log_section(lines)
    if start is None:
        return False
    body = lines[start:]
    if section == "temp":
        return any(re.search(MONITOR_LOG_TEMP_ROW_RE, line) for line in body)
    tail = rf"\s+\d+\s+{_MEM}\s+{_MEM}\s+{_MEM}\s+{_MEM}\s+{_cu(navi)}\s+[\d.]+\s+[a-z]+\s+{MONITOR_EVICT_TIME_RE}"
    idle_snapshot = r"\d+\s+N/A\s+N/A\s+N/A"
    if workload:
        snapshot_row = rf"\d+\s+{_WORKLOAD_NAME}{tail}"
        if snapshot:
            return any(re.search(snapshot_row, line) for line in body)
        watch_row = rf"\s*\d+\s+\d+\s+{_WORKLOAD_NAME}{tail}"
        return any(re.search(watch_row, line) or re.search(snapshot_row, line) for line in body)
    if snapshot and any(re.search(idle_snapshot, line) for line in body):
        return True
    row = rf"\s*\d+\s+\d+\s+.*{tail}"
    return any(re.search(MONITOR_LOG_IDLE_ROW_RE, line) or re.search(row, line) for line in body)


# --- Monitor files written under a workload ----------------------------------------


def _blocks(content: str) -> list[str]:
    return [block.strip() for block in content.split("\n\n") if block.strip()]


def _split_table(rows: list[str], header: str) -> list[dict[str, str]] | None:
    """Rows split on runs of 2+ spaces under ``header.split()``; None when a row has another width."""
    columns = header.split()
    table = []
    for row in rows:
        cells = re.split(r"\s{2,}", row)
        if len(cells) != len(columns):
            return None
        table.append(dict(zip(columns, cells, strict=False)))
    return table


def _temperature_moves(values: list[str]) -> bool:
    temps = [float(match.group(1)) for match in (re.search(r"(\d+)", str(v)) for v in values) if match]
    return bool(temps) and max(temps) > min(temps)


def _workload_process(rows: list[dict[str, str]] | None, name_key: str, pid_key: str) -> bool:
    for row in rows or []:
        name = str(row.get(name_key, ""))
        if "rvs" in name.lower() or (name == "N/A" and str(row.get(pid_key, "")).isdigit()):
            return True
    return False


def monitor_text_file_loaded(content: str) -> bool:
    """``monitor -qt -w --file`` text: an RVS process row, or GPU_T / MEM_T that moves.

    The first block is split on runs of 2+ spaces; a row of another width, or a
    process block without its header, fails.
    """
    blocks = _blocks(content)
    if not blocks:
        return False
    lines = blocks[0].split("\n")
    temps = _split_table([line for line in lines[1:] if line.strip()], lines[0])
    if temps is None:
        return False
    processes = None
    if len(blocks) >= 2:
        lines = [line for line in blocks[1].split("\n") if line.strip()]
        if lines[0] != "PROCESS INFO:" or len(lines) < 2 or not {"NAME", "PID"} <= set(lines[1].split()):
            return False
        processes = _split_table(lines[2:], lines[1])
        if processes is None:
            return False
    if _workload_process(processes, "NAME", "PID"):
        return True
    columns = blocks[0].split("\n")[0].split()
    return any(_temperature_moves([row[column] for row in temps]) for column in ("GPU_T", "MEM_T") if column in columns)


def _joined(value) -> str:
    return " ".join(map(str, value.values())) if isinstance(value, dict) else str(value)


def _json_process(info: dict) -> dict[str, str]:
    """Name and PID of a process record that has every memory, CU and evict field.

    ``cu_occupancy`` may be ``"N/A"`` (an APU does not report it).
    """
    for value in (*(info["memory_usage"][key] for key in ("gtt_mem", "cpu_mem", "vram_mem")), info["mem_usage"]):
        value.values()
    if info["cu_occupancy"] != "N/A":
        info["cu_occupancy"].values()
    info["evicted_time"].values()
    return {"name": str(info["name"]), "pid": str(info["pid"])}


def monitor_json_file_loaded(content: str) -> bool:
    """``monitor -qt -w --json --file``: a process record, and an RVS process or a moving temperature."""
    columns = ("timestamp", "gpu", "hotspot_temperature", "memory_temperature")
    try:
        records = json.loads(content)
        if not records or any(all(key not in record for record in records) for key in columns):
            return False
        temps = [[_joined(record.get(key)) for record in records] for key in columns[2:]]
        processes = [
            _json_process(record["process_list"][0]["process_info"])
            for record in records
            if isinstance(record["process_list"][0]["process_info"], dict)
        ]
    except (TypeError, ValueError, KeyError, IndexError, AttributeError):
        return False
    if not processes:
        return False
    if _workload_process(processes, "name", "pid"):
        return True
    return any(map(_temperature_moves, temps))


_NA_TOKENS = frozenset(
    {
        "",
        "#N/A",
        "#N/A N/A",
        "#NA",
        "-1.#IND",
        "-1.#QNAN",
        "-NaN",
        "-nan",
        "1.#IND",
        "1.#QNAN",
        "<NA>",
        "N/A",
        "NA",
        "NULL",
        "NaN",
        "None",
        "n/a",
        "nan",
        "null",
    }
)


def _numbers(values: list[str]) -> list[float] | None:
    """The column as numbers (NA tokens dropped), or None when a value is text."""
    numbers = []
    for value in values:
        if value.strip() in _NA_TOKENS:
            continue
        try:
            numbers.append(float(value))
        except ValueError:
            return None
    return numbers


_CSV_SUMMARY = ("vram_used", "power_usage", "hotspot_temperature", "memory_temperature", "gfx", "mem", "gfx_clk")


def monitor_csv_file_loaded(content: str) -> bool:
    """``monitor -mvqtpu -w --csv --file``: numeric summary columns, then an RVS process or a column that moves."""
    frames = [_csv_frame(block) for block in _blocks(content)]
    if not frames or any(frame is None for frame in frames):
        return False
    header, rows = frames[0]
    columns = {name: [row[i] for row in rows] for i, name in enumerate(header)}
    # A summary column the GPU does not report (``mem`` on an APU) is skipped.
    if any(name in columns and _numbers(columns[name]) is None for name in _CSV_SUMMARY):
        return False
    processes = None
    if len(frames) >= 2:
        process_header, process_rows = frames[1]
        if not {"name", "pid"} <= set(process_header):
            return False
        processes = [dict(zip(process_header, row, strict=False)) for row in process_rows]
    if _workload_process(processes, "name", "pid"):
        return True
    for name in ("gfx", "mem", "vram_used", "power_usage", "memory_temperature", "hotspot_temperature", "gfx_clk"):
        if name not in columns:
            continue
        numbers = _numbers(columns[name])
        if numbers is None:
            if _temperature_moves(columns[name]):
                return True
        elif numbers and max(numbers) > min(numbers):
            return True
    return False


# --- Monitor against metric --------------------------------------------------------

METRIC_KEYS = (
    "gpu",
    "power_usage",
    "hotspot_temperature",
    "memory_temperature",
    "gfx",
    "gfx_clk",
    "mem",
    "mem_clock",
    "single_bit_ecc",
    "double_bit_ecc",
    "pcie_replay",
    "vram_used",
    "vram_total",
)


def monitor_values(record: dict, keys) -> dict[str, str]:
    """``value unit`` (or the plain value) of each key the monitor record has."""
    return {
        key: (
            f"{record[key]['value']} {record[key].get('unit', '')}".strip()
            if isinstance(record[key], dict)
            else str(record[key])
        )
        for key in keys
        if key in record
    }


_DECIMAL_RE = re.compile(r"\b\d+(?:\.\d+)?")


def _in_gb(value: str) -> str:
    if "MB" in value:
        return f"{round(float(_DECIMAL_RE.findall(value)[0]) / 1024, 1)} GB"
    return value


def _within_tolerance(key: str, monitor: float, metric: float) -> bool:
    """Power may drift by max(15 W, 25 %) between the two reads; other values by 10."""
    tolerance = max(15.0, 0.25 * abs(metric)) if "power" in key.lower() else 10.0
    return abs(monitor - metric) <= tolerance


def monitor_matches_metric(monitor: dict[str, str], metric: dict[str, str]) -> list[str]:
    """Disagreements between a GPU's monitor and metric values; N/A must match exactly."""
    problems = []
    for key in metric:
        if key not in monitor:
            continue
        shown, read = _in_gb(monitor[key]), _in_gb(metric[key])
        if "N/A" in shown or "N/A" in read:
            if shown != read:
                problems.append(f"{key}: monitor {shown!r}, metric {read!r}")
            continue
        a, b = float(re.findall(r"\d+", shown)[0]), float(re.findall(r"\d+", read)[0])
        if not _within_tolerance(key, a, b):
            problems.append(f"{key}: monitor {a:g}, metric {b:g}")
    return problems


# --- Flat process table ------------------------------------------------------------

FLAT_PROCESS_HEADER_RE = re.compile(r"GPU\s+PID\s+Process\s+Name\s+GTT_MEM\s+VRAM_MEM\s+MEM_USAGE\s+CU\s*%\s+SDMA")
FLAT_PROCESS_ROW_RE = re.compile(
    r"\|?\s*(\d+)\s+(\d+)\s+(\S+)\s+"
    r"([\d\.]+)\s*(B|KB|MB|GB)\s+"
    r"([\d\.]+)\s*(B|KB|MB|GB)\s+"
    r"([\d\.]+)\s*(B|KB|MB|GB)\s+"
    r"(N/A|[\d\.]+\s*%?)\s+"
    r"([\d\.]+)\s*(us|ms|ns|u)?"
)


def _number(token: str | None) -> float | None:
    token = (token or "").replace("%", "").strip()
    try:
        return float(token) if token and token.upper() != "N/A" else None
    except ValueError:
        return None


def flat_process_active_row(line: str) -> bool:
    """A flat process row of a workload on the GPU: named ``rvs``, or CU or SDMA above 0."""
    match = FLAT_PROCESS_ROW_RE.search(line)
    if not match:
        return False
    if "rvs" in match.group(3).lower():
        return True
    return any((value or 0) > 0 for value in (_number(match.group(10)), _number(match.group(11))))


def flat_process_ok(output: str) -> bool:
    lines = output.splitlines()
    return any(FLAT_PROCESS_HEADER_RE.search(line) for line in lines) and any(map(flat_process_active_row, lines))


def flat_process_active(output: str) -> bool:
    return any(map(flat_process_active_row, output.splitlines()))


# --- Cross-checks ------------------------------------------------------------------


def pldm_ok(output: str) -> bool:
    pattern = re.compile(
        r"GPU:\s*(\d+)[\n\s\w:\.\-]+FW_ID:\s*PLDM_BUNDLE\s*\n\s*FW_VERSION:\s*([\d\.]+)", re.IGNORECASE
    )
    return all(pattern.search(block) for block in output.strip().split("\n\n"))


def clock_levels_ok(domain) -> bool | None:
    """True for a valid current level and level-0 frequency, False for a negative one, None when unreadable."""
    if not isinstance(domain, dict):
        return None
    current = domain.get("current_level")
    levels = domain.get("frequency_levels")
    level0 = ((levels or {}).get("Level 0") or {}).get("value") if isinstance(levels, dict) else None
    if not (_valid(str(current)) and _valid(str(level0))):
        return None
    return int(current) >= 0 and int(level0) >= 0


def _valid(value: str) -> bool:
    return value.strip().upper() not in ("NA", "N/A", "")


def affinity_ok(records: list[dict], field: str) -> list[str]:
    """Problems with the CPU or socket affinity of each GPU: N/A, a bad bitmask, or cores N/A for a non-zero mask."""
    for record in records:
        affinity = record["numa"][field]
        if affinity == "N/A":
            return [f"GPU {record.get('gpu')}: {field} is N/A"]
        for cpus in affinity.values():
            if cpus["bitmask"] == "N/A":
                return [f"GPU {record.get('gpu')}: {field} bitmask is N/A"]
            if cpus["cpu_cores_affinity"] == "N/A" and int(cpus["bitmask"], 16) != 0:
                return [f"GPU {record.get('gpu')}: cpu_cores_affinity N/A for bitmask {cpus['bitmask']}"]
    return []


_NON_CSV_LINE = re.compile(r"^(Failed|ERROR|WARN|Warning|info:|debug:|\[)", re.IGNORECASE)


def _csv_body_start(lines: list[str]) -> int | None:
    """First line that looks like a CSV header, past any warning lines."""
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "," not in stripped or _NON_CSV_LINE.match(stripped):
            continue
        first = stripped.split(",", 1)[0].strip().strip("\"'")
        if first and re.match(r"^[\w\s./:-]+$", first):
            return index
    return None


def link_type(topology_csv: str) -> str:
    """Link type from GPU 1 to GPU 0 in ``topology --link-type --csv``; '' for one GPU."""
    lines = topology_csv.splitlines()
    start = _csv_body_start(lines)
    frame = _csv_frame("\n".join(lines[start or 0 :]))
    if frame is None or "link_type_gpu_0" not in frame[0]:
        return ""
    column = frame[0].index("link_type_gpu_0")
    return frame[1][1][column] if len(frame[1]) > 1 else ""


def xgmi_csv_problems(output: str) -> list[str]:
    """N/A in a link field of the two GPUs, or in read/write to the other GPU, in ``xgmi -g A B --csv``."""
    parts = re.split(r",(?![^\[]*\])", ",".join(output.split("\n")[:3]))
    columns = [column.replace("\r", "") for column in parts[:6]]
    data = parts[6:]
    rows = [dict(zip(columns, data[i : i + len(columns)], strict=False)) for i in range(0, len(data), len(columns))]
    problems = []
    for row in rows:
        if any(value == "N/A" for value in row.values()):
            problems.append(f"N/A in {row}")
        links = ast.literal_eval(row["link_metrics_links"].strip().strip("'\""))
        for link in links:
            if str(link.get("gpu")) != str(row["gpu"]) and "N/A" in (str(link.get("read")), str(link.get("write"))):
                problems.append(
                    f"GPU {row['gpu']} -> GPU {link.get('gpu')}: read {link.get('read')}, write {link.get('write')}"
                )
    return problems
