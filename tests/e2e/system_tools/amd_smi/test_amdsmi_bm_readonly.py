# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Read-only amd-smi CLI subtests on a bare-metal host.

Each parametrize id is one amd-smi subtest. None of them changes a GPU setting; the
subtests that do are in ``test_amdsmi_bm_state.py``.

Validates:
1. ``test_amdsmi_bm_readonly``: in the text output of ``list``, ``static``, ``metric``,
   ``firmware`` and ``process``, every GPU ``amd-smi list --json`` enumerates shows the
   fields the subtest names under its ``GPU: N`` / ``GPU N:`` header; ``--json`` output
   parses (with no ``error`` where the subtest checks it); ``--csv`` output has more
   than one line and the same number of columns on every row (the ``gpu`` table of
   ``metric`` and ``static`` when amd-smi also prints CPU or NIC tables); ``--file``
   applies the same rule to the file amd-smi writes; the watch forms print more than
   one timestamp for ``--watch_time=3``, three per GPU for ``--iterations=3`` and at
   least 10 for ``-W 11``; ``AMDSMI_process`` and its watch forms run with ``-g`` for
   the GPU(s) reserved for the test and report no running process on them, so those
   GPUs must be idle while other GPUs on the host may run work.
2. ``test_amdsmi_bm_monitor`` (weekly): the 24 ``AMDSMI_monitor_qt*`` subtests print the
   process table header and a row per GPU, two CSV column counts, JSON, at least 10
   timestamps for the watch runs and the watch-log format for watch runs written with
   ``--file``; the ``--gpu`` forms run once for every GPU amd-smi lists.
3. ``test_amdsmi_bm_crosscheck``: amd-smi agrees with rocminfo on TARGET_GRAPHICS_VERSION,
   reports an amdgpu version of ``N/A`` only when the driver has no
   ``/sys/module/amdgpu/version``, and shows XGMI link metrics for every XGMI pair the
   KFD topology has; DPM clock levels, the PLDM bundle version, board voltage, NUMA CPU
   and socket affinity, the time ``amd-smi metric`` takes, the values of ``metric -c``
   and ``metric -P`` (weekly) and the passthrough platform hold on every GPU of the
   ASICs each subtest runs on.
4. ``test_amdsmi_bm_process_workload``: while the ``gpu_load`` HIP program runs on the
   GPU(s) reserved for the test, ``amd-smi process`` shows it with one PID and at least
   the VRAM it allocated on each of them and on no other GPU; after it exits they are
   idle again.
5. ``test_amdsmi_bm_monitor_vs_metric``: without a workload, the reserved GPU(s)'
   ``monitor --json`` values match ``metric --json`` read before and after it.
6. ``test_amdsmi_bm_monitor_workload`` and ``test_amdsmi_bm_workload_views`` (weekly):
   the 24 ``AMDSMI_monitor_qt*_workload`` subtests, the plain ``amd-smi`` process table
   and ``monitor --json`` show ``gpu_load`` while it runs on the GPU(s) reserved for
   the test.

The subtests that need an idle GPU check only the GPU(s) reserved for the test, which
the ``reserved_gpus`` fixture finds in amd-smi by the PCI BDF rocminfo prints.

Bad pages are checked read-only (``AMDSMI_badpages_json`` and ``AMDSMI_badpages_csv``):
no subtest injects RAS errors, because retired pages stay until an operator clears them.
"""

from __future__ import annotations

from collections.abc import Callable
import contextlib
import csv
import io
import json
import re
import shlex
import time

import pytest

from tests.e2e.system_tools.amd_smi._amdsmi_cli import (
    SmiTarget,
    count_gpus,
    gpu_records,
    gpu_sections,
    has_value,
    physical_gpus,
    run_amd_smi,
    smi_target,
)

_GPU_HEADER_RES = (re.compile(r"GPU:\s+(\d+)"), re.compile(r"GPU\s+(\d+):"))


def _missing_per_gpu(output: str, ngpus: int, fields: dict[str, re.Pattern]) -> dict[int, list[str]]:
    """Return ``{gpu: [missing field, ...]}`` for every GPU whose section lacks a field."""
    seen: dict[int, set[str]] = {gpu: set() for gpu in range(ngpus)}
    gpu: int | None = None
    for line in output.splitlines():
        for header in _GPU_HEADER_RES:
            match = header.search(line)
            if match:
                gpu = int(match.group(1))
        if gpu is None:
            continue
        for name, pattern in fields.items():
            if pattern.search(line):
                seen.setdefault(gpu, set()).add(name)
    return {g: sorted(set(fields) - names) for g, names in seen.items() if g < ngpus and set(fields) - names}


def _fields(*specs: tuple[str, str]) -> dict[str, re.Pattern]:
    return {name: re.compile(pattern) for name, pattern in specs}


def _gpu_csv_section(output: str) -> str:
    """The GPU table of a ``--csv`` run: the ``gpu,...`` header and its GPU rows.

    amd-smi can print other tables in the same run: CPU and core tables with the
    HSMP driver loaded, and NIC tables on hosts with supported NICs. On stdout they
    are separated by blank lines; ``--file`` writes them back to back.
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


def _uniform_columns(text: str, strip_brackets: bool = False) -> bool:
    lines = text.splitlines()
    rows = [re.sub(r"\[.*?\]", "", line) if strip_brackets else line for line in lines]
    counts = {len(row.split(",")) for row in rows if "," in row}
    return len(counts) == 1 and len(lines) > 1


@contextlib.contextmanager
def _temp_dir(target_executor, prefix: str):
    made = target_executor.run(f"mktemp -d /tmp/{prefix}.XXXXXX", timeout=60.0)
    path = (made.stdout or "").strip()
    assert made.ok, f"cannot create a temp dir:\n{made.stderr}"
    assert path, f"mktemp -d printed no path:\n{made.stderr}"
    try:
        yield path
    finally:
        target_executor.run(f"rm -rf {shlex.quote(path)}", timeout=60.0)


def _amd_smi_file(target_executor, amd_smi: str, ld_path: dict, args: str) -> str:
    """Run amd-smi with ``--file`` and return what it wrote."""
    with _temp_dir(target_executor, "amdsmi_file") as tmp_dir:
        path = shlex.quote(f"{tmp_dir}/out.txt")
        run_amd_smi(target_executor, amd_smi, ld_path, f"{args} --file={path}")
        out = target_executor.run(f"cat {path}", timeout=60.0).stdout or ""
    assert out.strip(), f"amd-smi {args} --file wrote nothing"
    return out


_NO_PROCESS_RE = re.compile(r"PROCESS_INFO:\s*No running processes detected")
_PROCESS_STAMP_RE = re.compile(r"TIMESTAMP:\s+\d+")


def _busy_gpus(output: str, gpus: list[int]) -> list[int]:
    """GPUs in ``gpus`` whose ``amd-smi process`` output never says no process is running."""
    idle: set[int] = set()
    gpu: int | None = None
    for line in output.splitlines():
        for header in _GPU_HEADER_RES:
            match = header.search(line)
            if match:
                gpu = int(match.group(1))
        if gpu is not None and _NO_PROCESS_RE.search(line):
            idle.add(gpu)
    return [g for g in gpus if g not in idle]


def _gpu_option(gpus: list[int]) -> str:
    return "-g " + " ".join(map(str, gpus))


_STATIC_FIELDS = _fields(("ASIC", r"\s*ASIC:"), ("BUS", r"\s*BUS:"), ("IFWI", r"\s*IFWI:"))

# name -> (amd-smi arguments, kind, extra); a kind ending in _file runs with --file
_SUBTESTS: dict[str, tuple[str, str, object]] = {
    "AMDSMI_version": (
        "version",
        "regex",
        r"AMDSMI Tool:\s\d+.\d+.\d+.*\sAMDSMI Library version:\s\d+.\d+.\d+.*",
    ),
    "AMDSMI_list": (
        "list",
        "per_gpu",
        _fields(
            ("BDF", r"\s*BDF:\s.*"),
            ("UUID", r"\s*UUID:\s.*"),
            ("KFD_ID", r"\s*KFD_ID:\s+\d+"),
            ("NODE_ID", r"\s*NODE_ID:\s*\d+"),
            ("PARTITION_ID", r"\s*PARTITION_ID:\s*\d+"),
        ),
    ),
    "AMDSMI_list_json": ("list --json", "json_no_error", None),
    "AMDSMI_list_csv": ("list --csv", "csv_no_error", None),
    "AMDSMI_static": ("static", "per_gpu", _STATIC_FIELDS),
    "AMDSMI_static_asic": (
        "static --asic",
        "per_gpu",
        _fields(
            ("SUBSYSTEM_ID", r"\s*SUBSYSTEM_ID:\s+0x\w+"),
            ("TARGET_GRAPHICS_VERSION", r"\s*TARGET_GRAPHICS_VERSION:\s+gfx\w+"),
        ),
    ),
    "AMDSMI_static_json": ("static --json", "json_no_error", None),
    "AMDSMI_static_csv": ("static --csv", "csv_rows", None),
    "AMDSMI_metric": (
        "metric",
        "per_gpu",
        _fields(("TEMPERATURE", r"\s*TEMPERATURE:"), ("POWER", r"\s*POWER:")),
    ),
    "AMDSMI_metric_watch1_watchtime3": ("metric --watch=1 --watch_time=3", "watch_time", None),
    "AMDSMI_metric_watch1_iterations3": ("metric --watch=1 --iterations=3", "watch_iterations", None),
    "AMDSMI_metric_json": ("metric --json", "json", None),
    "AMDSMI_metric_csv": ("metric --csv", "csv_columns_brackets", None),
    "AMDSMI_firmware": ("firmware", "per_gpu", _fields(("FW_VERSION", r"\s+FW_VERSION:\s+\d+"))),
    "AMDSMI_firmware_json": ("firmware --json", "json", None),
    "AMDSMI_firmware_csv": ("firmware --csv", "csv_columns", None),
    "AMDSMI_badpages_json": ("bad-pages --json", "json_no_error", None),
    "AMDSMI_badpages_csv": ("bad-pages --csv", "csv_header", ["gpu", "retired", "pending", "un_res"]),
    "AMDSMI_process_json": ("process --json", "json_no_error", None),
    "AMDSMI_process_csv": ("process --csv", "csv_no_error", None),
    "AMDSMI_static_file": ("static", "per_gpu_file", _STATIC_FIELDS),
    "AMDSMI_static_json_file": ("static --json", "json_no_error_file", None),
    "AMDSMI_static_csv_file": ("static --csv", "csv_rows_file", None),
    "AMDSMI_metric_overdrive": (
        "metric --overdrive",
        "per_gpu",
        _fields(
            ("OVERDRIVE", r"\bOVERDRIVE:\s*(\w/A|\d+)\s*%?"),
            ("MEM_OVERDRIVE", r"\s*MEM_OVERDRIVE:\s*(\w/A|\d+)\s*%?"),
        ),
    ),
    "AMDSMI_metric_watch1": ("metric --watch=1 -W 11", "watch", None),
    "AMDSMI_metric_watch1_json": ("metric --watch=1 --json -W 11", "watch", None),
    "AMDSMI_process": ("process", "idle", None),
    "AMDSMI_process_watch1_watchtime3": ("process --watch=1 --watch_time=3", "idle_watch_time", None),
    "AMDSMI_process_watch1_iterations3": ("process --watch=1 --iterations=3", "idle_iterations", None),
    "AMDSMI_process_watch1": ("process --watch=1 -W 11", "watch", None),
    "AMDSMI_process_watch1_json": ("process --watch=1 --json -W 11", "watch", None),
    "AMDSMI_process_watch1_csv": ("process --watch=1 --csv -W 11", "watch", None),
}
_METRIC_FIELDS = _fields(("TEMPERATURE", r"\s*TEMPERATURE:"), ("POWER", r"\s*POWER:"))
_TIMESTAMP_RE = re.compile("TIMESTAMP", re.IGNORECASE)

# (label, amd-smi output, extra, GPU count) -> None; raises AssertionError on failure
_Check = Callable[[str, str, object, Callable[[], int]], None]


def _assert_stamps(label: str, out: str, stamps: int, expected: int | None) -> None:
    """Exactly ``expected`` timestamps, or more than one when ``expected`` is None."""
    ok = stamps > 1 if expected is None else stamps == expected
    wanted = "more than 1" if expected is None else expected
    assert ok, f"{label} printed {stamps} TIMESTAMP line(s), expected {wanted}:\n{out[-2500:]}"


def _check_regex(label: str, out: str, extra, ngpus: Callable[[], int]) -> None:
    assert re.search(extra, out), f"{label} does not match {extra!r}:\n{out[-2500:]}"


def _check_per_gpu(label: str, out: str, extra, ngpus: Callable[[], int]) -> None:
    missing = _missing_per_gpu(out, ngpus(), extra)
    assert not missing, f"{label} is missing fields per GPU {missing}:\n{out[-2500:]}"


def _metric_watch_check(iterations: bool) -> _Check:
    def check(label: str, out: str, extra, ngpus: Callable[[], int]) -> None:
        count = ngpus()
        _assert_stamps(label, out, len(_TIMESTAMP_RE.findall(out)), 3 * count if iterations else None)
        _check_per_gpu(label, out, _METRIC_FIELDS, lambda: count)

    return check


def _json_check(no_error: bool) -> _Check:
    def check(label: str, out: str, extra, ngpus: Callable[[], int]) -> None:
        try:
            doc = json.loads(out)
        except ValueError as exc:
            raise AssertionError(f"{label} is not JSON ({exc}):\n{out[-2500:]}") from exc
        if no_error:
            assert doc, f"{label} JSON is empty:\n{out[-2500:]}"
            assert "error" not in out, f"{label} JSON reports an error:\n{out[-2500:]}"

    return check


def _check_csv_columns(label: str, out: str, extra, ngpus: Callable[[], int]) -> None:
    assert _uniform_columns(out), f"{label} is not a uniform CSV table:\n{out[-2500:]}"


def _check_csv_no_error(label: str, out: str, extra, ngpus: Callable[[], int]) -> None:
    assert "error" not in out, f"{label} reports an error:\n{out[-2500:]}"
    _check_csv_columns(label, out, extra, ngpus)


def _check_csv_gpu_table(label: str, out: str, extra, ngpus: Callable[[], int]) -> None:
    table = _gpu_csv_section(out)
    assert _uniform_columns(table, strip_brackets=True), f"{label} GPU table is not uniform:\n{out[-2500:]}"


def _check_csv_rows(label: str, out: str, extra, ngpus: Callable[[], int]) -> None:
    table = _gpu_csv_section(out)
    rows = list(csv.reader(table.strip().split("\n")))
    assert "error" not in table, f"{label} GPU table reports an error:\n{out[-2500:]}"
    assert len(rows) > 1, f"{label} GPU table has no data rows:\n{out[-2500:]}"
    assert all(len(row) == len(rows[0]) for row in rows), f"{label} GPU table is not uniform:\n{out[-2500:]}"


def _check_csv_header(label: str, out: str, extra, ngpus: Callable[[], int]) -> None:
    rows = list(csv.reader(io.StringIO(out.strip())))
    header = [cell.strip() for cell in rows[0]] if rows else []
    assert header == extra, f"{label} header is not {extra}:\n{out[-2500:]}"
    assert len(rows) > 1, f"{label} has no data rows:\n{out[-2500:]}"


def _check_watch(label: str, out: str, extra, ngpus: Callable[[], int]) -> None:
    assert _watch_ok(out), f"{label} printed fewer than 10 timestamps:\n{out[-2500:]}"


def _idle_check(stamps: str | None) -> _Check:
    """No process on the reserved GPUs in ``extra``; ``watch_time`` / ``iterations`` also count the timestamps."""

    def check(label: str, out: str, extra, ngpus: Callable[[], int]) -> None:
        busy = _busy_gpus(out, extra)
        assert not busy, (
            f"{label} does not report 'No running processes detected' for the reserved GPU(s) {busy}; "
            f"the subtest needs them idle:\n{out[-2500:]}"
        )
        if stamps is not None:
            expected = 3 * len(extra) if stamps == "iterations" else None
            _assert_stamps(label, out, len(_PROCESS_STAMP_RE.findall(out)), expected)

    return check


_CHECKS: dict[str, _Check] = {
    "regex": _check_regex,
    "per_gpu": _check_per_gpu,
    "watch_time": _metric_watch_check(iterations=False),
    "watch_iterations": _metric_watch_check(iterations=True),
    "json": _json_check(no_error=False),
    "json_no_error": _json_check(no_error=True),
    "csv_no_error": _check_csv_no_error,
    "csv_columns": _check_csv_columns,
    "csv_columns_brackets": _check_csv_gpu_table,
    "csv_rows": _check_csv_rows,
    "csv_header": _check_csv_header,
    "watch": _check_watch,
    "idle": _idle_check(None),
    "idle_watch_time": _idle_check("watch_time"),
    "idle_iterations": _idle_check("iterations"),
}


@pytest.fixture
def idle_gpus(request, subtest: str) -> list[int]:
    """The reserved GPU(s) an idle ``AMDSMI_process`` subtest checks; ``[]`` for the other subtests."""
    if not _SUBTESTS[subtest][1].startswith("idle"):
        return []
    return request.getfixturevalue("reserved_gpus")


@pytest.mark.runtime.fast
@pytest.mark.parametrize("subtest", sorted(_SUBTESTS))
def test_amdsmi_bm_readonly(target_executor, amd_smi_binary: str, ld_path: dict, idle_gpus: list[int], subtest: str):
    """Run one read-only amd-smi subtest and apply its pass rule.

    ``AMDSMI_process`` and its watch forms run ``amd-smi process -g`` for the GPU(s)
    reserved for the test.
    """
    args, kind, extra = _SUBTESTS[subtest]
    if kind.startswith("idle"):
        args, extra = f"{args} {_gpu_option(idle_gpus)}", idle_gpus
    if kind.endswith("_file"):
        kind = kind.removesuffix("_file")
        out = _amd_smi_file(target_executor, amd_smi_binary, ld_path, args)
    else:
        out = run_amd_smi(target_executor, amd_smi_binary, ld_path, args)
    _CHECKS[kind](
        f"{subtest}: amd-smi {args}", out, extra, lambda: count_gpus(target_executor, amd_smi_binary, ld_path)
    )


# --- Monitor subtests without a workload -----------------------------------------

_MON_HEADER = re.compile(r"GPU\s+NAME\s+PID\s+GTT_MEM\s+CPU_MEM\s+VRAM_MEM\s+MEM_USG\s+CU%\s+SDMA\s+EVICT")
_MON_LOG_HEADER = re.compile(
    r"\s*TIMESTAMP\s+GPU\s+NAME\s+PID\s+GTT_MEM\s+CPU_MEM\s+VRAM_MEM\s+MEM_USG\s+CU%\s+SDMA\s+EVICT"
)
_MON_LOG_TEMP_HEADER = re.compile(r"\s*TIMESTAMP\s+GPU\s+XCP\s+GPU_T\s+MEM_T")
_MON_LOG_TEMP_ROW = re.compile(r"\d+\s+\d+\s+\d+\s+\d+\s+°C\s+\d+\s+°C")
_MON_IDLE_ROW = re.compile(r"\d+\s+N/A\s+N/A\s+N/A\s+N/A\s+N/A\s+N/A\s+N/A\s+N/A\s+N/A")
_MON_LOG_IDLE_ROW = re.compile(r"\d+\s+\d+\s+N/A\s+N/A\s+N/A\s+N/A\s+N/A\s+N/A\s+N/A\s+N/A\s+N/A")
_MEM = r"\d+\.\d+\s+[GKMB]+"


def _mon_rows(gpu_arch: str | None) -> tuple[re.Pattern, re.Pattern]:
    """Busy table row and busy watch-log row; Navi (gfx1*) GPUs report N/A for CU%."""
    cu = r"N/A" if (gpu_arch or "").startswith("gfx1") else r"\d+\.\d+\s+%"
    tail = rf"\s+\d+\s+{_MEM}\s+{_MEM}\s+{_MEM}\s+{_MEM}\s+{cu}\s+[\d.]+\s+[a-z]+\s+[\d.]+\s+(?:ms|s)"
    return re.compile(rf"\d+\s+.*{tail}"), re.compile(rf"\s*\d+\s+\d+\s+.*{tail}")


def _table_ok(lines: list[str], ngpus: int | None, row: re.Pattern) -> bool:
    """Header, then a row per GPU (``ngpus``) or any row (``None``) that is idle or busy."""
    for index, line in enumerate(lines):
        if line and _MON_HEADER.search(line):
            body = lines[index + 1 :]
            break
    else:
        return False
    good = [bool(_MON_IDLE_ROW.search(line) or row.search(line)) for line in body]
    return all(good[:ngpus]) and len(good) >= ngpus if ngpus is not None else any(good)


def _log_ok(lines: list[str], log_row: re.Pattern) -> bool:
    for index, line in enumerate(lines):
        if not line:
            continue
        if _MON_LOG_HEADER.search(line) or _MON_HEADER.search(line):
            return any(_MON_LOG_IDLE_ROW.search(x) or log_row.search(x) for x in lines[index + 1 :])
        if _MON_LOG_TEMP_HEADER.search(line):
            return any(_MON_LOG_TEMP_ROW.search(x) for x in lines[index + 1 :])
    return False


def _watch_ok(out: str) -> bool:
    stamps = max(
        len(re.findall(r"\bTIMESTAMP\b", out, flags=re.IGNORECASE)),
        len(re.findall(r"^\d{10,}\s+\d+\s", out, flags=re.MULTILINE)),
        len(re.findall(r"^\d{10,},\d+,", out, flags=re.MULTILINE)),
    )
    return stamps >= 10


def _two_column_counts(out: str) -> bool:
    lines = out.splitlines()
    return len({len(line.split(",")) for line in lines if "," in line}) == 2 and len(lines) > 1


def _is_json(out: str) -> bool:
    try:
        json.loads(out)
    except ValueError:
        return False
    return True


def _monitor_ok(rule: str, out: str, ngpus: int | None, rows: tuple[re.Pattern, re.Pattern]) -> bool:
    """Whether ``amd-smi monitor -qt`` output passes the subtest's format rule.

    ``table``: the header, then an idle or busy row for each of ``ngpus`` GPUs (any
    row when ``ngpus`` is None); ``table_one``: a row for one GPU; ``table_any``: any
    row; ``csv2``: exactly two column counts; ``json``: a JSON document; ``watch``: at
    least 10 timestamps; ``log``: the watch-log header and a row; ``json_stamps``: more
    than 10 timestamps.
    """
    row, log_row = rows
    lines = out.splitlines()
    rules: dict[str, Callable[[], bool]] = {
        "table": lambda: _table_ok(lines, ngpus, row),
        "table_one": lambda: _table_ok(lines, 1, row),
        "table_any": lambda: _table_ok(lines, None, row),
        "csv2": lambda: _two_column_counts(out),
        "json": lambda: _is_json(out),
        "watch": lambda: _watch_ok(out),
        "log": lambda: _log_ok(lines, log_row),
        "json_stamps": lambda: len(re.findall("timestamp", out, flags=re.IGNORECASE)) > 10,
    }
    return rules[rule]()


def _run_monitor(
    target_executor, amd_smi: str, ld_path: dict, tmp_dir: str, gpu: int | None, args: str, to_file: bool
) -> tuple[str, str]:
    """Run ``amd-smi monitor -qt`` for one GPU (or all of them); return the command and its output."""
    parts = ["monitor -qt"] + ([f"--gpu {gpu}"] if gpu is not None else [])
    path = f"{tmp_dir}/out_{gpu if gpu is not None else 'all'}.txt"
    parts += [args] if args else []
    parts += [f"--file={shlex.quote(path)}"] if to_file else []
    command = " ".join(parts)
    out = run_amd_smi(target_executor, amd_smi, ld_path, command)
    if to_file:
        out = target_executor.run(f"cat {shlex.quote(path)}", timeout=60.0).stdout or ""
        assert out.strip(), f"amd-smi {command} wrote no --file output"
    return command, out


# name -> (arguments after "monitor -qt", per_gpu, to_file, rule)
_MONITOR = {
    "AMDSMI_monitor_qt": ("", False, False, "table"),
    "AMDSMI_monitor_qt_csv": ("--csv", False, False, "csv2"),
    "AMDSMI_monitor_qt_json": ("--json", False, False, "json"),
    "AMDSMI_monitor_qt_file": ("", False, True, "table"),
    "AMDSMI_monitor_qt_file_csv": ("--csv", False, True, "csv2"),
    "AMDSMI_monitor_qt_file_json": ("--json", False, True, "json"),
    "AMDSMI_monitor_qt_w": ("-w 1 -W 11", False, False, "watch"),
    "AMDSMI_monitor_qt_w_csv": ("-w 1 --csv -W 11", False, False, "watch"),
    "AMDSMI_monitor_qt_w_json": ("--json -w 1 -W 11", False, False, "watch"),
    "AMDSMI_monitor_qt_w_file": ("-w 1 -W 11", False, True, "log"),
    "AMDSMI_monitor_qt_w_file_csv": ("-w 1 --csv -W 11", False, True, "csv2"),
    "AMDSMI_monitor_qt_w_file_json": ("-w 1 --json -W 11", False, True, "json_stamps"),
    "AMDSMI_monitor_qt_gpu": ("", True, False, "table_one"),
    "AMDSMI_monitor_qt_gpu_csv": ("--csv", True, False, "csv2"),
    "AMDSMI_monitor_qt_gpu_json": ("--json", True, False, "json"),
    "AMDSMI_monitor_qt_gpu_file": ("", True, True, "table_any"),
    "AMDSMI_monitor_qt_gpu_file_csv": ("--csv", True, True, "csv2"),
    "AMDSMI_monitor_qt_gpu_file_json": ("--json", True, True, "json"),
    "AMDSMI_monitor_qt_gpu_w": ("-w 1 -W 11", True, False, "watch"),
    "AMDSMI_monitor_qt_gpu_w_csv": ("-w 1 --csv -W 11", True, False, "watch"),
    "AMDSMI_monitor_qt_gpu_w_json": ("-w 1 --json -W 11", True, False, "watch"),
    "AMDSMI_monitor_qt_gpu_w_file": ("-w 1 -W 11", True, True, "log"),
    "AMDSMI_monitor_qt_gpu_w_file_csv": ("-w 1 --csv -W 11", True, True, "csv2"),
    "AMDSMI_monitor_qt_gpu_w_file_json": ("-w 1 --json -W 11", True, True, "json_stamps"),
}


@pytest.mark.ci.weekly
@pytest.mark.runtime.medium
@pytest.mark.parametrize("subtest", sorted(_MONITOR))
def test_amdsmi_bm_monitor(target_executor, amd_smi_binary: str, ld_path: dict, gpu_arch: str | None, subtest: str):
    """Run one ``amd-smi monitor -qt`` subtest without a workload and apply its format rule.

    The ``--gpu`` forms run once per GPU, so they take several minutes on an 8-GPU host.
    """
    args, per_gpu, to_file, rule = _MONITOR[subtest]
    ngpus = count_gpus(target_executor, amd_smi_binary, ld_path)
    rows = _mon_rows(gpu_arch)
    with _temp_dir(target_executor, "amdsmi_monitor") as tmp_dir:
        for gpu in range(ngpus) if per_gpu else [None]:
            command, out = _run_monitor(target_executor, amd_smi_binary, ld_path, tmp_dir, gpu, args, to_file)
            assert _monitor_ok(
                rule, out, ngpus, rows
            ), f"{subtest}: amd-smi {command} failed the '{rule}' rule:\n{out[-2500:]}"


# --- Cross-checks and ASIC-specific subtests --------------------------------------

_DRIVER_VERSION_RE = re.compile(
    r"AMDSMI Tool:\s\d+.\d+.\d+.*\sAMDSMI Library version:\s\d+.\d+.\d+.*"
    r"\sROCm version:\s\d+.\d+.\d+\s.*\samdgpu version:\s(\d+.\d+.\d+|N/A)"
)
_PLDM_RE = re.compile(r"FW_ID:\s*PLDM_BUNDLE\s*\n\s*FW_VERSION:\s*[\d.]+")


def _clock_levels(domain) -> tuple[int, int] | None:
    """(current DPM level, level-0 frequency) of a clock domain; None if it reports N/A."""
    if not isinstance(domain, dict):
        return None
    levels = domain.get("frequency_levels")
    level0 = (levels.get("Level 0") or {}).get("value") if isinstance(levels, dict) else None
    current = domain.get("current_level")
    if level0 is None or not (has_value(current) and has_value(level0)):
        return None
    try:
        return int(current), int(level0)
    except (TypeError, ValueError) as exc:
        raise AssertionError(f"clock levels are not integers: {domain}") from exc


def _check_gfx_version(t: SmiTarget) -> None:
    amdsmi = sorted(re.findall(r"TARGET_GRAPHICS_VERSION:\s*(\S+)", t.smi("static --asic")))
    rocminfo = shlex.quote(f"{t.rock_dir}/bin/rocminfo")
    library_path = shlex.quote(t.ld_path["LD_LIBRARY_PATH"])
    # amd-smi lists every GPU on the host; ROCR_VISIBLE_DEVICES would hide some from rocminfo.
    result = t.executor.run(
        f"env -u ROCR_VISIBLE_DEVICES -u HIP_VISIBLE_DEVICES LD_LIBRARY_PATH={library_path} {rocminfo}",
        timeout=300.0,
    )
    assert (
        result.ok
    ), f"rocminfo failed (exit={result.exit_code}):\n{(result.stdout or '')[-1500:]}\n{result.stderr or ''}"
    agents = sorted(re.findall(r"^\s*Name:\s*(gfx\w+)\s*$", result.stdout or "", flags=re.MULTILINE))
    assert amdsmi, "amd-smi static --asic shows no TARGET_GRAPHICS_VERSION"
    assert amdsmi == agents, f"amd-smi TARGET_GRAPHICS_VERSION {amdsmi} does not match the rocminfo GPU agents {agents}"


def _check_driver_version(t: SmiTarget) -> None:
    # amd-smi reads the amdgpu version from this file; a driver without it (the
    # inbox driver) shows N/A.
    has_version = t.executor.run("test -e /sys/module/amdgpu/version", timeout=30.0).ok
    for args in ("version", "version -g"):
        out = t.smi(args)
        match = _DRIVER_VERSION_RE.search(out)
        assert match, f"amd-smi {args} does not show the tool, library, ROCm and amdgpu versions:\n{out[-2000:]}"
        assert (
            match.group(1) != "N/A" or not has_version
        ), f"amd-smi {args} shows amdgpu version N/A, but /sys/module/amdgpu/version exists:\n{out[-2000:]}"


def _check_static_clock(t: SmiTarget) -> None:
    records = gpu_records(json.loads(t.smi("static --clock --json")))
    assert records, "amd-smi static --clock --json lists no GPU"
    for record in records:
        clock = record.get("clock") or {}
        levels = [_clock_levels(clock.get(domain)) for domain in ("soc", "sys", "mem")]
        levels = [level for level in levels if level is not None]
        shown = json.dumps(clock)[:1500]
        assert levels, f"GPU {record.get('gpu')}: no soc/sys/mem DPM level: {shown}"
        assert all(min(level) >= 0 for level in levels), f"GPU {record.get('gpu')}: negative DPM level: {shown}"


def _check_static_clock_soc(t: SmiTarget) -> None:
    records = gpu_records(json.loads(t.smi("static --clock SOC --json")))
    assert records, "amd-smi static --clock SOC --json lists no GPU"
    levels = {record.get("gpu"): _clock_levels((record.get("clock") or {}).get("soc")) for record in records}
    if all(level is None for level in levels.values()):
        pytest.skip("no GPU reports a SOC clock domain")
    bad = sorted(str(gpu) for gpu, level in levels.items() if level is None or min(level) < 0)
    assert not bad, f"GPU(s) {bad} report no valid SOC DPM level: {levels}"


def _check_pldm(t: SmiTarget) -> None:
    sections = gpu_sections(t.smi("firmware"))
    missing = [gpu for gpu in range(len(t.asics)) if not _PLDM_RE.search(sections.get(gpu, ""))]
    assert not missing, f"GPU(s) {missing} report no PLDM_BUNDLE firmware version"


def _check_vddboard(t: SmiTarget) -> None:
    sections = gpu_sections(t.smi("metric --voltage"))
    readings = {gpu: re.findall(r"VDDBOARD:\s+(\S+)", sections.get(gpu, "")) for gpu in range(len(t.asics))}
    bad = {gpu: values for gpu, values in readings.items() if not values or not all(map(has_value, values))}
    assert not bad, f"GPU(s) without a VDDBOARD reading: {bad}"


def _affinity_check(field: str):
    def check(t: SmiTarget) -> None:
        records = gpu_records(json.loads(t.smi("static --numa --json")))
        assert records, "amd-smi static --numa --json lists no GPU"
        problems = []
        for record in records:
            gpu = record.get("gpu")
            affinity = (record.get("numa") or {}).get(field, "N/A")
            if not isinstance(affinity, dict):
                problems.append(f"GPU {gpu}: {field} is {affinity!r}")
                continue
            for name, entry in affinity.items():
                bitmask = str((entry or {}).get("bitmask", "N/A"))
                cores = (entry or {}).get("cpu_cores_affinity", "N/A")
                if not has_value(bitmask):
                    problems.append(f"GPU {gpu}: {field}.{name} bitmask is N/A")
                    continue
                try:
                    mask = int(bitmask, 16)
                except ValueError:
                    problems.append(f"GPU {gpu}: {field}.{name} bitmask {bitmask!r} is not hex")
                    continue
                if mask and not has_value(cores):
                    problems.append(f"GPU {gpu}: {field}.{name} bitmask {bitmask} has cpu_cores_affinity N/A")
        assert not problems, "\n".join(problems)

    return check


def _check_metric_time(t: SmiTarget) -> None:
    partition = t.smi("static --partition")
    compute = set(re.findall(r"(?:ACCELERATOR|COMPUTE)_PARTITION:\s*(\w+)", partition))
    memory = set(re.findall(r"MEMORY_PARTITION:\s*(\w+)", partition))
    limit = 3.0 if compute == {"SPX"} and memory == {"NPS1"} else 7.0
    # The first run after an install also compiles amd-smi's Python modules.
    t.smi("metric")
    start = time.monotonic()
    t.smi("metric")
    seconds = time.monotonic() - start
    assert (
        seconds <= limit
    ), f"amd-smi metric took {seconds:.2f} s, over {limit:.0f} s (partitions {sorted(compute)}/{sorted(memory)})"


def _xgmi_pairs(t: SmiTarget, gpus: list[int]) -> set[tuple[int, int]]:
    records = gpu_records(json.loads(t.smi("topology -t --json")))
    return {
        (record.get("gpu"), link.get("gpu"))
        for record in records
        for link in record.get("links") or []
        if record.get("gpu") in gpus and link.get("gpu") in gpus and link.get("link_type") == "XGMI"
    }


def _kfd_xgmi_links(t: SmiTarget) -> int:
    """XGMI links (KFD io_link type 11) in the KFD topology."""
    links = t.executor.run(
        "cat /sys/class/kfd/kfd/topology/nodes/*/io_links/*/properties "
        "/sys/class/kfd/kfd/topology/nodes/*/p2p_links/*/properties 2>/dev/null",
        timeout=60.0,
    )
    return len(re.findall(r"^type\s+11$", links.stdout or "", flags=re.MULTILINE))


def _check_xgmi_links(t: SmiTarget) -> None:
    gpus = physical_gpus(t)
    pairs = _xgmi_pairs(t, gpus)
    assert (
        pairs
    ), f"amd-smi topology -t --json shows no XGMI link between GPUs {gpus}, but the KFD topology has XGMI links"
    doc = json.loads(t.smi(f"xgmi -g {' '.join(map(str, gpus))} --json"))
    groups = doc.get("xgmi_metric", []) if isinstance(doc, dict) else []
    records = {
        record.get("gpu"): record
        for group in groups
        for record in (group if isinstance(group, list) else [group])
        if isinstance(record, dict)
    }
    problems = []
    for gpu in sorted({a for a, _ in pairs}):
        record = records.get(gpu)
        if record is None:
            problems.append(f"GPU {gpu}: amd-smi xgmi prints no record")
            continue
        metrics = record.get("link_metrics") or {}
        fields = {
            "bdf": record.get("bdf"),
            **{f: metrics.get(f) for f in ("bit_rate", "max_bandwidth", "link_type")},
        }
        problems += [f"GPU {gpu}: {f} is {v!r}" for f, v in fields.items() if not has_value(v)]
        links = {link.get("gpu"): link for link in metrics.get("links") or []}
        for peer in sorted(b for a, b in pairs if a == gpu):
            link = links.get(peer) or {}
            if not (has_value(link.get("read", "N/A")) and has_value(link.get("write", "N/A"))):
                problems.append(f"GPU {gpu} -> GPU {peer}: XGMI link counters {link or 'missing'}")
    assert not problems, "amd-smi xgmi:\n" + "\n".join(problems)


def _xgmi_host(t: SmiTarget) -> str | None:
    # amd-smi xgmi prints N/A for every link metric on gfx90a (MI210), although
    # amd-smi topology reports the XGMI links.
    if t.arch not in ("gfx942", "gfx950"):
        return "checks the XGMI link metrics of MI300 (gfx942) and MI350 (gfx950) GPUs"
    if len(physical_gpus(t)) >= 2 and _kfd_xgmi_links(t):
        return None
    return "needs two GPUs joined by XGMI"


def _mi3xx(t: SmiTarget) -> str | None:
    if t.arch in ("gfx942", "gfx950"):
        return None
    return "runs on MI300 (gfx942) and MI350 (gfx950) GPUs only"


def _pldm_asic(t: SmiTarget) -> str | None:
    if t.arch == "gfx950" or (t.arch == "gfx942" and "MI300A" not in t.name):
        return None
    return "runs on MI300 discrete GPUs (not MI300A) and MI350 only"


def _mi300x(t: SmiTarget) -> str | None:
    if "MI300X" in t.name:
        return None
    return "runs on MI300X only"


def _not_mi300x_mi325x(t: SmiTarget) -> str | None:
    if "MI300X" in t.name or "MI325X" in t.name:
        return "does not run on MI300X or MI325X"
    return None


_PLATFORM_RE = re.compile(r"Platform:\s+(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


def _platform(t: SmiTarget) -> str:
    match = _PLATFORM_RE.search(t.smi("-h"))
    return match.group(1) if match else ""


def _passthrough_guest(t: SmiTarget) -> str | None:
    if re.match(r"Linux\s+Baremetal\b", _platform(t), re.IGNORECASE):
        return "runs on passthrough guests only; amd-smi reports Linux bare metal"
    return None


def _check_passthrough(t: SmiTarget) -> None:
    platform = _platform(t)
    assert re.match(
        r"Linux\s+Guest\s+\(Passthrough\)", platform, re.IGNORECASE
    ), f"amd-smi -h reports Platform: {platform or '(no Platform line)'}, not Linux Guest (Passthrough)"


def _metric_values_check(flag: str):
    """Every field of ``amd-smi metric <flag>`` has a value; MIN_CLK <= MAX_CLK per clock."""

    def check(t: SmiTarget) -> None:
        sections = gpu_sections(t.smi(f"metric {flag}"))
        assert sections, f"amd-smi metric {flag} printed no GPU section"
        problems = []
        for gpu, text in sorted(sections.items()):
            domain, clocks = "", {}
            for line in text.splitlines():
                key, sep, value = line.strip().partition(":")
                if not sep:
                    continue
                if not value.strip():
                    domain = key
                    continue
                if not has_value(value):
                    problems.append(f"GPU {gpu} {domain} {key}: {value.strip()!r}")
                elif key in ("MIN_CLK", "MAX_CLK"):
                    clocks.setdefault(domain, {})[key] = int(value.split()[0])
            problems += [
                f"GPU {gpu} {name}: MIN_CLK {pair['MIN_CLK']} > MAX_CLK {pair['MAX_CLK']}"
                for name, pair in clocks.items()
                if len(pair) == 2 and pair["MIN_CLK"] > pair["MAX_CLK"]
            ]
        assert not problems, f"amd-smi metric {flag}:\n" + "\n".join(problems)

    return check


# name -> (skip reason for this host or None, check)
_CROSSCHECKS = {
    "amd_smi_gfxVersion": (None, _check_gfx_version),
    "amdsmi_GPU_driver_version": (None, _check_driver_version),
    "AMDSMI_static_clock": (None, _check_static_clock),
    "AMDSMI_static_clock_SOC": (None, _check_static_clock_soc),
    "amdsmi_PLDM": (_pldm_asic, _check_pldm),
    "amd_smi_voltage_vddboard": (_mi300x, _check_vddboard),
    "AMDSMI_cpu_affinity": (_mi3xx, _affinity_check("cpu_affinity")),
    "AMDSMI_socket_affinity": (_mi3xx, _affinity_check("socket_affinity")),
    "AMDSMI_metric_time": (_mi3xx, _check_metric_time),
    "AMDSMI_xgmi_custom_gpus": (_xgmi_host, _check_xgmi_links),
    "AMDSMI_metric_c": (_not_mi300x_mi325x, _metric_values_check("-c")),
    "AMDSMI_metric_P": (_not_mi300x_mi325x, _metric_values_check("-P")),
    "AMDSMI_detect_PassThrough": (_passthrough_guest, _check_passthrough),
}
_WEEKLY_CROSSCHECKS = {"AMDSMI_metric_c", "AMDSMI_metric_P"}


@pytest.mark.runtime.fast
@pytest.mark.parametrize(
    "subtest",
    [
        pytest.param(name, marks=pytest.mark.ci.weekly) if name in _WEEKLY_CROSSCHECKS else name
        for name in sorted(_CROSSCHECKS)
    ],
)
def test_amdsmi_bm_crosscheck(target_executor, amd_smi_binary: str, rock_dir: str, ld_path: dict, subtest: str):
    """Run one amd-smi cross-check or ASIC-specific subtest on every GPU.

    ``AMDSMI_metric_c`` and ``AMDSMI_metric_P`` are weekly: they need a value in every
    field of ``metric -c`` / ``metric -P``, which not every GPU provides.
    """
    target = smi_target(target_executor, amd_smi_binary, rock_dir, ld_path)
    gate, check = _CROSSCHECKS[subtest]
    reason = gate(target) if gate else None
    if reason:
        pytest.skip(f"{subtest} {reason}")
    check(target)


# --- Process subtest with a workload ----------------------------------------------

_LOAD_MB = 256
_LOAD_SECONDS = 60
_UNITS = {"B": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3}
_LOAD_RUNNING_RE = re.compile(r"GPU_LOAD_RUNNING devices=(\d+)")
_PROCESS_TEXT_FIELDS = _fields(
    ("NAME", r"\sNAME:.*"),
    ("PID", r"PID:\s+\d+"),
    ("MEMORY_USAGE", r"\s+MEMORY_USAGE:"),
)


def _start_gpu_load(target_executor, gpu_load_binary: str, ld_path: dict, seconds: int):
    """Start ``gpu_load`` in the background; ``exec`` makes ``stop()`` signal gpu_load itself."""
    library_path = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    return target_executor.start_background(
        f"exec env LD_LIBRARY_PATH={library_path} {shlex.quote(gpu_load_binary)} --seconds {seconds} --mb {_LOAD_MB}",
        console_label="gpu_load",
    )


def _gpu_processes(
    target_executor, amd_smi: str, ld_path: dict, gpus: list[int] | None = None
) -> dict[int, list[dict]]:
    """``{gpu: [process_info, ...]}`` from ``amd-smi process --json``; idle GPUs map to [].

    A ``gpus`` list limits the query to those GPUs with ``-g``; None queries every GPU.
    """
    args = "process --json" + (f" {_gpu_option(gpus)}" if gpus else "")
    doc = json.loads(run_amd_smi(target_executor, amd_smi, ld_path, args))
    return {
        int(entry.get("gpu", -1)): [
            item["process_info"]
            for item in entry.get("process_list") or []
            if isinstance(item, dict) and isinstance(item.get("process_info"), dict)
        ]
        for entry in gpu_records(doc)
    }


def _vram_bytes(info: dict) -> int:
    vram = (info.get("memory_usage") or {}).get("vram_mem") or {}
    unit = str(vram.get("unit", "B")).upper()
    assert unit in _UNITS, f"unknown VRAM unit in {vram}"
    return int(float(vram.get("value", 0)) * _UNITS[unit])


def _busy(processes: dict[int, list[dict]]) -> dict[int, list[dict]]:
    return {gpu: infos for gpu, infos in processes.items() if infos}


def _wait_for_load(target_executor, amd_smi: str, ld_path: dict, load, gpus: list[int]) -> dict[int, list[dict]]:
    """Poll ``amd-smi process --json`` until each GPU in ``gpus`` shows ``gpu_load``; return the busy ones."""
    busy: dict[int, list[dict]] = {}
    deadline = time.monotonic() + _LOAD_SECONDS / 2
    while time.monotonic() < deadline and load.poll() is None and len(busy) < len(gpus):
        time.sleep(1.0)
        busy = _busy(_gpu_processes(target_executor, amd_smi, ld_path, gpus))
    assert busy, f"amd-smi process --json shows no process on the reserved GPU(s) {gpus} while gpu_load runs"
    return busy


@pytest.mark.runtime.fast
@pytest.mark.parametrize("subtest", ["AMDSMI_process_with_workload"])
def test_amdsmi_bm_process_workload(
    target_executor, amd_smi_binary: str, ld_path: dict, gpu_load_binary: str, reserved_gpus: list[int], subtest: str
):
    """AMDSMI_process_with_workload: amd-smi process follows a HIP process from start to exit.

    ``gpu_load`` runs on the GPU(s) reserved for the test, which must be idle before it
    starts and after it exits; processes on other GPUs are not checked. amd-smi must show
    the ``gpu_load`` PID on the reserved GPU(s) and on no other GPU. In a container with
    its own PID namespace amd-smi reports the host PID and ``N/A`` for the name, so the
    name is checked only when amd-smi can read it.
    """
    ngpus = count_gpus(target_executor, amd_smi_binary, ld_path)
    before = _busy(_gpu_processes(target_executor, amd_smi_binary, ld_path, reserved_gpus))
    assert not before, f"the reserved GPU(s) {sorted(before)} already run a process: {before}"

    vram_floor = 2 * _LOAD_MB * 1024**2
    load = _start_gpu_load(target_executor, gpu_load_binary, ld_path, _LOAD_SECONDS)
    try:
        busy: dict[int, list[dict]] = {}
        deadline = time.monotonic() + _LOAD_SECONDS / 2
        while time.monotonic() < deadline and load.poll() is None:
            busy = _busy(_gpu_processes(target_executor, amd_smi_binary, ld_path, reserved_gpus))
            if len(busy) == len(reserved_gpus) and all(
                max(_vram_bytes(info) for info in infos) >= vram_floor for infos in busy.values()
            ):
                break
            time.sleep(1.0)
        assert load.poll() is None, f"gpu_load exited before amd-smi showed it:\n{load.stop().stdout[-2000:]}"
        assert busy, f"amd-smi process --json shows no process on the reserved GPU(s) {reserved_gpus} under load"
        pids = {info.get("pid") for infos in busy.values() for info in infos}
        assert len(pids) == 1, f"amd-smi shows more than the gpu_load process: {busy}"
        pid = next(iter(pids))
        assert isinstance(pid, int), f"amd-smi shows no PID for the gpu_load process: {busy}"
        shown = sorted(
            gpu
            for gpu, infos in _gpu_processes(target_executor, amd_smi_binary, ld_path).items()
            if any(info.get("pid") == pid for info in infos)
        )
        assert (
            shown == reserved_gpus
        ), f"amd-smi shows the gpu_load PID {pid} on GPU(s) {shown}, not on the reserved GPU(s) {reserved_gpus}"
        low = {
            gpu: [_vram_bytes(info) for info in infos]
            for gpu, infos in busy.items()
            if max(_vram_bytes(info) for info in infos) < vram_floor
        }
        assert not low, f"amd-smi reports less VRAM than gpu_load holds ({vram_floor} B per GPU): {low}"
        names = {str(info.get("name", "N/A")) for infos in busy.values() for info in infos}
        assert all(
            name == "N/A" or name.endswith("gpu_load") for name in names
        ), f"amd-smi names the gpu_load process {sorted(names)}"

        text = run_amd_smi(target_executor, amd_smi_binary, ld_path, "process")
        missing = {
            gpu: fields for gpu, fields in _missing_per_gpu(text, ngpus, _PROCESS_TEXT_FIELDS).items() if gpu in busy
        }
        assert not missing, f"amd-smi process is missing fields for the busy GPUs {missing}:\n{text[-2500:]}"
        timed = run_amd_smi(target_executor, amd_smi_binary, ld_path, "process --watch=1 --watch_time=3")
        _assert_stamps("amd-smi process --watch_time=3 under load", timed, len(_PROCESS_STAMP_RE.findall(timed)), None)
        counted = run_amd_smi(target_executor, amd_smi_binary, ld_path, "process --watch=1 --iterations=3")
        _assert_stamps(
            "amd-smi process --iterations=3 under load", counted, len(_PROCESS_STAMP_RE.findall(counted)), 3 * ngpus
        )

        deadline = time.monotonic() + _LOAD_SECONDS + 60
        while load.poll() is None and time.monotonic() < deadline:
            time.sleep(1.0)
        assert load.poll() is not None, "gpu_load did not finish in time"
        result = load.stop()
        log = f"gpu_load failed (exit={result.exit_code}):\n{(result.stdout or '')[-2000:]}\n{result.stderr or ''}"
        running = _LOAD_RUNNING_RE.search(result.stdout or "")
        assert result.exit_code == 0, log
        assert running, log
        assert "GPU_LOAD_DONE" in result.stdout, log
        assert len(busy) == int(
            running.group(1)
        ), f"gpu_load ran on {running.group(1)} device(s) but amd-smi shows it on GPU(s) {sorted(busy)}"
    finally:
        if load.poll() is None:
            load.stop()

    after: dict[int, list[dict]] = {}
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        after = _busy(_gpu_processes(target_executor, amd_smi_binary, ld_path, reserved_gpus))
        if not after:
            break
        time.sleep(1.0)
    assert not after, f"amd-smi still lists a process on the reserved GPU(s) after gpu_load exited: {after}"


# --- Monitor against metric without a workload ------------------------------------

_MONITOR_VS_METRIC = {
    "AMDSMI_monitor_without_workload": "monitor --json",
    "AMDSMI_monitor_without_workload_with_arguments": "monitor -ptumndevr --json",
}
# monitor --json field -> path to the same reading in the GPU's metric --json record
_METRIC_PATHS = {
    "power_usage": ("power", "socket_power"),
    "hotspot_temperature": ("temperature", "hotspot"),
    "memory_temperature": ("temperature", "mem"),
    "gfx_clk": ("clock", "gfx_0", "clk"),
    "mem_clock": ("clock", "mem_0", "clk"),
    "gfx": ("usage", "gfx_activity"),
    "mem": ("usage", "umc_activity"),
    "single_bit_ecc": ("ecc", "total_correctable_count"),
    "double_bit_ecc": ("ecc", "total_uncorrectable_count"),
    "pcie_replay": ("pcie", "replay_count"),
    "vram_used": ("mem_usage", "used_vram"),
    "vram_total": ("mem_usage", "total_vram"),
}


def _dig(record, path: tuple[str, ...]):
    for key in path:
        if not isinstance(record, dict):
            return "N/A"
        record = record.get(key, "N/A")
    return record


def _reading(value) -> float | None:
    """A monitor or metric value as a number (MB converted to GB, one decimal), or None for N/A."""
    number, unit = (value.get("value"), str(value.get("unit", ""))) if isinstance(value, dict) else (value, "")
    if not has_value(number):
        return None
    try:
        reading = float(number)
    except (TypeError, ValueError) as exc:
        raise AssertionError(f"reading {value!r} is not a number") from exc
    return round(reading / 1024, 1) if unit.upper() == "MB" else reading


# On gfx115x APUs amd-smi metric reports these as N/A while amd-smi monitor reads a value.
_APU_METRIC_NA_FIELDS = frozenset({"hotspot_temperature", "gfx_clk", "mem_clock"})


@pytest.mark.runtime.fast
@pytest.mark.parametrize("subtest", sorted(_MONITOR_VS_METRIC))
def test_amdsmi_bm_monitor_vs_metric(
    target_executor, amd_smi_binary: str, ld_path: dict, gpu_arch: str | None, reserved_gpus: list[int], subtest: str
):
    """Without a workload, ``amd-smi monitor`` values match ``amd-smi metric`` on the reserved GPU(s).

    Both run with ``-g`` for the GPU(s) reserved for the test, so work on other GPUs
    does not count. A value that is ``N/A`` in one must be ``N/A`` in the other, and other values may
    differ by at most 10 (W, C, MHz, %, GB or a count). ``metric`` is read before and
    after ``monitor``, and a monitor value may sit anywhere within 10 of the range the
    two metric readings span, so a reading that is still settling (power right after a
    GPU load) does not count as a disagreement. An idle GPU's clock can still move by
    more than that between two calls, so the comparison runs up to three times and a
    field fails only if it disagrees in every run. On gfx115x APUs, ``metric`` reporting
    ``hotspot_temperature``, ``gfx_clk`` or ``mem_clock`` as ``N/A`` where ``monitor`` has a
    value is a known amd-smi issue and reports as xfail; any other disagreement fails.
    """
    apu = (gpu_arch or "").startswith("gfx115")
    gpus = _gpu_option(reserved_gpus)
    args = f"{_MONITOR_VS_METRIC[subtest]} {gpus}"

    def metric_snapshot() -> dict:
        doc = json.loads(run_amd_smi(target_executor, amd_smi_binary, ld_path, f"metric --json {gpus}"))
        return {record.get("gpu"): record for record in gpu_records(doc)}

    def compare() -> tuple[dict[tuple, str], list[str]]:
        before = metric_snapshot()
        monitor: dict = {}
        for row in gpu_records(json.loads(run_amd_smi(target_executor, amd_smi_binary, ld_path, args))):
            monitor.setdefault(row.get("gpu"), row)
        after = metric_snapshot()
        assert monitor, f"amd-smi {args} lists no GPU"
        assert (
            set(monitor) == set(before) == set(after) == set(reserved_gpus)
        ), f"amd-smi {args} lists GPUs {sorted(monitor)}, metric --json {gpus} lists {sorted(before)}"
        problems: dict[tuple, str] = {}
        known = []
        compared = 0
        for gpu, row in sorted(monitor.items()):
            for field, path in _METRIC_PATHS.items():
                if field not in row:
                    continue
                compared += 1
                shown = _reading(row[field])
                readings = [_reading(_dig(snap[gpu], path)) for snap in (before, after)]
                numbers = [value for value in readings if value is not None]
                agrees = (
                    not numbers if shown is None else bool(numbers) and min(numbers) - 10 <= shown <= max(numbers) + 10
                )
                if not agrees:
                    message = (
                        f"GPU {gpu} {field}: monitor {row[field]} vs metric "
                        f"{_dig(before[gpu], path)} before and {_dig(after[gpu], path)} after"
                    )
                    if apu and field in _APU_METRIC_NA_FIELDS and shown is not None and not numbers:
                        known.append(message)
                    else:
                        problems[(gpu, field)] = message
        assert compared, f"amd-smi {args} prints none of the fields metric reports"
        return problems, known

    problems, known = compare()
    for _ in range(2):
        if not problems:
            break
        again, known = compare()
        problems = {key: again[key] for key in problems if key in again}
    assert not problems, f"amd-smi {args} disagrees with metric --json in three runs:\n" + "\n".join(
        list(problems.values()) + known
    )
    if known:
        pytest.xfail("amd-smi metric reports N/A where amd-smi monitor has a value on this APU: " + "; ".join(known))


# --- Monitor subtests under a workload (weekly) -----------------------------------

# name -> (arguments after "monitor -qt", per_gpu, to_file, format rule)
_MONITOR_WORKLOAD = {
    f"AMDSMI_monitor_qt{'_gpu' if per_gpu else ''}{suffix}_workload": (args, per_gpu, to_file, rule)
    for per_gpu in (False, True)
    for suffix, args, to_file, rule in (
        ("", "", False, "table"),
        ("_json", "--json", False, "json"),
        ("_csv", "--csv", False, "csv2"),
        ("_file", "", True, "table_any"),
        ("_file_json", "--json", True, "json"),
        ("_file_csv", "--csv", True, "csv2"),
        ("_w", "-w 1 -W 11", False, "watch"),
        ("_w_json", "--json -w 1 -W 11", False, "watch"),
        ("_w_csv", "--csv -w 1 -W 11", False, "watch"),
        ("_w_file", "-w 1 -W 11", True, "log"),
        ("_w_file_json", "-w 1 --json -W 11", True, "json_stamps"),
        ("_w_file_csv", "-w 1 --csv -W 11", True, "csv2"),
    )
}


@pytest.mark.ci.weekly
@pytest.mark.runtime.medium
@pytest.mark.parametrize("subtest", sorted(_MONITOR_WORKLOAD))
def test_amdsmi_bm_monitor_workload(
    target_executor,
    amd_smi_binary: str,
    ld_path: dict,
    gpu_arch: str | None,
    gpu_load_binary: str,
    reserved_gpus: list[int],
    subtest: str,
):
    """Run one ``amd-smi monitor -qt`` subtest with ``gpu_load`` running on the reserved GPU(s).

    The reserved GPU(s) must be idle before ``gpu_load`` starts; other GPUs may run
    work. The output must pass the format rule of the subtest without a workload and
    show the PID that ``amd-smi process`` reports for ``gpu_load`` on the reserved
    GPU(s); the ``--gpu`` forms must show it only for the GPUs it runs on. amd-smi
    prints ``N/A`` for process names in a container, so the PID identifies the workload.
    """
    args, per_gpu, to_file, rule = _MONITOR_WORKLOAD[subtest]
    ngpus = count_gpus(target_executor, amd_smi_binary, ld_path)
    busy = _busy(_gpu_processes(target_executor, amd_smi_binary, ld_path, reserved_gpus))
    assert not busy, f"the reserved GPU(s) {sorted(busy)} already run a process: {busy}"
    rows = _mon_rows(gpu_arch)
    # Long enough for every run of the subtest.
    load = _start_gpu_load(target_executor, gpu_load_binary, ld_path, 30 + 12 * (ngpus if per_gpu else 1))
    try:
        busy = _wait_for_load(target_executor, amd_smi_binary, ld_path, load, reserved_gpus)
        pid = str(next(info.get("pid") for infos in busy.values() for info in infos))
        with _temp_dir(target_executor, "amdsmi_monitor_load") as tmp_dir:
            for gpu in range(ngpus) if per_gpu else [None]:
                command, out = _run_monitor(target_executor, amd_smi_binary, ld_path, tmp_dir, gpu, args, to_file)
                label = f"{subtest}: amd-smi {command}"
                assert _monitor_ok(
                    rule, out, None if per_gpu else ngpus, rows
                ), f"{label} failed the '{rule}' rule:\n{out[-2500:]}"
                shows = re.search(rf"\b{pid}\b", out) is not None
                expected = gpu is None or gpu in busy
                assert shows == expected, (
                    f"{label} {'does not show' if expected else 'shows'} the gpu_load PID {pid} "
                    f"(gpu_load runs on GPU(s) {sorted(busy)}):\n{out[-2500:]}"
                )
    finally:
        if load.poll() is None:
            load.stop()


# --- Flat process view and monitor under a workload (weekly) ----------------------

_FLAT_HEADER_RE = re.compile(r"GPU\s+PID\s+Process\s+Name\s+GTT_MEM\s+VRAM_MEM\s+MEM_USAGE\s+CU\s*%\s+SDMA")
_FLAT_ROW_RE = re.compile(
    r"\|?\s*(\d+)\s+(\d+)\s+(\S+)\s+"
    r"[\d.]+\s*(?:B|KB|MB|GB)\s+[\d.]+\s*(?:B|KB|MB|GB)\s+[\d.]+\s*(?:B|KB|MB|GB)\s+"
    r"(N/A|[\d.]+)\s*%?\s+([\d.]+)\s*(?:us|ms|ns|u)?"
)
_WORKLOAD_VIEWS = {
    "amd_smi_Flat_Process": "",
    "AMDSMI_monitor_with_workload": "monitor --json",
    "AMDSMI_monitor_with_workload_with_arguments": "monitor -ptumndevr --json",
}


def _active_flat_rows(output: str, pid: str) -> list[str]:
    """Flat process rows of ``pid`` that show it on the GPU (CU or SDMA above 0, or its name)."""
    rows = []
    for line in output.splitlines():
        match = _FLAT_ROW_RE.search(line)
        if not match or match.group(2) != pid:
            continue
        cu, sdma = match.group(4), match.group(5)
        if "gpu_load" in match.group(3) or (cu != "N/A" and float(cu) > 0) or float(sdma) > 0:
            rows.append(line.strip())
    return rows


def _assert_flat_process_row(target_executor, amd_smi: str, ld_path: dict, subtest: str, pid: str) -> None:
    """Plain ``amd-smi`` shows an active process row for ``pid`` within three snapshots."""
    out = ""
    for _attempt in range(3):
        out = run_amd_smi(target_executor, amd_smi, ld_path, "")
        if _FLAT_HEADER_RE.search(out) and _active_flat_rows(out, pid):
            return
        time.sleep(2.0)
    raise AssertionError(
        f"{subtest}: amd-smi shows no active process row for gpu_load PID {pid} in three snapshots:\n{out[-2500:]}"
    )


@pytest.mark.ci.weekly
@pytest.mark.runtime.fast
@pytest.mark.parametrize("subtest", sorted(_WORKLOAD_VIEWS))
def test_amdsmi_bm_workload_views(
    target_executor, amd_smi_binary: str, ld_path: dict, gpu_load_binary: str, reserved_gpus: list[int], subtest: str
):
    """Run an amd-smi view subtest while ``gpu_load`` runs on the reserved GPU(s).

    The reserved GPU(s) must be idle before ``gpu_load`` starts; other GPUs may run work.
    ``amd_smi_Flat_Process``: plain ``amd-smi`` prints the process table with an active
    row for the ``gpu_load`` PID within three snapshots.
    ``AMDSMI_monitor_with_workload[_with_arguments]``: ``monitor --json`` taken under
    load differs from ``metric --json`` taken after the load on every GPU ``gpu_load``
    ran on, with GFX activity above 0 under load.
    """
    view = _WORKLOAD_VIEWS[subtest]
    busy = _busy(_gpu_processes(target_executor, amd_smi_binary, ld_path, reserved_gpus))
    assert not busy, f"the reserved GPU(s) {sorted(busy)} already run a process: {busy}"
    load = _start_gpu_load(target_executor, gpu_load_binary, ld_path, _LOAD_SECONDS)
    try:
        busy = _wait_for_load(target_executor, amd_smi_binary, ld_path, load, reserved_gpus)
        if not view:
            pid = str(next(info.get("pid") for infos in busy.values() for info in infos))
            _assert_flat_process_row(target_executor, amd_smi_binary, ld_path, subtest, pid)
            return
        loaded = {
            row.get("gpu"): row
            for row in gpu_records(json.loads(run_amd_smi(target_executor, amd_smi_binary, ld_path, view)))
            if row.get("gpu") in busy
        }
    finally:
        if load.poll() is None:
            load.stop()
    idle = {
        record.get("gpu"): record
        for record in gpu_records(json.loads(run_amd_smi(target_executor, amd_smi_binary, ld_path, "metric --json")))
    }
    problems = []
    for gpu in sorted(busy):
        row = loaded.get(gpu) or {}
        fields = [field for field in _METRIC_PATHS if field in row]
        under_load = [_reading(row[field]) for field in fields]
        after = [_reading(_dig(idle.get(gpu, {}), _METRIC_PATHS[field])) for field in fields]
        if not fields or under_load == after:
            problems.append(f"GPU {gpu}: monitor under load equals metric after it: {under_load}")
        if not (_reading(row.get("gfx", "N/A")) or 0) > 0:
            problems.append(f"GPU {gpu}: monitor shows no GFX activity under load: {row.get('gfx')}")
    assert not problems, f"{subtest}: amd-smi {view}:\n" + "\n".join(problems)
