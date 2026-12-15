# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Read-only amd-smi CLI subtests on a bare-metal host.

Each parametrize id is one amd-smi subtest. None of them changes a GPU setting; the
subtests that do are in ``test_amdsmi_bm_state.py``. amd-smi is judged by what it
prints, never by its exit status (except where a subtest says so).

Validates:
1. ``test_amdsmi_bm_readonly``: the text output of ``list``, ``static``, ``metric`` and
   ``firmware`` shows the subtest's fields under every GPU's ``GPU: N`` header;
   ``--json`` output parses (non-empty and with no ``error`` where the subtest checks
   it); ``--csv`` output has more than one line and one column count (the ``gpu`` table
   of ``static`` and ``metric``); ``--file`` applies the same rule to the file; the watch
   forms print more than one timestamp for ``--watch_time=3``, three per GPU for
   ``--iterations=3`` and at least 10 for ``-W 11``. ``AMDSMI_process`` and its watch
   forms need no running process on the GPUs this test can use; other GPUs may be busy.
2. ``test_amdsmi_bm_monitor``: the 24 ``AMDSMI_monitor_qt*`` subtests without a workload
   print the process table with an idle or busy row per GPU, two CSV column counts,
   JSON, at least 10 timestamps for the watch runs and the watch-log format for watch
   runs written with ``--file``; the ``--gpu`` forms run for every GPU this test can use.
3. ``test_amdsmi_bm_crosscheck``: amd-smi agrees with rocminfo on the graphics version,
   reports every version, DPM levels, the PLDM bundle, board voltage, NUMA affinity,
   ``metric -c`` / ``-P`` values, XGMI link counters and the passthrough platform, and
   ``amd-smi metric`` finishes within 3 s (7 s on a partitioned GPU), on the ASICs each
   subtest runs on.
4. ``test_amdsmi_bm_monitor_vs_metric``: without a workload, ``monitor --json`` values of
   every physical GPU match ``metric`` read after it (power within max(15 W, 25 %),
   other values within 10, N/A only where both show N/A).
5. ``test_amdsmi_bm_workload``: with an RVS GST sgemm on the first GPU this test can use,
   ``amd-smi process`` shows a process, ``monitor --json`` differs from ``metric`` read
   after the load, plain ``amd-smi`` shows an active process row and the 24
   ``AMDSMI_monitor_qt*_workload`` subtests show the RVS process. RVS runs from
   ``rvs_binary`` (installed with ROCm, or built from ROCmValidationSuite).

A GPU this test can use is one rocminfo shows under the test's visible-devices mask,
matched to amd-smi by PCI bus, device and function. Bad pages are checked read-only:
no subtest injects RAS errors, because retired pages stay until an operator clears them.
"""

from __future__ import annotations

from collections.abc import Callable
import json
import random
import re
import time

import pytest

from tests.e2e.system_tools.amd_smi import _amdsmi_rules as rules
from tests.e2e.system_tools.amd_smi._amdsmi_cli import (
    RvsWorkload,
    SmiHost,
    gpu_records,
    gpu_sections,
    has_value,
    merged,
)

# A check returns whether the subtest passed and the output to show when it did not.
_Result = tuple[bool, str]
_Check = Callable[[SmiHost, str], _Result]

_LIST_FIELDS = {
    "BDF": r"\s*BDF:\s.*",
    "UUID": r"\s*UUID:\s.*",
    "KFD_ID": r"\s*KFD_ID:\s+\d+",
    "NODE_ID": r"\s*NODE_ID:\s*\d+",
    "PARTITION_ID": r"\s*PARTITION_ID:\s*\d+",
}
_STATIC_FIELDS = {"ASIC": r"\s*ASIC:", "BUS": r"\s*BUS:", "IFWI": r"\s*IFWI:"}
_ASIC_FIELDS = {
    "SUBSYSTEM_ID": r"\s*SUBSYSTEM_ID:\s+0x\w+",
    "TARGET_GRAPHICS_VERSION": r"\s*TARGET_GRAPHICS_VERSION:\s+gfx\w+",
}
_METRIC_FIELDS = {"TEMPERATURE": r"\s*TEMPERATURE:", "POWER": r"\s*POWER:"}
_OVERDRIVE_FIELDS = {
    "OVERDRIVE": r"\bOVERDRIVE:\s*(\w\/A|\d+)\s*\%?",
    "MEM_OVERDRIVE": r"\s*MEM_OVERDRIVE:\s*(\w\/A|\d+)\s*\%?",
}
_FW_FIELDS = {"FW_VERSION": r"\s+FW_VERSION:\s+\d+"}
_IDLE_FIELDS = {"PROCESS_INFO": r"\s*PROCESS_INFO:\s*No running processes detected\s*"}
_VERSION_RE = r"AMDSMI Tool:\s\d+.\d+.\d+.*\sAMDSMI Library version:\s\d+.\d+.\d+.*"


def _fields(command: str, fields: dict[str, str], owned: bool = False) -> _Check:
    def check(h: SmiHost, _tmp: str) -> _Result:
        out = h.text(command)
        return rules.every_gpu_has(out, h.ngpus, fields, h.owned if owned else None), out

    return check


def _json(command: str, no_error: bool, timeout: float = 300.0) -> _Check:
    def check(h: SmiHost, _tmp: str) -> _Result:
        try:
            result = h.result(command, timeout=timeout)
        except TimeoutError:
            return False, f"amd-smi {command} did not finish in {timeout:.0f} s"
        out = merged(result)
        return rules.json_ok(result.stdout or "", out if no_error else None), out

    return check


def _csv(command: str, no_error: bool = False) -> _Check:
    def check(h: SmiHost, _tmp: str) -> _Result:
        result = h.result(command)
        out = merged(result)
        return (not no_error or "error" not in out) and rules.csv_uniform(result.stdout or ""), out

    return check


def _gpu_csv(command: str, metric: bool = False) -> _Check:
    def check(h: SmiHost, _tmp: str) -> _Result:
        table = rules.gpu_csv_table(h.stdout(command))
        return (rules.csv_uniform(table, strip_brackets=True) if metric else rules.csv_rows_uniform(table)), table

    return check


def _from_file(command: str, judge: Callable[[SmiHost, str], bool]) -> _Check:
    def check(h: SmiHost, tmp: str) -> _Result:
        path = f"{tmp}/out.txt"
        h.result(f"{command} --file={path}")
        out = h.read_file(path)
        return out != "" and judge(h, out), out

    return check


def _watch(command: str) -> _Check:
    def check(h: SmiHost, _tmp: str) -> _Result:
        out = h.text(command)
        return rules.watch_ok(out), out

    return check


def _stamped(command: str, stamp: str, per_gpu_count: bool, fields: dict[str, str], owned: bool) -> _Check:
    """More than one timestamp (or three per GPU), and the fields per GPU."""

    def check(h: SmiHost, _tmp: str) -> _Result:
        out = h.text(command)
        count = rules.timestamps(out, stamp, re.I if stamp == "TIMESTAMP" else 0)
        stamped = count == 3 * h.ngpus if per_gpu_count else count > 1
        return stamped and rules.every_gpu_has(out, h.ngpus, fields, h.owned if owned else None), out

    return check


def _regex(command: str, pattern: str) -> _Check:
    def check(h: SmiHost, _tmp: str) -> _Result:
        out = h.text(command)
        return re.search(pattern, out) is not None, out

    return check


def _badpages_csv(h: SmiHost, _tmp: str) -> _Result:
    out = h.stdout("bad-pages --csv")
    return rules.badpages_csv_ok(out), out


_SUBTESTS: dict[str, _Check] = {
    "AMDSMI_version": _regex("version", _VERSION_RE),
    "AMDSMI_list": _fields("list", _LIST_FIELDS),
    "AMDSMI_list_json": _json("list --json", no_error=True),
    "AMDSMI_list_csv": _csv("list --csv", no_error=True),
    "AMDSMI_static": _fields("static", _STATIC_FIELDS),
    "AMDSMI_static_asic": _fields("static --asic", _ASIC_FIELDS),
    "AMDSMI_static_json": _json("static --json", no_error=True, timeout=45.0),
    "AMDSMI_static_csv": _gpu_csv("static --csv"),
    "AMDSMI_static_file": _from_file("static", lambda h, out: rules.every_gpu_has(out, h.ngpus, _STATIC_FIELDS)),
    "AMDSMI_static_json_file": _from_file("static --json", lambda h, out: rules.json_ok(out, out)),
    "AMDSMI_static_csv_file": _from_file(
        "static --csv", lambda h, out: rules.csv_rows_uniform(rules.gpu_csv_table(out))
    ),
    "AMDSMI_metric": _fields("metric", _METRIC_FIELDS),
    "AMDSMI_metric_overdrive": _fields("metric --overdrive", _OVERDRIVE_FIELDS),
    "AMDSMI_metric_json": _json("metric --json", no_error=False),
    "AMDSMI_metric_csv": _gpu_csv("metric --csv", metric=True),
    "AMDSMI_metric_watch1": _watch("metric --watch=1 -W 11"),
    "AMDSMI_metric_watch1_watchtime3": _stamped(
        "metric --watch=1 --watch_time=3", "TIMESTAMP", False, _METRIC_FIELDS, owned=False
    ),
    "AMDSMI_metric_watch1_iterations3": _stamped(
        "metric --watch=1 --iterations=3", "TIMESTAMP", True, _METRIC_FIELDS, owned=False
    ),
    "AMDSMI_metric_watch1_json": _watch("metric --watch=1 --json -W 11"),
    "AMDSMI_process": _fields("process", _IDLE_FIELDS, owned=True),
    "AMDSMI_process_json": _json("process --json", no_error=True),
    "AMDSMI_process_csv": _csv("process --csv", no_error=True),
    "AMDSMI_process_watch1": _watch("process --watch=1 --json -W 11"),
    "AMDSMI_process_watch1_watchtime3": _stamped(
        "process --watch=1 --watch_time=3", r"TIMESTAMP:\s+\d+", False, _IDLE_FIELDS, owned=True
    ),
    "AMDSMI_process_watch1_iterations3": _stamped(
        "process --watch=1 --iterations=3", r"TIMESTAMP:\s+\d+", True, _IDLE_FIELDS, owned=True
    ),
    "AMDSMI_process_watch1_json": _watch("process --watch=1 --json -W 11"),
    "AMDSMI_process_watch1_csv": _watch("process --watch=1 --csv -W 11"),
    "AMDSMI_firmware": _fields("firmware", _FW_FIELDS),
    "AMDSMI_firmware_json": _json("firmware --json", no_error=False),
    "AMDSMI_firmware_csv": _csv("firmware --csv"),
    "AMDSMI_badpages_json": _json("bad-pages --json", no_error=True),
    "AMDSMI_badpages_csv": _badpages_csv,
}


@pytest.mark.runtime.fast
@pytest.mark.parametrize("subtest", sorted(_SUBTESTS))
def test_amdsmi_bm_readonly(smi_host: SmiHost, smi_tmp_dir: str, subtest: str):
    """Run one read-only amd-smi subtest and apply its pass rule."""
    passed, out = _SUBTESTS[subtest](smi_host, smi_tmp_dir)
    assert passed, f"{subtest} failed:\n{out[-2500:]}"


# --- Monitor subtests without a workload -------------------------------------------


def _mon(args: str, per_gpu: bool, judge: Callable[[SmiHost, str], bool], to_file: str = "", retry: bool = True):
    """``monitor -qt`` with ``args`` (``{gpu}`` and ``{file}`` filled in) for all GPUs or each GPU this test can use.

    ``to_file`` is the option that writes the output to a file (``--file={file}``).
    """

    def check(h: SmiHost, tmp: str) -> _Result:
        for gpu in h.owned if per_gpu else [None]:
            path = f"{tmp}/mon_{gpu}.txt"
            command = f"monitor -qt {args}".format(gpu=gpu, file=path).strip()
            if to_file:
                h.result(command)
                out = h.read_file(path) if retry else h.cat(path)
                if retry and out == "":
                    return False, f"amd-smi {command} wrote nothing"
            else:
                result = h.result(command)
                out = result.stdout or "" if "--json" in args or "--csv" in args else merged(result)
            if not judge(h, out):
                return False, f"amd-smi {command}:\n{out}"
        return True, ""

    return check


def _json_doc(_h: SmiHost, out: str) -> bool:
    return rules.json_ok(out)


def _two_counts(_h: SmiHost, out: str) -> bool:
    return rules.csv_two_counts(out)


def _watch_rule(_h: SmiHost, out: str) -> bool:
    return rules.watch_ok(out)


def _log_rule(h: SmiHost, out: str) -> bool:
    return rules.monitor_log_ok(out, h.navi)


def _json_stamps(_h: SmiHost, out: str) -> bool:
    return rules.timestamps(out, "timestamp", re.I) > 10


_MONITOR: dict[str, _Check] = {
    "AMDSMI_monitor_qt": _mon("", False, lambda h, out: rules.monitor_table_ok(out, h.ngpus, h.navi)),
    "AMDSMI_monitor_qt_json": _mon("--json", False, _json_doc),
    "AMDSMI_monitor_qt_csv": _mon("--csv", False, _two_counts),
    "AMDSMI_monitor_qt_file": _mon(
        "--file={file}", False, lambda h, out: rules.monitor_table_ok(out, h.ngpus, h.navi), to_file="file"
    ),
    "AMDSMI_monitor_qt_file_json": _mon("--json --file={file}", False, _json_doc, to_file="file", retry=False),
    "AMDSMI_monitor_qt_file_csv": _mon("--file={file} --csv", False, _two_counts, to_file="file", retry=False),
    "AMDSMI_monitor_qt_w": _mon("-w 1 -W 11", False, _watch_rule),
    "AMDSMI_monitor_qt_w_json": _mon("--json -w 1 -W 11", False, _watch_rule),
    "AMDSMI_monitor_qt_w_csv": _mon("-w 1 --csv -W 11", False, _watch_rule),
    "AMDSMI_monitor_qt_w_file": _mon("-w 1 --file={file} -W 11", False, _log_rule, to_file="file"),
    "AMDSMI_monitor_qt_w_file_json": _mon("-w 1 --json --file={file} -W 11", False, _json_stamps, to_file="file"),
    "AMDSMI_monitor_qt_w_file_csv": _mon(
        "-w 1 --file={file} --csv -W 11", False, _two_counts, to_file="file", retry=False
    ),
    "AMDSMI_monitor_qt_gpu": _mon("--gpu {gpu}", True, lambda h, out: rules.monitor_table_ok(out, 1, h.navi)),
    "AMDSMI_monitor_qt_gpu_json": _mon("--gpu {gpu} --json", True, _json_doc),
    "AMDSMI_monitor_qt_gpu_csv": _mon("--gpu {gpu} --csv", True, _two_counts),
    "AMDSMI_monitor_qt_gpu_file": _mon(
        "--gpu {gpu} --file={file}", True, lambda h, out: rules.monitor_table_ok(out, None, h.navi), to_file="file"
    ),
    "AMDSMI_monitor_qt_gpu_file_json": _mon("--gpu {gpu} --file={file} --json", True, _json_doc, to_file="file"),
    "AMDSMI_monitor_qt_gpu_file_csv": _mon("--gpu {gpu} --file={file} --csv", True, _two_counts, to_file="file"),
    "AMDSMI_monitor_qt_gpu_w": _mon("--gpu {gpu} -w 1 -W 11", True, _watch_rule),
    "AMDSMI_monitor_qt_gpu_w_json": _mon("--gpu {gpu} -w 1 --json -W 11", True, _watch_rule),
    "AMDSMI_monitor_qt_gpu_w_csv": _mon("--gpu {gpu} -w 1 --csv -W 11", True, _watch_rule),
    "AMDSMI_monitor_qt_gpu_w_file": _mon("-w 1 --gpu {gpu} --file={file} -W 11", True, _log_rule, to_file="file"),
    "AMDSMI_monitor_qt_gpu_w_file_json": _mon(
        "--gpu {gpu} -w 1 --file={file} --json -W 11", True, _json_stamps, to_file="file"
    ),
    "AMDSMI_monitor_qt_gpu_w_file_csv": _mon(
        "--gpu {gpu} -w 1 --file={file} --csv -W 11", True, _two_counts, to_file="file"
    ),
}


@pytest.mark.runtime.medium
@pytest.mark.parametrize("subtest", sorted(_MONITOR))
def test_amdsmi_bm_monitor(smi_host: SmiHost, smi_tmp_dir: str, subtest: str):
    """Run one ``amd-smi monitor -qt`` subtest without a workload and apply its format rule."""
    passed, out = _MONITOR[subtest](smi_host, smi_tmp_dir)
    assert passed, f"{subtest} failed: {out[-2500:]}"


# --- Cross-checks and ASIC-specific subtests ----------------------------------------

_DRIVER_VERSION_PREFIX = (
    r"AMDSMI Tool:\s\d+.\d+.\d+.*\sAMDSMI Library version:\s\d+.\d+.\d+.*"
    r"\sROCm version:\s\d+.\d+.\d+\s.*\samdgpu version:\s"
)
_DRIVER_VERSION_RE = _DRIVER_VERSION_PREFIX + r"\d+.\d+.\d+.*"
# The in-box amdgpu driver of an APU reports no version.
_APU_DRIVER_VERSION_RE = _DRIVER_VERSION_PREFIX + r"(?:\d+.\d+.\d+|N/A).*"


def _gfx_version(h: SmiHost, _tmp: str) -> _Result:
    targets = "\n".join(line for line in h.text("static --asic").splitlines() if "target" in line.lower())
    versions = re.findall(r"TARGET_GRAPHICS_VERSION:\s*(\S+)", targets)
    library_path = h.ld_path["LD_LIBRARY_PATH"]
    rocminfo = h.executor.run(
        f"env LD_LIBRARY_PATH='{library_path}' {h.rock_dir.rstrip('/')}/bin/rocminfo", timeout=300.0
    )
    gfx_lines = [line for line in merged(rocminfo).splitlines() if "gfx" in line.lower() and "amdgcn" not in line]
    names = re.findall(r"Name:\s*(\S+)", "\n".join(gfx_lines))
    return versions == names, f"amd-smi TARGET_GRAPHICS_VERSION {versions}, rocminfo {names}"


def _driver_version(h: SmiHost, _tmp: str) -> _Result:
    outs = [h.text("version"), h.text("version -g")]
    pattern = _APU_DRIVER_VERSION_RE if h.apu else _DRIVER_VERSION_RE
    return all(re.search(pattern, out) for out in outs), "\n".join(outs)


def _passthrough(h: SmiHost, _tmp: str) -> _Result:
    out = h.text("-h" if h.rocm_version >= (7, 0) else "")
    if re.search(r"Platform:\s+Linux\s+Baremetal\s", out, re.IGNORECASE):
        pytest.skip("amd-smi reports Platform: Linux Baremetal; the subtest checks passthrough guests")
    return re.search(r"Platform:\s+Linux\s+Guest\s+\(Passthrough\)", out, re.IGNORECASE) is not None, out


def _gpu0_clock(h: SmiHost, args: str) -> tuple[dict, str]:
    out = h.stdout(args)
    records = gpu_records(json.loads(out))
    assert records, f"amd-smi {args} lists no GPU:\n{out[-2500:]}"
    return records[0]["clock"], out


def _static_clock(h: SmiHost, _tmp: str) -> _Result:
    clock, out = _gpu0_clock(h, "static --clock --json")
    levels = [rules.clock_levels_ok(clock.get(domain)) for domain in ("soc", "sys", "mem")]
    levels = [level for level in levels if level is not None]
    return bool(levels) and all(levels), out


def _static_clock_soc(h: SmiHost, _tmp: str) -> _Result:
    clock, out = _gpu0_clock(h, "static --clock SOC --json")
    level = rules.clock_levels_ok(clock.get("soc"))
    if level is None:
        pytest.skip("GPU 0 reports no SOC clock domain, current level or level-0 frequency")
    return level, out


def _metric_values(flag: str, allow_na: bool = False) -> _Check:
    """Every field of ``metric <flag>`` on each physical GPU has a value; MIN_CLK <= MAX_CLK per clock.

    With ``allow_na``, N/A (a field the GPU does not support) is not a failure.
    """

    def check(h: SmiHost, _tmp: str) -> _Result:
        out = h.text(f"metric {flag}")
        sections = {gpu: text for gpu, text in gpu_sections(out).items() if gpu in h.physical}
        if not sections:
            return False, f"amd-smi metric {flag} printed no physical GPU section:\n{out}"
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
                    if not allow_na:
                        problems.append(f"GPU {gpu} {domain} {key}: {value.strip()!r}")
                elif key in ("MIN_CLK", "MAX_CLK"):
                    clocks.setdefault(domain, {})[key] = int(value.split()[0])
            problems += [
                f"GPU {gpu} {name}: MIN_CLK {pair['MIN_CLK']} > MAX_CLK {pair['MAX_CLK']}"
                for name, pair in clocks.items()
                if len(pair) == 2 and pair["MIN_CLK"] > pair["MAX_CLK"]
            ]
        return not problems, "\n".join(problems)

    return check


def _pldm(h: SmiHost, _tmp: str) -> _Result:
    out = h.text("firmware")
    return rules.pldm_ok(out), out


def _vddboard(h: SmiHost, _tmp: str) -> _Result:
    out = h.text("metric --voltage")
    sections = gpu_sections(out)
    readings = {gpu: re.findall(r"VDDBOARD:\s+(\S+)", sections.get(gpu, "")) for gpu in range(h.ngpus)}
    bad = {gpu: values for gpu, values in readings.items() if not values or not all(map(has_value, values))}
    return not bad, f"GPU(s) without a VDDBOARD reading: {bad}\n{out}"


def _affinity(field: str) -> _Check:
    def check(h: SmiHost, _tmp: str) -> _Result:
        out = h.stdout("static --numa --json")
        problems = rules.affinity_ok(gpu_records(json.loads(out)), field)
        return not problems, "\n".join(problems) or out

    return check


def _xgmi_custom_gpus(h: SmiHost, _tmp: str) -> _Result:
    if len(h.physical) < 2:
        pytest.skip("needs two physical GPUs")
    if rules.link_type(h.stdout("topology --link-type --csv")) != "XGMI":
        pytest.skip("needs GPUs joined by XGMI")
    first, second = random.sample(h.physical, 2)
    out = h.stdout(f"xgmi -g {first} {second} --csv")
    problems = rules.xgmi_csv_problems(out)
    return not problems, "\n".join(problems) or out


def _metric_time(h: SmiHost, _tmp: str) -> _Result:
    partition = h.text("static --partition")
    compute = re.search(r"(?:ACCELERATOR|COMPUTE)_PARTITION:\s*(SPX|DPX|TPX|QPX|CPX)", partition)
    memory = re.search(r"MEMORY_PARTITION:\s*(\w+)", partition)
    unpartitioned = bool(compute and memory) and compute.group(1) == "SPX" and memory.group(1) == "NPS1"
    budget = 3 if unpartitioned else 7
    start = time.perf_counter()
    result = h.result("metric")
    seconds = time.perf_counter() - start
    if result.exit_code != 0 or not merged(result):
        return False, f"amd-smi metric did not run (exit {result.exit_code}):\n{merged(result)}"
    return seconds <= budget, f"amd-smi metric took {seconds:.2f} s, over {budget} s"


def _mi3xx(h: SmiHost) -> str | None:
    return None if h.mi300 or h.mi350 else "runs on MI300 (gfx942) and MI350 (gfx950) only"


def _pldm_asic(h: SmiHost) -> str | None:
    return None if (h.mi300 and not h.mi300a) or h.mi350 else "runs on MI300 discrete GPUs and MI350 only"


def _mi300x(h: SmiHost) -> str | None:
    return None if h.is_product("MI300X") else "runs on MI300X only"


def _not_mi300x_mi325x(h: SmiHost) -> str | None:
    return "does not run on MI300X or MI325X" if h.is_product("MI300X") or h.is_product("MI325X") else None


# name -> (skip reason for this host or None, check)
_CROSSCHECKS: dict[str, tuple[Callable[[SmiHost], str | None] | None, _Check]] = {
    "amd_smi_gfxVersion": (None, _gfx_version),
    "amdsmi_GPU_driver_version": (None, _driver_version),
    "AMDSMI_detect_PassThrough": (None, _passthrough),
    "AMDSMI_static_clock": (None, _static_clock),
    "AMDSMI_static_clock_SOC": (None, _static_clock_soc),
    "AMDSMI_metric_c": (_not_mi300x_mi325x, _metric_values("-c")),
    # PCIe fields a GPU does not support read N/A (bandwidth on gfx950, every field on an APU).
    "AMDSMI_metric_P": (_not_mi300x_mi325x, _metric_values("-P", allow_na=True)),
    "amdsmi_PLDM": (_pldm_asic, _pldm),
    "amd_smi_voltage_vddboard": (_mi300x, _vddboard),
    "AMDSMI_cpu_affinity": (_mi3xx, _affinity("cpu_affinity")),
    "AMDSMI_socket_affinity": (_mi3xx, _affinity("socket_affinity")),
    "AMDSMI_xgmi_custom_gpus": (None, _xgmi_custom_gpus),
    "AMDSMI_metric_time": (_mi3xx, _metric_time),
}


@pytest.mark.runtime.fast
@pytest.mark.parametrize(
    "subtest",
    [
        # rocminfo must see every GPU amd-smi lists.
        (
            pytest.param(name, marks=[pytest.mark.hw.multi_gpu, pytest.mark.gpu_count("ALL")])
            if name == "amd_smi_gfxVersion"
            else name
        )
        for name in sorted(_CROSSCHECKS)
    ],
)
def test_amdsmi_bm_crosscheck(smi_host: SmiHost, smi_tmp_dir: str, subtest: str):
    """Run one amd-smi cross-check or ASIC-specific subtest."""
    gate, check = _CROSSCHECKS[subtest]
    reason = gate(smi_host) if gate else None
    if reason:
        pytest.skip(f"{subtest} {reason}")
    passed, out = check(smi_host, smi_tmp_dir)
    assert passed, f"{subtest} failed:\n{out[-2500:]}"


# --- Monitor against metric ---------------------------------------------------------


def _metric_readings(h: SmiHost, gpu: int) -> dict[str, str] | None:
    """The monitor fields read from the ``metric`` sub-options of one GPU, as ``value unit`` text."""
    try:
        power = re.search(r"SOCKET_POWER:\s*(.*)", h.text(f"metric -g {gpu} --power")).group(1)
        doc = json.loads(h.stdout(f"metric -g {gpu} --temp --json"))
        temp = gpu_records(doc)[0]["temperature"]
        usage = h.text(f"metric -g {gpu} --usage")
        clocks = h.text(f"metric -g {gpu} --clock").splitlines()
        after_level0 = [line for i, line in enumerate(clocks) if "_0" in line or (i and "_0" in clocks[i - 1])]
        clk = [m.group(1) for m in (re.search(r"^CLK:\s*(.*)", line.strip()) for line in after_level0) if m]
        ecc = h.text(f"metric -g {gpu} --ecc")
        pcie = h.text(f"metric -g {gpu} --pcie")
        memory = h.text(f"metric -g {gpu} --mem-usage")
        return {
            "gpu": str(gpu),
            "power_usage": power,
            "hotspot_temperature": f"{temp['hotspot']['value']} {temp['hotspot']['unit']}",
            "memory_temperature": f"{temp['mem']['value']} {temp['mem']['unit']}",
            "gfx": re.search(r"GFX_ACTIVITY:\s*(.*)", usage).group(1),
            "gfx_clk": clk[0],
            "mem": re.search(r"UMC_ACTIVITY:\s*(.*)", usage).group(1),
            "mem_clock": clk[1],
            "single_bit_ecc": re.search(r"TOTAL_CORRECTABLE_COUNT:\s*(.*)", ecc).group(1),
            "double_bit_ecc": re.search(r"TOTAL_UNCORRECTABLE_COUNT:\s*(.*)", ecc).group(1),
            "pcie_replay": re.search(r"REPLAY_COUNT:\s*(.*)", pcie).group(1),
            "vram_used": re.search(r"USED_VRAM:\s*(.*)", memory).group(1),
            "vram_total": re.search(r"TOTAL_VRAM:\s*(.*)", memory).group(1),
        }
    except (AttributeError, ValueError, IndexError, KeyError, TypeError):
        return None


_MONITOR_VS_METRIC = {
    "AMDSMI_monitor_without_workload": "monitor --json",
    "AMDSMI_monitor_without_workload_with_arguments": "monitor -ptumndevr --json",
}
_MONITOR_VS_METRIC_READS = 3


@pytest.mark.runtime.fast
@pytest.mark.parametrize("subtest", sorted(_MONITOR_VS_METRIC))
def test_amdsmi_bm_monitor_vs_metric(smi_host: SmiHost, subtest: str):
    """Without a workload, ``monitor --json`` of every physical GPU matches ``metric`` read after it.

    Idle values move between the two reads, so the pair is read up to 3 times; one agreeing pair passes.
    """
    h = smi_host
    if h.apu:
        pytest.skip(f"{subtest}: amd-smi metric --clock has no CLK values on an APU")
    command = _MONITOR_VS_METRIC[subtest]
    problems: list[str] = []
    for _ in range(_MONITOR_VS_METRIC_READS):
        data = json.loads(h.stdout(command))
        metrics = {gpu: _metric_readings(h, gpu) for gpu in h.physical}
        unread = [gpu for gpu, values in metrics.items() if not values]
        assert not unread, f"{subtest}: cannot read amd-smi metric of GPU(s) {unread}"
        problems = []
        for gpu in h.physical:
            shown = rules.monitor_values(data[gpu], rules.METRIC_KEYS)
            problems += [f"GPU {gpu} {p}" for p in rules.monitor_matches_metric(shown, metrics[gpu])]
        if not problems:
            return
    pytest.fail(
        f"{subtest}: amd-smi {command} disagrees with metric in {_MONITOR_VS_METRIC_READS} reads (last read):\n"
        + "\n".join(problems)
    )


# --- Subtests under an RVS workload --------------------------------------------------


def _load(w: RvsWorkload, commands: list[str], snapshot: bool, gpu: int | None = None) -> list[str]:
    paths = w.capture(commands, gpu=gpu, snapshot=snapshot)
    assert paths is not None, "the RVS GST workload cannot be set up on the first GPU this test can use"
    return paths


def _process_with_workload(w: RvsWorkload) -> _Result:
    h = w.host
    timed, counted, plain = (
        h.cat(path)
        for path in _load(w, ["process --watch=1 --watch_time=3", "process --watch=1 --iterations=3", "process"], True)
    )
    stamped = rules.timestamps(timed) > 1 or rules.timestamps(counted) == 3 * h.ngpus
    fields = {"NAME": r"\sNAME:.*", "PID": r"PID:\s+\d+", "MEMORY_USAGE": r"\s+MEMORY_USAGE:"}
    return stamped and rules.any_gpu_has(plain, h.ngpus, fields), plain


def _monitor_with_workload(args: str, workload_gpu_only: bool) -> Callable[[RvsWorkload], _Result]:
    """``monitor`` under load differs from ``metric`` read after it (every physical GPU, or the loaded one)."""

    def check(w: RvsWorkload) -> _Result:
        h = w.host
        gpu = None
        if workload_gpu_only:
            gpu = next((g for g in h.physical if g in h.owned), h.owned[0] if h.owned else None)
            assert gpu is not None, "no GPU to run the workload on"
        out = h.read_file(_load(w, [f"monitor {args}"], True, gpu)[0])
        if out == "":
            return False, "amd-smi monitor wrote nothing under load"
        data = json.loads(out)
        problems = []
        for target in [gpu] if workload_gpu_only else h.physical:
            metric = _metric_readings(h, target)
            if not metric:
                return False, f"cannot read amd-smi metric of GPU {target}"
            item = next((e for e in data if isinstance(e, dict) and str(e.get("gpu")) == str(target)), None)
            if workload_gpu_only and item is None:
                return False, f"GPU {target} is not in the monitor output:\n{out}"
            item = item if workload_gpu_only else data[target]
            shown = rules.monitor_values(item, metric)
            monitored = [shown[key] for key in metric if key in shown]
            read = [metric[key] for key in metric if key in shown]
            if monitored == read:
                problems.append(f"GPU {target}: monitor under load {monitored} equals metric after it")
        return not problems, "\n".join(problems)

    return check


def _flat_process(w: RvsWorkload) -> _Result:
    if w.host.rocm_version < (7, 0):
        pytest.skip("the flat process table needs ROCm 7.0 or later")
    out = ""
    for _attempt in range(3):
        paths = w.capture([""], snapshot=True, poll_cmd="", active=rules.flat_process_active)
        assert paths is not None, "the RVS GST workload cannot be set up on the first GPU this test can use"
        out = w.host.cat(paths[0])
        if out and rules.flat_process_ok(out):
            return True, out
    return False, out


def _qt(args: str, snapshot: bool, judge: Callable[[SmiHost, str], bool], retry: bool = True):
    def check(w: RvsWorkload) -> _Result:
        h = w.host
        path = _load(w, [f"monitor -qt {args}".strip()], snapshot)[0]
        out = h.read_file(path) if retry else h.cat(path)
        return out != "" and judge(h, out), out

    return check


def _qt_gpu(args: str, snapshot: bool, judge: Callable[[SmiHost, str, int], bool], retry: bool = True):
    """``monitor -qt --gpu N`` for every GPU this test can use, all at once; the first one runs RVS."""

    def check(w: RvsWorkload) -> _Result:
        h = w.host
        paths = _load(w, [f"monitor -qt --gpu {gpu} {args}".strip() for gpu in h.owned], snapshot)
        for index, path in enumerate(paths):
            out = h.read_file(path) if retry else h.cat(path)
            if out == "" or not judge(h, out, index):
                return False, f"GPU {h.owned[index]}:\n{out}"
        return True, ""

    return check


def _qt_gpu_each(args: str, judge: Callable[[str], bool]):
    """For each GPU this test can use in turn, RVS on that GPU while ``monitor`` writes a watch file."""

    def check(w: RvsWorkload) -> _Result:
        h = w.host
        for gpu in h.owned:
            paths = w.capture([f"monitor {args.format(gpu=gpu)} --file"], gpu=gpu, snapshot=False)
            assert paths is not None, f"the RVS GST workload cannot be set up on GPU {gpu}"
            out = h.cat(paths[0])
            if not judge(out):
                return False, f"GPU {gpu}:\n{out}"
        return True, ""

    return check


def _rvs_watch(_h: SmiHost, out: str) -> bool:
    return rules.watch_ok(out, rvs_check=True)


def _rvs_log(h: SmiHost, out: str) -> bool:
    return rules.monitor_log_ok(out, h.navi, workload=True)


def _per_gpu_snapshot(h: SmiHost, out: str, index: int) -> bool:
    if index == 0:
        return rules.watch_ok(out, rvs_check=True)
    return rules.monitor_log_ok(out, h.navi, workload=False, snapshot=True)


def _per_gpu_file(h: SmiHost, out: str, index: int) -> bool:
    return rules.monitor_log_ok(out, h.navi, workload=index == 0, snapshot=True)


def _per_gpu_watch(_h: SmiHost, out: str, index: int) -> bool:
    return rules.watch_ok(out, rvs_check=index == 0)


_WORKLOAD: dict[str, Callable[[RvsWorkload], _Result]] = {
    "AMDSMI_process_with_workload": _process_with_workload,
    "AMDSMI_monitor_with_workload": _monitor_with_workload("--json", workload_gpu_only=False),
    "AMDSMI_monitor_with_workload_with_arguments": _monitor_with_workload("-ptumndevr --json", workload_gpu_only=True),
    "amd_smi_Flat_Process": _flat_process,
    "AMDSMI_monitor_qt_workload": _qt("", True, _rvs_watch),
    "AMDSMI_monitor_qt_json_workload": _qt("--json", True, _json_doc),
    "AMDSMI_monitor_qt_csv_workload": _qt("--csv", True, _two_counts, retry=False),
    "AMDSMI_monitor_qt_file_workload": _qt("--file", True, _rvs_watch),
    "AMDSMI_monitor_qt_file_json_workload": _qt("--json --file", True, _json_doc),
    "AMDSMI_monitor_qt_file_csv_workload": _qt("--csv --file", True, _two_counts),
    "AMDSMI_monitor_qt_w_workload": _qt("-w 1 -W 11", False, _rvs_watch),
    "AMDSMI_monitor_qt_w_json_workload": _qt("--json -w 1 -W 11", False, _rvs_watch),
    "AMDSMI_monitor_qt_w_csv_workload": _qt("--csv -w 1 -W 11", False, _rvs_watch),
    "AMDSMI_monitor_qt_w_file_workload": _qt("-w 1 -W 11 --file", False, _rvs_log),
    "AMDSMI_monitor_qt_w_file_json_workload": _qt("-w 1 -W 11 --json --file", False, _rvs_watch),
    "AMDSMI_monitor_qt_w_file_csv_workload": _qt("-w 1 -W 11 --csv --file", False, _two_counts),
    "AMDSMI_monitor_qt_gpu_workload": _qt_gpu("", True, _per_gpu_snapshot, retry=False),
    "AMDSMI_monitor_qt_gpu_json_workload": _qt_gpu("--json", True, lambda h, out, i: rules.json_ok(out)),
    "AMDSMI_monitor_qt_gpu_csv_workload": _qt_gpu("--csv", True, lambda h, out, i: rules.csv_two_counts(out)),
    "AMDSMI_monitor_qt_gpu_file_workload": _qt_gpu("--file", True, _per_gpu_file),
    "AMDSMI_monitor_qt_gpu_file_json_workload": _qt_gpu("--json --file", True, lambda h, out, i: rules.json_ok(out)),
    "AMDSMI_monitor_qt_gpu_file_csv_workload": _qt_gpu(
        "--csv --file", True, lambda h, out, i: rules.csv_two_counts(out)
    ),
    "AMDSMI_monitor_qt_gpu_w_workload": _qt_gpu("-w 1 -W 11", False, _per_gpu_watch),
    "AMDSMI_monitor_qt_gpu_w_json_workload": _qt_gpu("-w 1 -W 11 --json", False, _per_gpu_watch),
    "AMDSMI_monitor_qt_gpu_w_csv_workload": _qt_gpu("-w 1 -W 11 --csv", False, _per_gpu_watch),
    "AMDSMI_monitor_qt_gpu_w_file_workload": _qt_gpu_each("-qt -w 1 -W 11 --gpu {gpu}", rules.monitor_text_file_loaded),
    "AMDSMI_monitor_qt_gpu_w_file_json_workload": _qt_gpu_each(
        "-qt -w 1 -W 11 --gpu {gpu} --json", rules.monitor_json_file_loaded
    ),
    "AMDSMI_monitor_qt_gpu_w_file_csv_workload": _qt_gpu_each(
        "-mvqtpu -w 1 -W 11 -g {gpu} --csv", rules.monitor_csv_file_loaded
    ),
}


@pytest.mark.runtime.medium
@pytest.mark.parametrize("subtest", sorted(_WORKLOAD))
def test_amdsmi_bm_workload(rvs_workload: RvsWorkload, subtest: str):
    """Run one amd-smi subtest with an RVS GST sgemm loading a GPU this test can use."""
    passed, out = _WORKLOAD[subtest](rvs_workload)
    assert passed, f"{subtest} failed:\n{out[-2500:]}"
