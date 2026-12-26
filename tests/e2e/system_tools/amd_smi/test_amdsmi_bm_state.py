# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""amd-smi CLI subtests that change GPU settings on a bare-metal host.

Each parametrize id is one amd-smi subtest that runs amd-smi as root to set or reset
a GPU setting: GPU reset, power cap, fan speed, clock limits, power profiles, PTL,
the XGMI per-link power-down policy, process isolation and the node power limit.

Validates:
1. ``test_amdsmi_bm_state``: each set or reset command reports success on every
   physical GPU (or every GPU amd-smi lists, for the fan commands); a power cap above
   MAX_POWER_LIMIT is rejected; a new clock range, XGMI policy, isolation state or PTL
   setting reads back. A subtest skips when amd-smi reports the command as not
   supported. What a subtest changed is put back afterwards, without failing the
   subtest when the restore does not take.
2. ``test_amdsmi_bm_power_profile``: every available power profile except CUSTOM can
   be set while CoralGemm loads the GPUs, and CoralGemm's average GFLOPS is ordered
   COMPUTE > BOOTUP_DEFAULT > POWER_SAVING. CoralGemm (github.com/AMD-HPC/CoralGemm,
   at a pinned commit) is built by a session fixture before any GPU is reserved.

All of them are ``gpu_state.mutating``: the framework skips them unless pytest runs
with ``--gpu-state-mutations=allow``, which belongs on an exclusively reserved host.
Each reserves every GPU on the node, since most of the settings apply to every GPU.
amd-smi runs directly as root, otherwise through ``sudo -n``. amd-smi is judged by what
it prints, not by its exit status. The read-only subtests are in
``test_amdsmi_bm_readonly.py``.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import shlex
import time

import pytest

from tests.e2e.system_tools.amd_smi._amdsmi_cli import SmiHost, gpu_records, merged

_NODE_POWER_LIMIT_ENV = "ROCM_TEST_NODE_POWER_LIMIT"


class _Root:
    """amd-smi with root: directly as root, otherwise through ``sudo -n``."""

    def __init__(self, h: SmiHost):
        self.h = h
        uid = h.executor.run("id -u", timeout=30.0)
        self.prefix = "" if (uid.stdout or "").strip() == "0" else "sudo -n "
        if self.prefix:
            probe = h.executor.run("sudo -n true", timeout=30.0)
            assert probe.ok, "needs root or passwordless sudo: sudo -n true failed"

    def result(self, args: str, timeout: float = 300.0):
        """``amd-smi <args>``; a ``y`` on stdin answers a confirmation prompt."""
        library = shlex.quote(self.h.ld_path["LD_LIBRARY_PATH"])
        return self.h.executor.run(
            f"printf 'y\\n' | {self.prefix}env LD_LIBRARY_PATH={library} {self.h.amd_smi} {args}",
            timeout=timeout,
        )

    def run(self, args: str, timeout: float = 300.0) -> str:
        """stdout and stderr of ``amd-smi <args>``."""
        return merged(self.result(args, timeout))


def _lines_with(output: str, text: str) -> int:
    return sum(text in line for line in output.splitlines())


def _skip_if_all_unsupported(h: SmiHost, output: str, token: str, what: str) -> None:
    """Skip when amd-smi reports ``token`` unsupported for every listed or every physical GPU."""
    count = _lines_with(output, f"{token}: [AMDSMI_STATUS_NOT_SUPPORTED]")
    if count and count in (h.ngpus, len(h.physical)):
        pytest.skip(f"{what} is not supported on this ASIC")


def _gpureset(h: SmiHost, root: _Root) -> None:
    output = root.run("reset --gpureset -g 0", timeout=600.0)
    if "GPU_RESET: [AMDSMI_STATUS_NOT_SUPPORTED]" in output:
        pytest.skip("GPU reset is not supported on this ASIC")
    assert "GPU_RESET: Successfully reset" in output, output[-2000:]


def _gpuresetall(h: SmiHost, root: _Root) -> None:
    output = root.run("reset --gpureset -g all", timeout=max(300.0, 35.0 * len(h.physical)))
    _skip_if_all_unsupported(h, output, "GPU_RESET", "GPU reset")
    done = _lines_with(output, "GPU_RESET: Successfully reset")
    assert done == len(h.physical), f"{done} of {len(h.physical)} physical GPUs reset:\n{output[-3000:]}"


def _idle(h: SmiHost, gpu: int) -> bool:
    """No process with CU occupancy or GFX usage on ``gpu``."""
    for block in gpu_records(json.loads(h.stdout(f"monitor -g {gpu} -q --json"))):
        for proc in block.get("process_list", []):
            info = proc.get("process_info", {}) if isinstance(proc, dict) else {}
            if not isinstance(info, dict) or "pid" not in info:
                continue
            cu = info.get("cu_occupancy", {})
            try:
                if float(cu.get("value", 0) if isinstance(cu, dict) else cu) > 0:
                    return False
            except (TypeError, ValueError):
                pass
            usage = info.get("usage", {})
            gfx = usage.get("gfx", {}) if isinstance(usage, dict) else {}
            if re.search(r"[1-9]", str(gfx.get("value", gfx) if isinstance(gfx, dict) else gfx)):
                return False
    return True


def _power_limits(h: SmiHost, gpu: int) -> tuple[int, int]:
    """MAX_POWER_LIMIT and SOCKET_POWER_LIMIT (MAX_POWER_LIMIT when not shown) of ``gpu``."""
    output = h.text(f"static --limit -g {gpu}")
    max_power = re.search(r"\s*MAX_POWER_LIMIT\s*:\s*(\d+)\s*W", output)
    assert max_power, f"GPU {gpu}: no MAX_POWER_LIMIT in amd-smi static --limit:\n{output[-2000:]}"
    socket = re.search(r"\s*SOCKET_POWER_LIMIT\s*:\s*(\d+)\s*W", output)
    return int(max_power.group(1)), int(socket.group(1)) if socket else int(max_power.group(1))


def _ppt0(h: SmiHost) -> str:
    """amd-smi before ROCm 7.11 names the power-cap sensor."""
    return "" if h.rocm_version >= (7, 11) else "ppt0 "


_POWERCAP_OK_RE = r"PPT0 power cap is already set to|Successfully set PPT0 power cap to|Successfully reset power cap to"


def _set_powercap(h: SmiHost, root: _Root) -> None:
    for gpu in h.physical:
        max_power, socket = _power_limits(h, gpu)
        assert _idle(h, gpu), f"GPU {gpu} is busy; the power cap is changed only on an idle GPU"
        setting = max_power - 20 if socket == max_power else max_power
        for step in (f"set -g {gpu} --power-cap {_ppt0(h)}{setting}", f"reset -g {gpu} --power-cap"):
            output = root.run(step)
            if "POWERCAP: [AMDSMI_STATUS_NOT_SUPPORTED]" in output:
                pytest.skip("Setting the power cap is not supported on this ASIC")
            assert re.search(_POWERCAP_OK_RE, output), f"GPU {gpu}: amd-smi {step}:\n{output[-2000:]}"


def _power_cap_above_max(h: SmiHost, root: _Root) -> None:
    low = r"\d+W" if h.navi else r"\dW"
    for gpu in h.physical:
        max_power, _socket = _power_limits(h, gpu)
        assert _idle(h, gpu), f"GPU {gpu} is busy; the power cap is changed only on an idle GPU"
        output = root.run(f"set -g {gpu} --power-cap {_ppt0(h)}{max_power + 20}")
        if "POWERCAP: [AMDSMI_STATUS_NOT_SUPPORTED]" in output:
            pytest.skip("Setting the power cap is not supported on this ASIC")
        if re.search(rf"Power cap must be between {low} and \d+W", output):
            continue
        if "Successfully set PPT0 power cap to" in output:
            reset = root.run(f"reset -g {gpu} --power-cap")
            pytest.fail(
                f"GPU {gpu}: a power cap of {max_power + 20} W, above MAX_POWER_LIMIT {max_power} W, "
                f"was accepted (reset: {reset.strip()[-300:]})"
            )
        pytest.fail(f"GPU {gpu}: set --power-cap {max_power + 20}:\n{output[-2000:]}")


def _set_fan_speed(h: SmiHost, root: _Root) -> None:
    try:
        output = root.run("set --fan 100%")
        _skip_if_all_unsupported(h, output, "FAN", "Setting the fan speed")
        done = _lines_with(output, "Successfully set")
        assert done > 0, f"no GPU set:\n{output[-2000:]}"
        assert done in (h.ngpus, len(h.physical)), f"{done} GPUs set:\n{output[-2000:]}"
    finally:
        root.run("reset --fans")


def _reset_fan_speed(h: SmiHost, root: _Root) -> None:
    output = root.run("reset --fans")
    _skip_if_all_unsupported(h, output, "RESET_FANS", "Resetting the fans")
    done = _lines_with(output, "Successfully reset")
    assert done > 0, f"no GPU reset:\n{output[-2000:]}"
    assert done in (h.ngpus, len(h.physical)), f"{done} GPUs reset:\n{output[-2000:]}"


def _set_mclk(h: SmiHost, root: _Root) -> None:
    clock = gpu_records(json.loads(h.stdout("static -C --json -g 0")))[0]["clock"]["mem"]
    level0 = int(clock["frequency_levels"]["Level 0"]["value"])
    output = root.run(f"set -L mclk max {level0 + 100} -g 0")
    if "AMDSMI_STATUS_NOT_SUPPORTED" in output:
        pytest.skip("Setting the memory clock is not supported on this ASIC")
    assert "CLK_LIMIT: Successfully changed" in output, output[-2000:]
    output = root.run("reset --clocks -g 0")
    assert "CLOCKS: Successfully reset" in output, f"reset --clocks -g 0 (check the memory clock):\n{output[-2000:]}"


_GFX_RANGE_RE = re.compile(
    r"CLOCK:[\n\s\w:]+GFX_0:[\n\s\w:]+?MIN_CLK[:\s]*(\d+)\s*MHz[\n\s\w:]+?MAX_CLK[:\s]*(\d+)\s*MHz"
)
_GPU_GFX_RANGE_RE = re.compile(
    r"GPU[\s:]*(\d+)[\n\s\w:]+CLOCK:[\n\s\w:]+GFX_0:[\n\s\w:]+?MIN_CLK[:\s]*(\d+)\s*MHz[\n\s\w:]+?MAX_CLK[:\s]*(\d+)\s*MHz"
)


def _set_gfx_clock(h: SmiHost, root: _Root) -> None:
    assert re.search(r"-L[,\s]+--clk-limit", h.text("set -h")), "amd-smi set has no -L/--clk-limit"
    root.run("reset --clocks")
    default = _GFX_RANGE_RE.findall(h.text("metric -c -g all"))
    if not default:
        pytest.skip("amd-smi metric -c shows no GFX MIN_CLK/MAX_CLK on this ASIC")
    low, high = int(default[0][0]) + 100, int(default[0][1]) - 100
    problems = []
    try:
        output = root.run(f"set -g all -L sclk min {low}")
        if f"CLK_LIMIT: Successfully changed min of sclk to {low}" not in output:
            problems.append(f"set -g all -L sclk min {low}:\n{output[-1000:]}")
        output = root.run(f"set -g all -L sclk max {high}")
        if f"CLK_LIMIT: Successfully changed max of sclk to {high}" not in output:
            problems.append(f"set -g all -L sclk max {high}:\n{output[-1000:]}")
        problems += [
            f"GPU {gpu}: GFX_0 range {lo}-{hi} MHz, not {low}-{high}"
            for gpu, lo, hi in _GPU_GFX_RANGE_RE.findall(h.text("metric -c -g all"))
            if (int(lo), int(hi)) != (low, high)
        ]
    finally:
        root.run("reset --clocks")
    if not _GFX_RANGE_RE.findall(h.text("metric -c -g all")) and not problems:
        pytest.skip("amd-smi metric -c shows no GFX MIN_CLK/MAX_CLK after reset --clocks on this ASIC")
    assert not problems, "\n".join(problems)


_PLPD_RE = re.compile(r"XGMI_PLPD\s*:\s*\n(?:[^\n:]+:\s*\d+\s*\n)*\s*CURRENT_ID\s*:\s*(\d+)")


def _xgmi_plpd(h: SmiHost, root: _Root) -> None:
    before = {gpu: _PLPD_RE.search(h.text(f"static -g {gpu}")) for gpu in h.physical}
    try:
        for gpu in h.physical:
            output = root.run(f"set --xgmi-plpd 2 -g {gpu}")
            if re.search(r"(not supported)|(N/A)|AMDSMI_STATUS_NOT_SUPPORTED", output):
                pytest.skip("XGMI PLPD is not supported on this ASIC")
            assert "Successful" in output, f"GPU {gpu}: set --xgmi-plpd 2:\n{output[-2000:]}"
            policy = re.search(r"power down policy to(?: id)? (\d+)", output)
            assert policy, f"GPU {gpu}: no policy id in:\n{output[-2000:]}"
            current = _PLPD_RE.search(root.run(f"static -g {gpu}"))
            assert current, f"GPU {gpu}: amd-smi static shows no XGMI_PLPD CURRENT_ID"
            assert current.group(1) == policy.group(
                1
            ), f"GPU {gpu}: static shows XGMI_PLPD CURRENT_ID {current.group(1)}, not {policy.group(1)}"
    finally:
        for gpu, match in before.items():
            if match and match.group(1) != "2":
                root.run(f"set --xgmi-plpd {match.group(1)} -g {gpu}")


def _isolation_ok(h: SmiHost, state: str) -> bool:
    """``static -R`` shows ``state`` for every GPU this test can use."""
    states, gpu = {}, None
    for line in h.text("static -R").splitlines():
        header = re.search(r"GPU:\s+(\d+)", line) or re.search(r"GPU\s+(\d+):", line)
        if header:
            gpu = int(header.group(1))
        found = re.search(r"PROCESS_ISOLATION:\s+(\w+)", line)
        if found and gpu is not None:
            states[gpu] = found.group(1)
    return bool(h.owned) and all(states.get(gpu) == state for gpu in h.owned)


def _isolation(h: SmiHost, root: _Root) -> None:
    gpus = " ".join(map(str, h.owned))
    was_enabled = _isolation_ok(h, "Enabled")
    try:
        disabled = _isolation_ok(h, "Disabled")
        if not disabled:
            root.run(f"set -g {gpus} -R 0")
            disabled = _isolation_ok(h, "Disabled")
        enabled = False
        if disabled:
            output = root.run(f"set -g {gpus} -R 1")
            if "AMDSMI_STATUS_NOT_SUPPORTED" in output or "AMDSMI_STATUS_NO_PERM" in output:
                root.run(f"set -g {gpus} -R 0")
                pytest.skip("Setting process isolation is not supported or not permitted here")
            enabled = _isolation_ok(h, "Enabled")
        cleaned = root.run(f"reset -l -g {gpus}")
        cleaned_all = cleaned.count("CLEAN_LOCAL_DATA: Successfully clean GPU local data") == len(h.owned)
        root.run(f"set -g {gpus} -R 0")
        disabled_after = _isolation_ok(h, "Disabled")
        assert enabled, "process isolation does not read Enabled on every GPU after set -R 1"
        assert cleaned_all, f"reset -l did not clean every GPU:\n{cleaned[-2000:]}"
        assert disabled_after, "process isolation does not read Disabled on every GPU after set -R 0"
    finally:
        if was_enabled:
            root.run(f"set -g {gpus} -R 1")


def _selected_alone(config: pytest.Config) -> bool:
    """The subtest was picked by ``-k`` or a node id rather than run with the whole suite."""
    return bool(config.getoption("keyword", "")) or any("::" in str(arg) for arg in config.args)


def _node_power_management(h: SmiHost, root: _Root, config: pytest.Config) -> None:
    limit = (os.environ.get(_NODE_POWER_LIMIT_ENV) or "").strip()
    if not limit:
        message = (
            f"{_NODE_POWER_LIMIT_ENV} is not set; set it to the node power limit in watts programmed "
            "through the SMC to check amd-smi node -p against it"
        )
        if _selected_alone(config):
            pytest.fail(message)
        pytest.skip(message)
    assert limit.isdigit(), f"{_NODE_POWER_LIMIT_ENV}={limit!r} is not a whole number of watts"
    output = root.run("node -p")
    value = (re.search(r"LIMIT:\s*(\S+)", output) or [None, "N/A"])[1]
    status = (re.search(r"STATUS:\s*(\S+)", output) or [None, "N/A"])[1]
    expected = int(limit) - 400
    shown = (
        f"amd-smi node -p: STATUS {status}, LIMIT {value}; expected ENABLED and "
        f"{expected} (the SMC limit {limit} minus 400)\n{output[-2000:]}"
    )
    assert status == "ENABLED", shown
    assert value.isdigit(), shown
    assert int(value) > 0, shown
    assert int(value) == expected, shown


# field of amd-smi static -l --json -> amd-smi set option
_PTL_FLAGS = {"ptl_format": "--ptl-format", "ptl_state": "--ptl-status"}


def _ptl_values(root: _Root, field: str) -> dict[int, str]:
    records = gpu_records(json.loads(root.result("static -l --json").stdout or ""))
    values = {record.get("gpu"): str((record.get("limit") or {}).get(field)) for record in records}
    assert values, "amd-smi static -l --json lists no GPU"
    assert "None" not in values.values(), f"amd-smi static -l --json has no limit.{field}: {values}"
    return values


def _restore_ptl(root: _Root, original: dict[str, dict[int, str]]) -> None:
    """Set each GPU's PTL format and then its PTL state back; the format goes first, while PTL is on."""
    for field, flag in _PTL_FLAGS.items():
        groups: dict[str, list[str]] = {}
        for gpu, value in original[field].items():
            if value not in ("N/A", "None", ""):
                groups.setdefault({"Enabled": "1", "Disabled": "0"}.get(value, value), []).append(str(gpu))
        for setting, gpus in groups.items():
            root.run(f"set -g {' '.join(gpus)} {flag} {setting}")


def _ptl_enabled(root: _Root) -> None:
    """Turn PTL on where it is off, the precondition both PTL subtests need."""
    if not any(state.lower() == "disabled" for state in _ptl_values(root, "ptl_state").values()):
        return
    result = root.result("set --ptl-status 1")
    assert result.exit_code == 0, f"set --ptl-status 1 exited {result.exit_code}:\n{merged(result)}"
    assert "Successfully set" in merged(result), f"set --ptl-status 1:\n{merged(result)}"
    states = _ptl_values(root, "ptl_state")
    assert not any(state.lower() == "disabled" for state in states.values()), f"PTL does not enable: {states}"


def _ptl_status(h: SmiHost, root: _Root) -> None:
    original = {field: _ptl_values(root, field) for field in _PTL_FLAGS}
    try:
        _ptl_enabled(root)
        states = _ptl_values(root, "ptl_state")
        assert all(state == "Enabled" for state in states.values()), f"default PTL status {states}, not Enabled"
        for status, want in (("0", "Disabled"), ("1", "Enabled")):
            output = root.run(f"set --ptl-status {status}")
            assert "Successfully set" in output, f"set --ptl-status {status}:\n{output[-2000:]}"
            states = _ptl_values(root, "ptl_state")
            assert all(state == want for state in states.values()), f"PTL status {states}, not {want}"
    finally:
        _restore_ptl(root, original)


def _ptl_format(h: SmiHost, root: _Root) -> None:
    original = {field: _ptl_values(root, field) for field in _PTL_FLAGS}
    try:
        _ptl_enabled(root)
        formats = _ptl_values(root, "ptl_format")
        assert all(
            value in ("F8,VECTOR", "VECTOR,F8") for value in formats.values()
        ), f"default PTL format is {formats}, not F8,VECTOR"
        for pair in itertools.combinations(["I8", "F16", "BF16", "F32", "F64", "F8", "VECTOR"], 2):
            wanted = ",".join(pair)
            output = root.run(f"set --ptl-format {wanted}")
            assert re.search(
                r"Successfully set|format is already", output
            ), f"set --ptl-format {wanted}:\n{output[-2000:]}"
            formats = _ptl_values(root, "ptl_format")
            assert all(value == wanted for value in formats.values()), f"PTL format {formats}, not {wanted}"
    finally:
        _restore_ptl(root, original)


def _vram_gb(h: SmiHost) -> int:
    record = gpu_records(json.loads(h.stdout("static --vram --json -g 0")))[0]
    size = (record.get("vram") or {}).get("size", {})
    return round(int(size.get("value", 0) if isinstance(size, dict) else size) / 1024)


def _gemm_args(h: SmiHost) -> str:
    """FP64 GEMMs sized to fill the VRAM of a 24 GB or 32 GB GPU, run for 300 s."""
    batch = {24: "12", 32: "16"}[_vram_gb(h)]
    return f"R_64F R_64F R_64F R_64F OP_N OP_T 8640 8640 8640 8640 8640 8640 {batch} 300"


def _set_profile(root: _Root, profile: str) -> None:
    output = root.run(f"set -P {profile}")
    assert "PROFILE: Successfully set power profile to" in output, f"set -P {profile}:\n{output[-2000:]}"


def _power_profile_set_get_workload(h: SmiHost, root: _Root, gemm: str) -> None:
    library = shlex.quote(h.ld_path["LD_LIBRARY_PATH"])
    load = h.executor.start_background(f"exec env LD_LIBRARY_PATH={library} {shlex.quote(gemm)} {_gemm_args(h)}")
    try:
        time.sleep(5)
        profiles = gpu_records(json.loads(h.stdout("static -o --json")))[0]["profile"]["available_profiles"]
        for profile in profiles:
            if profile != "CUSTOM":
                _set_profile(root, profile)
    finally:
        load.stop()
        root.run("reset --profile")


def _power_profile_perf_comparison(h: SmiHost, root: _Root, gemm: str) -> None:
    library = shlex.quote(h.ld_path["LD_LIBRARY_PATH"])
    gflops = {}
    try:
        for profile in ("BOOTUP_DEFAULT", "COMPUTE", "POWER_SAVING"):
            _set_profile(root, profile)
            run = h.executor.run(f"env LD_LIBRARY_PATH={library} {shlex.quote(gemm)} {_gemm_args(h)}", timeout=1800.0)
            rates = [float(line.split()[0]) for line in (run.stdout or "").splitlines()[1:] if line.split()]
            assert rates, f"CoralGemm under {profile} printed no rate:\n{merged(run)[-2000:]}"
            gflops[profile] = sum(rates) / len(rates)
    finally:
        root.run("reset --profile")
    assert (
        gflops["COMPUTE"] > gflops["BOOTUP_DEFAULT"] > gflops["POWER_SAVING"]
    ), f"average GFLOPS not ordered COMPUTE > BOOTUP_DEFAULT > POWER_SAVING: {gflops}"


def _xgmi_plpd_asic(h: SmiHost) -> str | None:
    if (h.mi300 and not h.mi300a) or h.mi350 or h.is_product("MI250X"):
        return None
    return "runs on MI250X, MI300 discrete GPUs (not MI300A) and MI350 only"


def _mi350(h: SmiHost) -> str | None:
    return None if h.mi350 else "runs on MI350 only"


def _mi308(h: SmiHost) -> str | None:
    return None if h.is_product("MI308X") else "runs on MI308X only"


def _not_gfx1030_to_gfx1198(h: SmiHost) -> str | None:
    return "does not run on gfx1030 to gfx1198" if 0x1030 <= h.isa < 0x1199 else None


def _not_navi(h: SmiHost) -> str | None:
    return "does not run on Navi (gfx1030 to gfx1198, gfx1200, gfx1201)" if h.navi else None


# name -> (skip reason for this host or None, check)
_STATE = {
    "AMDSMI_gpureset": (None, _gpureset),
    "AMDSMI_gpuresetall": (None, _gpuresetall),
    "AMDSMI_set_powercap": (None, _set_powercap),
    "AMDSMI_power_cap_above_max": (None, _power_cap_above_max),
    "AMDSMI_set_fan_speed": (None, _set_fan_speed),
    "AMDSMI_reset_fan_speed": (None, _reset_fan_speed),
    "AMDSMI_set_mclk": (_not_navi, _set_mclk),
    "amd_smi_set_gfx_clock": (_not_gfx1030_to_gfx1198, _set_gfx_clock),
    "AMDSMI_xgmi_plpd": (_xgmi_plpd_asic, _xgmi_plpd),
    "amd_smi_isolation": (None, _isolation),
    "AMDSMI_node_power_management": (_mi350, _node_power_management),
    "AMDSMI_ptl_status": (_mi308, _ptl_status),
    "AMDSMI_ptl_format": (_mi308, _ptl_format),
}
# name -> check, run with the CoralGemm binary
_POWER_PROFILE = {
    "AMDSMI_power_profile_set_get_workload": _power_profile_set_get_workload,
    "AMDSMI_power_profile_perf_comparison": _power_profile_perf_comparison,
}


@pytest.mark.gpu_state.mutating
@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count("ALL")
@pytest.mark.runtime.medium
@pytest.mark.parametrize("subtest", sorted(_STATE))
def test_amdsmi_bm_state(request: pytest.FixtureRequest, smi_host: SmiHost, subtest: str):
    """Run one amd-smi subtest that changes a GPU setting, and put back what it changed.

    ``AMDSMI_node_power_management`` needs ``ROCM_TEST_NODE_POWER_LIMIT`` set to the node
    power limit in watts programmed through the SMC; without it the subtest skips when it
    runs with the whole suite and fails when picked alone (``-k`` or a node id). amd-smi
    needs root or passwordless sudo.
    """
    gate, check = _STATE[subtest]
    reason = gate(smi_host) if gate else None
    if reason:
        pytest.skip(f"{subtest} {reason}")
    if subtest == "AMDSMI_node_power_management":
        check(smi_host, _Root(smi_host), request.config)
    else:
        check(smi_host, _Root(smi_host))


@pytest.mark.gpu_state.mutating
@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count("ALL")
@pytest.mark.runtime.medium
@pytest.mark.parametrize("subtest", sorted(_POWER_PROFILE))
def test_amdsmi_bm_power_profile(smi_host: SmiHost, coral_gemm_binary: str, subtest: str):
    """Run one power-profile subtest with CoralGemm, and reset the power profile.

    ``AMDSMI_power_profile_set_get_workload`` sets every available power profile except
    CUSTOM while CoralGemm runs. ``AMDSMI_power_profile_perf_comparison`` runs CoralGemm
    for 300 s under BOOTUP_DEFAULT, COMPUTE and POWER_SAVING and needs the average GFLOPS
    ordered COMPUTE > BOOTUP_DEFAULT > POWER_SAVING. Both run on 24 GB and 32 GB GPUs
    only, where the GEMM batch fills the VRAM. amd-smi needs root or passwordless sudo.
    """
    if _vram_gb(smi_host) not in (24, 32):
        pytest.skip(f"{subtest} runs on 24 GB and 32 GB GPUs only")
    _POWER_PROFILE[subtest](smi_host, _Root(smi_host), coral_gemm_binary)
