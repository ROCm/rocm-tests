# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""amd-smi CLI subtests that change GPU settings on a bare-metal host.

Each parametrize id is one amd-smi subtest that runs amd-smi as root to set or reset
a GPU setting: GPU reset, power cap, fan speed, clock limits, power profiles, PTL,
the XGMI per-link power-down policy, process isolation and the node power limit.

Validates:
1. ``test_amdsmi_bm_state``: each set or reset command reports success (a power cap
   above MAX_POWER_LIMIT must be rejected), the new setting reads back where amd-smi
   shows it, and the subtest puts back what it changed; the XGMI policy, process
   isolation, PTL settings and GFX clock range must read back as they were before.
2. ``test_amdsmi_bm_power_profile``: every available power profile except CUSTOM can
   be set while CoralGemm loads the GPUs, and CoralGemm's average GFLOPS is ordered
   COMPUTE > BOOTUP_DEFAULT > POWER_SAVING. CoralGemm (github.com/AMD-HPC/CoralGemm,
   at a pinned commit) is built by a session fixture before any GPU is reserved.

All of them are ``gpu_state.mutating``: the framework skips them unless pytest runs
with ``--gpu-state-mutations=allow``, which belongs on an exclusively reserved host.
Each reserves every GPU on the node, since most of the settings apply to every GPU.
amd-smi runs directly as root, otherwise through ``sudo -n``. Subtests whose amd-smi
command reports ``AMDSMI_STATUS_NOT_SUPPORTED`` skip. The read-only subtests are in
``test_amdsmi_bm_readonly.py``.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import shlex

import pytest

from tests.e2e.system_tools.amd_smi._amdsmi_cli import (
    SmiTarget,
    gpu_records,
    gpu_sections,
    has_value,
    physical_gpus,
    smi_target,
)

_NODE_POWER_LIMIT_ENV = "ROCM_TEST_NODE_POWER_LIMIT"


class _Root:
    """amd-smi with root: directly as root, otherwise through ``sudo -n``."""

    def __init__(self, t: SmiTarget):
        self.t = t
        uid = t.executor.run("id -u", timeout=30.0)
        self.prefix = "" if (uid.stdout or "").strip() == "0" else "sudo -n "
        if self.prefix:
            probe = t.executor.run("sudo -n true", timeout=30.0)
            assert probe.ok, "needs root or passwordless sudo: sudo -n true failed"

    def run(self, args: str, timeout: float = 300.0) -> str:
        """Output of ``amd-smi <args>``; a ``y`` on stdin answers a confirmation prompt."""
        library = shlex.quote(self.t.ld_path["LD_LIBRARY_PATH"])
        result = self.t.executor.run(
            f"printf 'y\\n' | {self.prefix}env LD_LIBRARY_PATH={library} {self.t.amd_smi} {args}",
            timeout=timeout,
        )
        return (result.stdout or "") + (result.stderr or "")


def _skip_unsupported(output: str, token: str, what: str) -> None:
    if f"{token}: [AMDSMI_STATUS_NOT_SUPPORTED]" in output:
        pytest.skip(f"{what} is not supported on this ASIC")


def _gpureset(t: SmiTarget, root: _Root) -> None:
    output = root.run("reset --gpureset -g 0", timeout=600.0)
    _skip_unsupported(output, "GPU_RESET", "GPU reset")
    assert "GPU_RESET: Successfully reset" in output, output[-2000:]


def _gpuresetall(t: SmiTarget, root: _Root) -> None:
    physical = physical_gpus(t)
    listed = t.gpu_count()
    output = root.run("reset --gpureset -g all", timeout=max(300.0, 35.0 * len(physical)))
    if output.count("GPU_RESET: [AMDSMI_STATUS_NOT_SUPPORTED]") == listed:
        pytest.skip("GPU reset is not supported on this ASIC")
    done = output.count("GPU_RESET: Successfully reset")
    assert done == len(physical), f"{done} of {len(physical)} GPUs reset:\n{output[-3000:]}"


def _power_limit(t: SmiTarget, gpu: int, name: str) -> int | None:
    match = re.search(rf"\s*{name}\s*:\s*(\d+)\s*W", t.smi(f"static --limit -g {gpu}"))
    return int(match.group(1)) if match else None


def _idle(t: SmiTarget, gpu: int) -> bool:
    """No process with CU occupancy or GFX usage on ``gpu``."""
    for block in gpu_records(json.loads(t.smi(f"monitor -g {gpu} -q --json"))):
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
            gfx = (info.get("usage") or {}).get("gfx", {})
            if re.search(r"[1-9]", str(gfx.get("value", gfx) if isinstance(gfx, dict) else gfx)):
                return False
    return True


def _set_powercap(t: SmiTarget, root: _Root) -> None:
    for gpu in physical_gpus(t):
        max_power = _power_limit(t, gpu, "MAX_POWER_LIMIT")
        assert max_power, f"GPU {gpu}: no MAX_POWER_LIMIT in amd-smi static --limit"
        socket = _power_limit(t, gpu, "SOCKET_POWER_LIMIT") or max_power
        assert _idle(t, gpu), f"GPU {gpu} is busy; the power cap is changed only on an idle GPU"
        setting = max_power - 20 if socket == max_power else max_power
        try:
            output = root.run(f"set -g {gpu} --power-cap {setting}")
            _skip_unsupported(output, "POWERCAP", "Setting the power cap")
            assert re.search(
                r"power cap is already set to|Successfully set (?:PPT0 )?power cap to", output
            ), f"GPU {gpu}: set --power-cap {setting}:\n{output[-2000:]}"
        finally:
            output = root.run(f"reset -g {gpu} --power-cap")
        assert "Successfully reset power cap to" in output, f"GPU {gpu}: reset --power-cap:\n{output[-2000:]}"


def _power_cap_above_max(t: SmiTarget, root: _Root) -> None:
    for gpu in physical_gpus(t):
        max_power = _power_limit(t, gpu, "MAX_POWER_LIMIT")
        assert max_power, f"GPU {gpu}: no MAX_POWER_LIMIT in amd-smi static --limit"
        assert _idle(t, gpu), f"GPU {gpu} is busy; the power cap is changed only on an idle GPU"
        output = root.run(f"set -g {gpu} --power-cap {max_power + 20}")
        _skip_unsupported(output, "POWERCAP", "Setting the power cap")
        if re.search(r"Successfully set (?:PPT0 )?power cap to", output):
            reset = root.run(f"reset -g {gpu} --power-cap")
            pytest.fail(
                f"GPU {gpu}: a power cap of {max_power + 20} W, above MAX_POWER_LIMIT "
                f"{max_power} W, was accepted (reset: {reset.strip()[-300:]})"
            )
        assert re.search(
            r"Power cap must be between \d+W and \d+W", output
        ), f"GPU {gpu}: set --power-cap {max_power + 20}:\n{output[-2000:]}"


def _set_fan_speed(t: SmiTarget, root: _Root) -> None:
    listed, physical = t.gpu_count(), physical_gpus(t)
    try:
        output = root.run("set --fan 100%")
        if output.count("FAN: [AMDSMI_STATUS_NOT_SUPPORTED]") == listed:
            pytest.skip("Setting the fan speed is not supported on this ASIC")
        done = output.count("Successfully set")
        assert done == len(physical), f"{done} of {len(physical)} GPUs set:\n{output[-2000:]}"
    finally:
        root.run("reset --fans")


def _reset_fan_speed(t: SmiTarget, root: _Root) -> None:
    listed, physical = t.gpu_count(), physical_gpus(t)
    output = root.run("reset --fans")
    if output.count("RESET_FANS: [AMDSMI_STATUS_NOT_SUPPORTED]") == listed:
        pytest.skip("Resetting the fans is not supported on this ASIC")
    done = output.count("Successfully reset")
    assert done == len(physical), f"{done} of {len(physical)} GPUs reset:\n{output[-2000:]}"


def _set_mclk(t: SmiTarget, root: _Root) -> None:
    clock = gpu_records(json.loads(t.smi("static -C --json -g 0")))[0]["clock"]["mem"]
    level0 = int(clock["frequency_levels"]["Level 0"]["value"])
    try:
        output = root.run(f"set -L mclk max {level0 + 100} -g 0")
        assert "CLK_LIMIT: Successfully changed" in output, output[-2000:]
    finally:
        output = root.run("reset --clocks -g 0")
    assert "CLOCKS: Successfully reset" in output, output[-2000:]


_GFX_RANGE_RE = re.compile(r"GFX_0:\s*\n(?:[^\n]*\n)*?\s*MIN_CLK:\s*(\d+)\s*MHz\s*\n\s*MAX_CLK:\s*(\d+)\s*MHz")


def _gfx_ranges(t: SmiTarget) -> dict[int, tuple[int, int]]:
    ranges = {}
    for gpu, text in gpu_sections(t.smi("metric -c -g all")).items():
        match = _GFX_RANGE_RE.search(text + "\n")
        if match:
            ranges[gpu] = (int(match.group(1)), int(match.group(2)))
    assert ranges, "amd-smi metric -c shows no GFX_0 MIN_CLK/MAX_CLK"
    return ranges


def _set_gfx_clock(t: SmiTarget, root: _Root) -> None:
    assert re.search(r"-L[,\s]+--clk-limit", t.smi("set -h")), "amd-smi set has no --clk-limit"
    root.run("reset --clocks")
    default = _gfx_ranges(t)
    first = min(default)
    low, high = default[first][0] + 100, default[first][1] - 100
    try:
        output = root.run(f"set -g all -L sclk min {low}")
        assert f"CLK_LIMIT: Successfully changed min of sclk to {low}" in output, output[-2000:]
        output = root.run(f"set -g all -L sclk max {high}")
        assert f"CLK_LIMIT: Successfully changed max of sclk to {high}" in output, output[-2000:]
        wrong = {gpu: span for gpu, span in _gfx_ranges(t).items() if span != (low, high)}
        assert not wrong, f"GFX_0 MIN_CLK/MAX_CLK is not ({low}, {high}) MHz on {wrong}"
    finally:
        root.run("reset --clocks")
    restored = _gfx_ranges(t)
    assert (
        restored[first] == default[first]
    ), f"reset --clocks left GPU {first} at {restored[first]}, not {default[first]}"


_PLPD_RE = re.compile(r"XGMI_PLPD\s*:\s*\n(?:[^\n:]+:\s*\d+\s*\n)*\s*CURRENT_ID\s*:\s*(\d+)")


def _plpd_id(t: SmiTarget, gpu: int) -> str | None:
    match = _PLPD_RE.search(t.smi(f"static -g {gpu}"))
    return match.group(1) if match else None


def _xgmi_plpd(t: SmiTarget, root: _Root) -> None:
    for gpu in physical_gpus(t):
        static = t.smi(f"static -g {gpu}")
        match = _PLPD_RE.search(static)
        if not match and re.search(r"XGMI_PLPD\s*:\s*N/A", static):
            pytest.skip("XGMI PLPD is not supported on this ASIC")
        assert match, f"GPU {gpu}: amd-smi static shows no XGMI_PLPD CURRENT_ID to restore:\n{static[-2000:]}"
        before = match.group(1)
        output = root.run(f"set --xgmi-plpd 2 -g {gpu}")
        if re.search(r"not supported|N/A|AMDSMI_STATUS_NOT_SUPPORTED", output):
            pytest.skip("XGMI PLPD is not supported on this ASIC")
        try:
            assert "Successful" in output, f"GPU {gpu}: set --xgmi-plpd 2:\n{output[-2000:]}"
            policy = re.search(r"power down policy to(?: id)? (\d+)", output)
            assert policy, f"GPU {gpu}: no policy id in:\n{output[-2000:]}"
            current = _plpd_id(t, gpu)
            assert current == policy.group(
                1
            ), f"GPU {gpu}: static shows XGMI_PLPD CURRENT_ID {current}, not {policy.group(1)}"
        finally:
            if before != "2":
                root.run(f"set --xgmi-plpd {before} -g {gpu}")
        restored = _plpd_id(t, gpu)
        assert restored == before, f"GPU {gpu}: XGMI_PLPD CURRENT_ID is {restored} after the restore, not {before}"


def _isolation_states(t: SmiTarget) -> list[str]:
    return re.findall(r"PROCESS_ISOLATION:\s+(\w+)", t.smi("static -R"))


def _isolation(t: SmiTarget, root: _Root) -> None:
    count = t.gpu_count()
    gpus = " ".join(str(gpu) for gpu in range(count))
    original = _isolation_states(t)
    try:
        if original.count("Disabled") != count:
            root.run(f"set -g {gpus} -R 0")
        assert _isolation_states(t).count("Disabled") == count, "process isolation does not disable"
        root.run(f"set -g {gpus} -R 1")
        assert _isolation_states(t).count("Enabled") == count, "process isolation does not enable"
        cleaned = root.run(f"reset -l -g {gpus}")
        assert (
            cleaned.count("CLEAN_LOCAL_DATA: Successfully clean GPU local data") == count
        ), f"reset -l did not clean every GPU:\n{cleaned[-2000:]}"
        root.run(f"set -g {gpus} -R 0")
        assert _isolation_states(t).count("Disabled") == count, "process isolation does not disable"
    finally:
        for state, flag in (("Enabled", "1"), ("Disabled", "0")):
            chosen = [str(gpu) for gpu, value in enumerate(original) if value == state]
            if chosen:
                root.run(f"set -g {' '.join(chosen)} -R {flag}")
    restored = _isolation_states(t)
    assert restored == original, f"process isolation is {restored} after the restore, not {original}"


def _node_power_management(t: SmiTarget, root: _Root) -> None:
    limit = (os.environ.get(_NODE_POWER_LIMIT_ENV) or "").strip()
    if not limit:
        pytest.skip(
            f"{_NODE_POWER_LIMIT_ENV} is not set; set it to the node power limit in watts programmed "
            "through the SMC to check amd-smi node -p against it"
        )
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
    assert int(value) == expected, shown


# field of amd-smi static -l --json -> amd-smi set option
_PTL_FLAGS = {"ptl_format": "--ptl-format", "ptl_state": "--ptl-status"}


def _ptl_values(root: _Root, field: str) -> dict[int, str]:
    records = gpu_records(json.loads(root.run("static -l --json")))
    values = {record.get("gpu"): str((record.get("limit") or {}).get(field)) for record in records}
    assert values, "amd-smi static -l --json lists no GPU"
    assert "None" not in values.values(), f"amd-smi static -l --json has no limit.{field}: {values}"
    return values


def _ptl_settings(root: _Root) -> dict[str, dict[int, str]]:
    return {field: _ptl_values(root, field) for field in _PTL_FLAGS}


def _restore_ptl(root: _Root, original: dict[str, dict[int, str]]) -> None:
    """Set each GPU's PTL format and then its PTL state back to ``original``.

    The format goes first, while the test still has PTL on.
    """
    for field, flag in _PTL_FLAGS.items():
        groups: dict[str, list[str]] = {}
        for gpu, value in original[field].items():
            if has_value(value):
                setting = {"Enabled": "1", "Disabled": "0"}.get(value, value)
                groups.setdefault(setting, []).append(str(gpu))
        for setting, gpus in groups.items():
            root.run(f"set -g {' '.join(gpus)} {flag} {setting}")


def _assert_ptl_restored(root: _Root, original: dict[str, dict[int, str]]) -> None:
    restored = _ptl_settings(root)
    assert restored == original, f"PTL settings after the restore are {restored}, not {original}"


def _ptl_enabled(root: _Root) -> None:
    if any(state.lower() == "disabled" for state in _ptl_values(root, "ptl_state").values()):
        root.run("set --ptl-status 1")
    states = _ptl_values(root, "ptl_state")
    assert all(state == "Enabled" for state in states.values()), f"PTL does not enable: {states}"


def _ptl_status(t: SmiTarget, root: _Root) -> None:
    original = _ptl_settings(root)
    try:
        _ptl_enabled(root)
        for status, want in (("0", "Disabled"), ("1", "Enabled")):
            output = root.run(f"set --ptl-status {status}")
            assert "Successfully set" in output, f"set --ptl-status {status}:\n{output[-2000:]}"
            states = _ptl_values(root, "ptl_state")
            assert all(state == want for state in states.values()), f"PTL status {states}, not {want}"
    finally:
        _restore_ptl(root, original)
    _assert_ptl_restored(root, original)


def _ptl_format(t: SmiTarget, root: _Root) -> None:
    original = _ptl_settings(root)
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
    _assert_ptl_restored(root, original)


def _vram_gb(t: SmiTarget) -> int:
    record = gpu_records(json.loads(t.smi("static --vram --json -g 0")))[0]
    size = (record.get("vram") or {}).get("size", {})
    return round(int(size.get("value", 0) if isinstance(size, dict) else size) / 1024)


def _gemm_args(t: SmiTarget) -> str:
    """FP64 GEMMs sized to fill the VRAM of a 24 GB or 32 GB GPU, run for 300 s."""
    batch = {24: "12", 32: "16"}[_vram_gb(t)]
    return f"R_64F R_64F R_64F R_64F OP_N OP_T 8640 8640 8640 8640 8640 8640 {batch} 300"


def _set_profile(root: _Root, profile: str) -> None:
    output = root.run(f"set -P {profile}")
    assert "PROFILE: Successfully set power profile to" in output, f"set -P {profile}:\n{output[-2000:]}"


def _power_profile_set_get_workload(t: SmiTarget, root: _Root, gemm: str) -> None:
    library = shlex.quote(t.ld_path["LD_LIBRARY_PATH"])
    load = t.executor.start_background(f"exec env LD_LIBRARY_PATH={library} {shlex.quote(gemm)} {_gemm_args(t)}")
    try:
        profiles = gpu_records(json.loads(t.smi("static -o --json")))[0]["profile"]["available_profiles"]
        for profile in profiles:
            if profile != "CUSTOM":
                _set_profile(root, profile)
    finally:
        load.stop()
        root.run("reset --profile")


def _power_profile_perf_comparison(t: SmiTarget, root: _Root, gemm: str) -> None:
    library = shlex.quote(t.ld_path["LD_LIBRARY_PATH"])
    gflops = {}
    try:
        for profile in ("BOOTUP_DEFAULT", "COMPUTE", "POWER_SAVING"):
            _set_profile(root, profile)
            run = t.executor.run(
                f"env LD_LIBRARY_PATH={library} {shlex.quote(gemm)} {_gemm_args(t)}",
                timeout=1800.0,
            )
            assert run.ok, f"CoralGemm under {profile} failed:\n{(run.stdout or '')[-2000:]}"
            rates = [float(line.split()[0]) for line in (run.stdout or "").splitlines()[1:] if line.split()]
            assert rates, f"CoralGemm under {profile} printed no rate:\n{(run.stdout or '')[-2000:]}"
            gflops[profile] = sum(rates) / len(rates)
    finally:
        root.run("reset --profile")
    assert (
        gflops["COMPUTE"] > gflops["BOOTUP_DEFAULT"] > gflops["POWER_SAVING"]
    ), f"average GFLOPS not ordered COMPUTE > BOOTUP_DEFAULT > POWER_SAVING: {gflops}"


def _xgmi_plpd_asic(t: SmiTarget) -> str | None:
    if (t.arch == "gfx942" and "MI300A" not in t.name) or t.arch == "gfx950" or "MI250" in t.name:
        return None
    return "runs on MI250, MI300 discrete GPUs (not MI300A) and MI350 only"


def _mi350(t: SmiTarget) -> str | None:
    return None if t.arch == "gfx950" else "runs on MI350 only"


def _mi308x(t: SmiTarget) -> str | None:
    return None if "MI308X" in t.name else "runs on MI308X only"


def _vram_24_or_32(t: SmiTarget) -> str | None:
    if _vram_gb(t) in (24, 32):
        return None
    return "runs on 24 GB and 32 GB GPUs only"


def _isa(t: SmiTarget) -> int:
    """The gfx number read as hex (gfx1100 is 0x1100), so ASIC ranges compare in order."""
    try:
        return int(t.arch.removeprefix("gfx"), 16)
    except ValueError:
        return 0


def _not_gfx1030_to_gfx1198(t: SmiTarget) -> str | None:
    if 0x1030 <= _isa(t) < 0x1199:
        return "does not run on gfx1030 to gfx1198"
    return None


def _not_navi(t: SmiTarget) -> str | None:
    if 0x1030 <= _isa(t) < 0x1199 or t.arch in ("gfx1200", "gfx1201"):
        return "does not run on Navi (gfx1030 to gfx1198, gfx1200, gfx1201)"
    return None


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
    "AMDSMI_ptl_status": (_mi308x, _ptl_status),
    "AMDSMI_ptl_format": (_mi308x, _ptl_format),
}
# name -> check, run with the CoralGemm binary
_POWER_PROFILE = {
    "AMDSMI_power_profile_set_get_workload": _power_profile_set_get_workload,
    "AMDSMI_power_profile_perf_comparison": _power_profile_perf_comparison,
}


@pytest.mark.ci.weekly
@pytest.mark.gpu_state.mutating
@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count("ALL")
@pytest.mark.runtime.medium
@pytest.mark.parametrize("subtest", sorted(_STATE))
def test_amdsmi_bm_state(target_executor, amd_smi_binary: str, rock_dir: str, ld_path: dict, subtest: str):
    """Run one amd-smi subtest that changes a GPU setting, and restore what it changed.

    ``AMDSMI_node_power_management`` needs ``ROCM_TEST_NODE_POWER_LIMIT`` set to the node
    power limit in watts programmed through the SMC, and skips on MI350 without it. amd-smi
    needs root or passwordless sudo.
    """
    target = smi_target(target_executor, amd_smi_binary, rock_dir, ld_path)
    gate, check = _STATE[subtest]
    reason = gate(target) if gate else None
    if reason:
        pytest.skip(f"{subtest} {reason}")
    check(target, _Root(target))


@pytest.mark.ci.weekly
@pytest.mark.gpu_state.mutating
@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count("ALL")
@pytest.mark.runtime.medium
@pytest.mark.parametrize("subtest", sorted(_POWER_PROFILE))
def test_amdsmi_bm_power_profile(
    target_executor, amd_smi_binary: str, rock_dir: str, ld_path: dict, coral_gemm_binary: str, subtest: str
):
    """Run one power-profile subtest with CoralGemm, and reset the power profile.

    ``AMDSMI_power_profile_set_get_workload`` sets every available power profile except
    CUSTOM while CoralGemm runs. ``AMDSMI_power_profile_perf_comparison`` runs CoralGemm
    for 300 s under BOOTUP_DEFAULT, COMPUTE and POWER_SAVING and needs the average GFLOPS
    ordered COMPUTE > BOOTUP_DEFAULT > POWER_SAVING. Both run on 24 GB and 32 GB GPUs
    only, where the GEMM batch fills the VRAM. amd-smi needs root or passwordless sudo.
    """
    target = smi_target(target_executor, amd_smi_binary, rock_dir, ld_path)
    reason = _vram_24_or_32(target)
    if reason:
        pytest.skip(f"{subtest} {reason}")
    _POWER_PROFILE[subtest](target, _Root(target), coral_gemm_binary)
