# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_windows_framework.py -- Unit tests for Windows console output and GPU tool lookup.

All tests run without GPU hardware (hw.cpu_only, ci.pr) on any platform.
"""

import io
import json
import sys
from types import SimpleNamespace

import pytest

from framework.gpu.detector import WindowsGpuDetector
from framework.plugins import remote_node_plugin

_AMD_SMI_JSON = json.dumps(
    {"gpu_data": [{"asic": {"target_graphics_version": "gfx1200"}, "vram": {"size": {"value": 8192, "unit": "MB"}}}]}
)


@pytest.mark.hw.cpu_only
@pytest.mark.ci.pr
@pytest.mark.layer.runtime
@pytest.mark.runtime.fast
@pytest.mark.parametrize(
    ("banner", "extra_args", "arrow"),
    [
        ("_console_slot_acquired", (), "->"),
        ("_console_slot_released", (1.5,), "<-"),
        ("_console_multi_acquired", (), "->"),
        ("_console_multi_released", (1.5,), "<-"),
    ],
    ids=["slot_acquired", "slot_released", "multi_acquired", "multi_released"],
)
def test_gpu_banner_prints_on_cp1252_console(monkeypatch, banner, extra_args, arrow):
    """GPU acquire/release banners print to a strict CP1252 stdout."""
    raw = io.BytesIO()
    console = io.TextIOWrapper(raw, encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", console)
    pool = SimpleNamespace(pool_status=lambda: (1, 2))
    slot = SimpleNamespace(
        node_spec=SimpleNamespace(label="localhost"),
        gpu_label="GPU-0",
        slots=[SimpleNamespace(gpu_info=SimpleNamespace(index=0))],
    )

    getattr(remote_node_plugin, banner)(pool, slot, "test_example", *extra_args)

    output = raw.getvalue().decode("cp1252")
    assert f"{arrow} localhost" in output, f"{banner} printed unexpected text: {output!r}"


@pytest.mark.hw.cpu_only
@pytest.mark.ci.pr
@pytest.mark.layer.runtime
@pytest.mark.runtime.fast
@pytest.mark.parametrize("rock_dir", ["C:/sdk/rocm", "C:\\sdk\\rocm", "C:/sdk\\rocm/"])
def test_windows_amd_smi_uses_backslash_exe_path(monkeypatch, rock_dir):
    """amd-smi.exe under rock_dir is invoked with backslashes when it is not on PATH."""
    expected = "& 'C:\\sdk\\rocm\\bin\\amd-smi.exe' static --json"
    commands = []

    def fake_run(cmd):
        commands.append(cmd)
        if cmd != expected:
            raise RuntimeError("not found")
        return _AMD_SMI_JSON

    detector = WindowsGpuDetector(rock_dir=rock_dir)
    monkeypatch.setattr(detector, "_run_command", fake_run)

    gpus = detector._detect_via_amd_smi_json()

    assert commands == ["& 'amd-smi' static --json", expected], f"unexpected commands: {commands}"
    assert [(gpu.arch, gpu.vram_mb) for gpu in gpus] == [("gfx1200", 8192)], f"unexpected GPUs: {gpus}"


@pytest.mark.hw.cpu_only
@pytest.mark.ci.pr
@pytest.mark.layer.runtime
@pytest.mark.runtime.fast
def test_windows_hipinfo_uses_backslash_path(monkeypatch):
    """hipInfo.exe under rock_dir is tried first, with backslashes only."""
    commands = []

    def fake_run(cmd):
        commands.append(cmd)
        raise RuntimeError("not found")

    detector = WindowsGpuDetector(rock_dir="C:/sdk/rocm")
    monkeypatch.setattr(detector, "_run_command", fake_run)

    with pytest.raises(RuntimeError, match=r"No hipInfo\.exe candidate succeeded"):
        detector._detect_via_hipinfo()

    assert len(commands) == 2, f"expected rock_dir and PATH candidates, got: {commands}"
    assert "& 'C:\\sdk\\rocm\\bin\\hipInfo.exe'" in commands[0], f"unexpected first command: {commands[0]}"
