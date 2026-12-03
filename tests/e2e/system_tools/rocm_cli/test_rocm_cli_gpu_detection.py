# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_rocm_cli_gpu_detection.py -- rocm-cli `rocm examine` AMD GPU detection validation.

Ported from:   private source withheld; approval recorded
Upstream ref:  private source withheld; approval recorded
Ported on:     2026-12-02
OSS license:   not applicable -- invokes a pre-installed rocm-cli
               (https://github.com/ROCm/rocm-cli) binary; no third-party
               source is copied, vendored, or built by this test.

Validates:
    1. `rocm examine` reports an AMD GPU as present whenever amd-smi can
       enumerate one, including on hosts where KFD is compiled into the
       amdgpu kernel module rather than shipped as a standalone amdkfd module.
    2. `rocm examine`'s GPU count, AMD-device flag, and reported gfx
       architectures are consistent with the amd-smi/lsmod reference state.
    3. GPU enumeration in `rocm examine` is not suppressed by a false or null
       `amdkfd_loaded` field when no standalone amdkfd module is loaded.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/system_tools/rocm_cli/:
    hw.gpu, layer.runtime, ci.nightly, e2e.stack, os.linux

Explicit markers:
    runtime.fast
"""

from __future__ import annotations

import pytest


def _gfx_targets(examine: dict) -> set[str]:
    """Return the set of gfx architecture strings reported in examine's ``gpus`` array."""
    gpus = examine.get("gpus") or []
    return {str(g.get("gfx_target")) for g in gpus if g.get("gfx_target")}


@pytest.mark.runtime.fast
def test_examine_detects_gpu_with_kfd_builtin_amdgpu(rocm_cli_examination):
    """`rocm examine` must report an AMD GPU whenever amd-smi enumerates one."""
    examine = rocm_cli_examination.examine
    gpus = examine.get("gpus") or []
    reference_count = len(rocm_cli_examination.reference_devices)

    assert examine.get("has_amd_gpu") is True, (
        f"has_amd_gpu={examine.get('has_amd_gpu')!r} but amd-smi enumerates "
        f"{reference_count} GPU(s): {examine}"
    )
    assert examine.get("status") != "no-amd-gpu", f"status=no-amd-gpu on a working GPU host: {examine}"
    assert gpus, f"gpus=[] while amd-smi enumerates {reference_count} GPU(s): {examine}"


@pytest.mark.runtime.fast
def test_examine_driver_status_matches_amd_smi(rocm_cli_examination):
    """`rocm examine`'s GPU count, AMD flag, and gfx architectures must match the amd-smi/lsmod reference."""
    examine = rocm_cli_examination.examine
    reference_devices = rocm_cli_examination.reference_devices
    gpus = examine.get("gpus") or []

    assert len(gpus) == len(reference_devices), (
        f"gpu count mismatch: examine reported {len(gpus)}, amd-smi reported {len(reference_devices)}: {examine}"
    )

    amd_flagged = sum(1 for g in gpus if g.get("is_amd"))
    assert amd_flagged == len(gpus), f"only {amd_flagged} of {len(gpus)} examine entries are flagged is_amd: {examine}"

    reference_arches = {d.arch for d in reference_devices if d.arch and d.arch != "unknown"}
    examined_arches = _gfx_targets(examine)
    assert reference_arches <= examined_arches, (
        f"examine gfx architectures {examined_arches or '<none>'} do not cover the amd-smi "
        f"reference architectures {reference_arches}: {examine}"
    )

    assert examine.get("amdgpu_loaded") is not False, (
        f"amdgpu_loaded=false while lsmod shows amdgpu loaded ({rocm_cli_examination.amdgpu_loaded_lsmod}) "
        f"and /dev/kfd exists: {examine}"
    )


@pytest.mark.runtime.fast
def test_examine_enumerates_without_standalone_amdkfd(rocm_cli_examination):
    """GPU enumeration must not be suppressed by a false/null `amdkfd_loaded` when amdkfd is builtin."""
    if rocm_cli_examination.amdkfd_module_present:
        pytest.skip(
            "host carries a standalone amdkfd module — cannot exercise the "
            "KFD-built-into-amdgpu defect signature on this host"
        )

    examine = rocm_cli_examination.examine
    amdkfd_loaded = examine.get("amdkfd_loaded")
    has_amd_gpu = examine.get("has_amd_gpu")
    assert not (amdkfd_loaded is not True and has_amd_gpu is not True), (
        f"amdkfd_loaded={amdkfd_loaded!r} suppressed enumeration (has_amd_gpu={has_amd_gpu!r}) "
        f"despite no standalone amdkfd module being loaded: {examine}"
    )
