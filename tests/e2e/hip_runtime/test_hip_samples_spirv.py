# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Build the HIP samples for SPIR-V and verify bundle + execution.

Runs the full single-GPU SPIR-V sample list:
the samples of ``test_hip_samples`` (same rocm-systems sources) plus 2dshfl,
dynamic_shared, inline_asm, the static-library host_functions sample and the CMake
HIP-language sample. The differences from ``test_hip_samples`` are the SPIR-V
build fixture (``-DCMAKE_HIP_ARCHITECTURES=amdgcnspirv``) and the added amdgcnspirv
offload-bundle assertion. The multi-GPU sample is covered separately below.
"""

import pytest

from tests.common.spirv import assert_spirv_offload_bundle
from tests.e2e.hip_runtime.test_hip_samples import _SAMPLES, _check_pass_rule

# Single-GPU SPIR-V samples beyond the test_hip_samples list.
_SPIRV_EXTRA_SAMPLES = [
    ("2_Cookbook/5_2dshfl", "2dshfl"),
    ("2_Cookbook/6_dynamic_shared", "dynamic_shared"),
    ("2_Cookbook/10_inline_asm", "inline_asm"),
    ("2_Cookbook/15_static_library/host_functions", "test_opt_static"),
    ("2_Cookbook/22_cmake_hip_lang", "square2"),
]
_SPIRV_SAMPLES = _SAMPLES + _SPIRV_EXTRA_SAMPLES


@pytest.mark.ci.standard
@pytest.mark.runtime.medium
@pytest.mark.parametrize("hip_sample_spirv", _SPIRV_SAMPLES, ids=[s[0] for s in _SPIRV_SAMPLES], indirect=True)
def test_hip_samples_spirv(hip_sample_spirv: tuple[str, str], target_executor, ld_path: dict, rock_dir: str):
    """Run one HIP sample built for SPIR-V."""
    sample_path, binary = hip_sample_spirv
    assert_spirv_offload_bundle(target_executor, rock_dir, binary, f"hip sample {sample_path}")

    ld = ld_path["LD_LIBRARY_PATH"]
    result = target_executor.run(f"env LD_LIBRARY_PATH={ld} ROCM_PATH={rock_dir} {binary}")
    assert result.ok, (
        f"SPIR-V hip sample {sample_path} run failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    _check_pass_rule(result.stdout, f"SPIR-V hip sample {sample_path}")


# Multi-GPU HIP sample: marked hw.multi_gpu + gpu_count(2) so the framework
# auto-skips where fewer than 2 GPUs are available and runs across the allocated
# GPUs otherwise (mirrors the multi-GPU exclusion in the single-GPU set above).
_MULTI_GPU_SAMPLES = [
    ("2_Cookbook/8_peer2peer", "peer2peer"),
]


@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count(2)
@pytest.mark.ci.standard
@pytest.mark.runtime.medium
@pytest.mark.parametrize("hip_sample_spirv", _MULTI_GPU_SAMPLES, ids=[s[0] for s in _MULTI_GPU_SAMPLES], indirect=True)
def test_hip_samples_spirv_multi_gpu(hip_sample_spirv: tuple[str, str], target_executor, ld_path: dict, rock_dir: str):
    """Run one multi-GPU HIP sample built for SPIR-V across >=2 GPUs."""
    sample_path, binary = hip_sample_spirv
    assert_spirv_offload_bundle(target_executor, rock_dir, binary, f"hip sample {sample_path}")

    ld = ld_path["LD_LIBRARY_PATH"]
    result = target_executor.run(f"env LD_LIBRARY_PATH={ld} ROCM_PATH={rock_dir} {binary}")
    assert result.ok, (
        f"SPIR-V multi-GPU hip sample {sample_path} run failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    _check_pass_rule(result.stdout, f"SPIR-V multi-GPU hip sample {sample_path}")
