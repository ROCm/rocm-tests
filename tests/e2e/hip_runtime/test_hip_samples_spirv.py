# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Build the HIP samples for SPIR-V and verify bundle + execution.

Runs the single-GPU sample list of the legacy QA cell (compiler-hip-samples-spirv):
the samples of ``test_hip_samples`` (same ROCm/hip-tests sources) plus 2dshfl,
dynamic_shared, inline_asm, the static-library host_functions sample and the CMake
HIP-language sample. 14_gpu_arch runs only on gfx908, as in legacy. The differences
from ``test_hip_samples`` are the SPIR-V build fixture
(``-DCMAKE_HIP_ARCHITECTURES=amdgcnspirv``) and the added amdgcnspirv
offload-bundle assertion. The multi-GPU sample is covered separately below.
"""

import pytest

from tests.common.spirv import assert_spirv_offload_bundle
from tests.e2e.hip_runtime.test_hip_samples import _SAMPLES

# Single-GPU samples the legacy SPIR-V cell runs beyond the test_hip_samples list.
_SPIRV_EXTRA_SAMPLES = [
    ("2_Cookbook/5_2dshfl", "2dshfl"),
    ("2_Cookbook/6_dynamic_shared", "dynamic_shared"),
    ("2_Cookbook/10_inline_asm", "inline_asm"),
    ("2_Cookbook/14_gpu_arch", "gpuarch"),
    ("2_Cookbook/15_static_library/host_functions", "test_opt_static"),
    ("2_Cookbook/22_cmake_hip_lang", "square2"),
]
_SPIRV_SAMPLES = _SAMPLES + _SPIRV_EXTRA_SAMPLES

# Samples the legacy cell runs on one arch only.
_ARCH_ONLY_SAMPLES = {"2_Cookbook/14_gpu_arch": "gfx908"}


@pytest.mark.runtime.medium
@pytest.mark.parametrize(("sample_path", "exec_name"), _SPIRV_SAMPLES, ids=[s[0] for s in _SPIRV_SAMPLES])
def test_hip_samples_spirv(
    target_executor,
    ld_path: dict,
    rock_dir: str,
    gpu_arch: str | None,
    hip_sample_spirv_build,
    sample_path: str,
    exec_name: str,
):
    """Build and run one HIP sample targeting SPIR-V."""
    only_arch = _ARCH_ONLY_SAMPLES.get(sample_path)
    if only_arch and not (gpu_arch or "").startswith(only_arch):
        pytest.skip(f"{sample_path} runs only on {only_arch}, as in the legacy SPIR-V cell")
    binary = hip_sample_spirv_build(sample_path, exec_name)

    assert_spirv_offload_bundle(target_executor, rock_dir, binary, f"hip sample {sample_path}")

    ld = ld_path["LD_LIBRARY_PATH"]
    result = target_executor.run(f"env LD_LIBRARY_PATH={ld} ROCM_PATH={rock_dir} {binary}")
    assert result.ok, (
        f"SPIR-V hip sample {sample_path} run failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    assert (
        "PASSED" in result.stdout or "Passed" in result.stdout
    ), f"SPIR-V hip sample {sample_path} ran but did not report PASSED/Passed:\n{result.stdout[:2000]}"


# Multi-GPU HIP sample: marked hw.multi_gpu + gpu_count(2) so the framework
# auto-skips where fewer than 2 GPUs are available and runs across the allocated
# GPUs otherwise (mirrors the multi-GPU exclusion in the single-GPU set above).
_MULTI_GPU_SAMPLES = [
    ("2_Cookbook/8_peer2peer", "peer2peer"),
]


@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count(2)
@pytest.mark.runtime.medium
@pytest.mark.parametrize(("sample_path", "exec_name"), _MULTI_GPU_SAMPLES, ids=[s[0] for s in _MULTI_GPU_SAMPLES])
def test_hip_samples_spirv_multi_gpu(
    target_executor,
    ld_path: dict,
    rock_dir: str,
    hip_sample_spirv_build,
    sample_path: str,
    exec_name: str,
):
    """Build and run one multi-GPU HIP sample targeting SPIR-V across >=2 GPUs."""
    binary = hip_sample_spirv_build(sample_path, exec_name)

    assert_spirv_offload_bundle(target_executor, rock_dir, binary, f"hip sample {sample_path}")

    ld = ld_path["LD_LIBRARY_PATH"]
    result = target_executor.run(f"env LD_LIBRARY_PATH={ld} ROCM_PATH={rock_dir} {binary}")
    assert result.ok, (
        f"SPIR-V multi-GPU hip sample {sample_path} run failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    assert (
        "PASSED" in result.stdout or "Passed" in result.stdout
    ), f"SPIR-V multi-GPU hip sample {sample_path} did not report PASSED:\n{result.stdout[:2000]}"
