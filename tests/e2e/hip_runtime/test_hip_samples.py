# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Build and run the upstream HIP samples.

``test_hip_samples`` (nightly) builds 9 single-GPU samples with their own CMake
projects, runs them, and requires ``PASSED`` or ``Passed``.

``test_hip_samples_full`` and ``test_hip_samples_full_multi_gpu`` (weekly / on
demand) run all 29 samples of the legacy QA cell (hip-samples), with the legacy
pass rules: the dispatch-latency line, a non-zero ``memInfo.total``, ``success``
for 14_gpu_arch (gfx908 only) and ``completed`` for the hiprtc sample. Where the
legacy cell passes a sample's extra executables as arguments to the first one,
every executable is run. After each run the kernel log is scanned for the GPU
faults the legacy cell looks for; ``test_hip_samples_full_fault_scan`` fails when
the kernel log cannot be read, so a missing scan is visible.

The samples come from rocm-systems at the commit the installed ROCm was built
from (see ``hip_samples_repo``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import re
import shlex

import pytest

# (sample path under samples/, produced executable name) — executable names are
# copied verbatim from the legacy hip_samples testcases table.
_SAMPLES = [
    ("0_Intro/bit_extract", "bit_extract"),
    ("0_Intro/square", "square"),
    ("2_Cookbook/0_MatrixTranspose", "MatrixTranspose"),
    ("2_Cookbook/1_hipEvent", "hipEvent"),
    ("2_Cookbook/3_shared_memory", "sharedMemory"),
    ("2_Cookbook/4_shfl", "shfl"),
    ("2_Cookbook/7_streams", "stream"),
    ("2_Cookbook/9_unroll", "unroll"),
    ("2_Cookbook/13_occupancy", "occupancy"),
]


@pytest.mark.runtime.medium
@pytest.mark.parametrize(("sample_path", "exec_name"), _SAMPLES, ids=[s[0] for s in _SAMPLES])
def test_hip_samples(
    target_executor,
    ld_path: dict,
    rock_dir: str,
    hip_sample_build,
    sample_path: str,
    exec_name: str,
):
    """Build one HIP sample via its CMake project, run it, and assert it PASSED."""
    # Resolving the build triggers the per-sample cmake configure + make; a build
    # failure surfaces as a fixture ERROR (mirrors the legacy per-sample build step).
    binary = hip_sample_build(sample_path, exec_name)

    ld = ld_path["LD_LIBRARY_PATH"]
    result = target_executor.run(f"env LD_LIBRARY_PATH={ld} ROCM_PATH={rock_dir} {binary}")
    assert result.ok, (
        f"hip sample {sample_path} run failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    # Legacy generic criterion: 'PASSED' or 'Passed' must appear in the output.
    assert (
        "PASSED" in result.stdout or "Passed" in result.stdout
    ), f"hip sample {sample_path} did not report 'PASSED'/'Passed':\n{result.stdout[:2000]}"


# --- Full legacy list ---------------------------------------------------------

_LATENCY_RE = re.compile(r"Batch dispatch latency:\s+\d+\.\d+\s+us,\s+std:\s+\d+\.\d+\s+us")
_MEMINFO_RE = re.compile(r"memInfo\.total:\s+(\d+\.\d+) GB")

# Legacy pass rule per executable. "completed" also rejects the sample's own
# "Validation failed." lines, which the legacy rule lets through.
_PASS_RULES = {
    "passed": lambda out: "PASSED" in out or "Passed" in out,
    "latency": lambda out: _LATENCY_RE.search(out) is not None,
    "meminfo": lambda out: any(float(v) > 0 for v in _MEMINFO_RE.findall(out)),
    "success": lambda out: "success" in out,
    "completed": lambda out: "completed" in out and "Validation failed." not in out,
    "fortran": lambda out: "Succeeded testing Fortran!" in out,
}

# Kernel log lines the legacy cell treats as a GPU fault after a sample run.
_GPU_FAULT_MARKERS = ("GCVM_L2_PROTECTION_FAULT_STATUS", "page fault")


@dataclass(frozen=True)
class _FullSample:
    """One legacy sample: its path, executables with their pass rules, and build options."""

    path: str
    executables: tuple[tuple[str, str], ...]
    cmake_args: tuple[str, ...] = field(default=())
    compiler_mode: str = "optional_cxx_hip"
    only_arch: str | None = None
    # These samples append amdgpu-arch's result to GPU_ARCH themselves, so passing
    # -DGPU_ARCH as well gives the offload bundler a duplicate target.
    own_arch_detection: bool = False


def _sample(path: str, exe: str, rule: str = "passed", **kwargs) -> _FullSample:
    return _FullSample(path, ((exe, rule),), **kwargs)


_FULL_SAMPLES = [
    _sample("0_Intro/bit_extract", "bit_extract"),
    _FullSample(
        "0_Intro/module_api",
        (("defaultDriver.hip.out", "passed"), ("launchKernelHcc.hip.out", "passed"), ("runKernel.hip.out", "passed")),
    ),
    _sample("0_Intro/module_api_global", "runKernel1.hip.out"),
    _sample("0_Intro/square", "square"),
    _sample("1_Utils/hipDispatchLatency", "hipDispatchLatency", "latency"),
    _sample("1_Utils/hipInfo", "hipInfo", "meminfo"),
    _sample("2_Cookbook/0_MatrixTranspose", "MatrixTranspose"),
    _sample("2_Cookbook/1_hipEvent", "hipEvent"),
    _sample("2_Cookbook/3_shared_memory", "sharedMemory"),
    _sample("2_Cookbook/4_shfl", "shfl"),
    _sample("2_Cookbook/5_2dshfl", "2dshfl"),
    _sample("2_Cookbook/6_dynamic_shared", "dynamic_shared"),
    _sample("2_Cookbook/7_streams", "stream"),
    _sample("2_Cookbook/9_unroll", "unroll"),
    _sample("2_Cookbook/10_inline_asm", "inline_asm"),
    _sample("2_Cookbook/11_texture_driver", "texture2dDrv"),
    _sample("2_Cookbook/12_cmake_hip_add_executable", "MatrixTranspose1"),
    _sample("2_Cookbook/13_occupancy", "occupancy"),
    _sample("2_Cookbook/14_gpu_arch", "gpuarch", "success", only_arch="gfx908"),
    _sample("2_Cookbook/15_static_library/device_functions", "test_device_static"),
    _sample("2_Cookbook/15_static_library/host_functions", "test_opt_static"),
    _sample("2_Cookbook/16_assembly_to_executable", "square_asm.out", own_arch_detection=True),
    _sample("2_Cookbook/17_llvm_ir_to_executable", "square_ir.out", own_arch_detection=True),
    _sample("2_Cookbook/18_cmake_hip_device", "test_cpp"),
    _FullSample(
        "2_Cookbook/19_cmake_lang",
        (("test_cpp1", "passed"), ("test_fortran", "fortran")),
        cmake_args=("-DCMAKE_Fortran_COMPILER=gfortran",),
    ),
    # Legacy builds this one with CXX=amdclang++.
    _sample(
        "2_Cookbook/21_cmake_hip_cxx_clang",
        "square1",
        cmake_args=("-DCMAKE_CXX_COMPILER={rock_dir}/lib/llvm/bin/amdclang++",),
        compiler_mode="none",
    ),
    _sample("2_Cookbook/22_cmake_hip_lang", "square2"),
    _sample("2_Cookbook/23_cmake_hiprtc", "test", "completed"),
]

_FULL_MULTI_GPU_SAMPLES = [_sample("2_Cookbook/8_peer2peer", "peer2peer")]


def _kernel_log(target_executor) -> str | None:
    """Return the kernel log, or ``None`` when neither ``dmesg`` nor ``sudo -n dmesg`` can read it."""
    for cmd in ("dmesg", "sudo -n dmesg"):
        result = target_executor.run(f"{cmd} 2>/dev/null", timeout=60.0)
        if result.ok and (result.stdout or "").strip():
            return result.stdout
    return None


def _run_full_sample(target_executor, ld_path: dict, rock_dir: str, hip_sample_build, built_binary, sample) -> None:
    """Build one legacy sample, run each of its executables in the build dir, apply the legacy rules."""
    first_exe = sample.executables[0][0]
    cmake_args = [arg.format(rock_dir=rock_dir) for arg in sample.cmake_args]
    binary = hip_sample_build(
        sample.path,
        first_exe,
        compiler_mode=sample.compiler_mode,
        extra_cmake_args=cmake_args or None,
        gpu_arch="" if sample.own_arch_detection else None,
    )
    build_dir = os.path.dirname(binary)
    ld = ld_path["LD_LIBRARY_PATH"]
    for exe, rule in sample.executables:
        built_binary(os.path.join(build_dir, exe), exe)
        before = _kernel_log(target_executor)
        # Run from the build dir: several samples load a code object (.code) next to the binary.
        result = target_executor.run(
            f"cd {shlex.quote(build_dir)} && env LD_LIBRARY_PATH={ld} ROCM_PATH={rock_dir} ./{exe}",
            timeout=600.0,
        )
        output = result.stdout or ""
        assert result.ok, (
            f"hip sample {sample.path} ({exe}) failed (exit={result.exit_code}):\n"
            f"stdout: {output[-2000:]}\nstderr: {(result.stderr or '')[-1000:]}"
        )
        assert _PASS_RULES[rule](
            output
        ), f"hip sample {sample.path} ({exe}) failed the legacy '{rule}' rule:\n{output[-2000:]}"
        after = _kernel_log(target_executor) if before is not None else None
        if after is not None:
            seen = set(before.splitlines())
            faults = [
                line for line in after.splitlines() if line not in seen and any(m in line for m in _GPU_FAULT_MARKERS)
            ]
            assert not faults, f"hip sample {sample.path} ({exe}): GPU fault in the kernel log:\n" + "\n".join(
                faults[:10]
            )


@pytest.mark.ci.weekly
@pytest.mark.runtime.medium
@pytest.mark.parametrize("sample", _FULL_SAMPLES, ids=[s.path for s in _FULL_SAMPLES])
def test_hip_samples_full(
    target_executor,
    ld_path: dict,
    rock_dir: str,
    gpu_arch: str | None,
    hip_sample_build,
    built_binary,
    sample: _FullSample,
):
    """Build and run one sample of the legacy hip-samples cell with its legacy pass rule."""
    if sample.only_arch and not (gpu_arch or "").startswith(sample.only_arch):
        pytest.skip(f"{sample.path} runs only on {sample.only_arch}, as in the legacy cell")
    _run_full_sample(target_executor, ld_path, rock_dir, hip_sample_build, built_binary, sample)


@pytest.mark.ci.weekly
@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count(2)
@pytest.mark.runtime.medium
@pytest.mark.parametrize("sample", _FULL_MULTI_GPU_SAMPLES, ids=[s.path for s in _FULL_MULTI_GPU_SAMPLES])
def test_hip_samples_full_multi_gpu(
    target_executor,
    ld_path: dict,
    rock_dir: str,
    hip_sample_build,
    built_binary,
    sample: _FullSample,
):
    """Build and run the legacy cell's multi-GPU sample across at least 2 GPUs."""
    _run_full_sample(target_executor, ld_path, rock_dir, hip_sample_build, built_binary, sample)


@pytest.mark.ci.weekly
@pytest.mark.runtime.fast
def test_hip_samples_full_fault_scan(target_executor):
    """The full samples' GPU-fault scan needs a readable kernel log."""
    assert _kernel_log(target_executor) is not None, (
        "the kernel log is not readable here (dmesg needs CAP_SYSLOG under kernel.dmesg_restrict=1, and "
        "sudo -n dmesg failed), so test_hip_samples_full cannot scan for the GPU faults the legacy cell checks"
    )
