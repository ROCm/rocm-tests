# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Build and run the upstream HIP samples.

``test_hip_samples`` (ci.standard) builds 9 single-GPU samples with their own CMake
projects, runs them, and requires ``PASSED`` or ``Passed`` and no ``FAILED``.

``test_hip_samples_full`` and ``test_hip_samples_full_multi_gpu`` (nightly, as the
legacy suite ran them) run the full list of 29 samples, with per-sample pass rules: the
dispatch-latency line, a non-zero ``memInfo.total``, ``success`` for 14_gpu_arch
(gfx908 only) and ``completed`` for the hiprtc sample. Where a sample builds more
than one executable, every executable is run. 11_texture_driver is skipped on a
device without image support. After each run the kernel log is scanned for amdgpu
page faults that name the sample's process; ``test_hip_samples_full_fault_scan``
skips with the reason when the kernel log cannot be read (as in a CI container), so
a missing scan shows in the report.

Each sample is built by a fixture before the test reserves a GPU, so a build
failure is a setup error. The samples come from rocm-systems at the commit the
installed ROCm was built from (see ``hip_samples_repo``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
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

_LATENCY_RE = re.compile(r"Batch dispatch latency:\s+\d+\.\d+\s+us,\s+std:\s+\d+\.\d+\s+us")
_MEMINFO_RE = re.compile(r"memInfo\.total:\s+(\d+\.\d+) GB")

# Pass rule per executable. "passed" also rejects FAILED, because some samples print
# one verdict per check and still exit 0. "completed" rejects the sample's own
# "Validation failed." lines.
_PASS_RULES = {
    "passed": lambda out: "FAILED" not in out and ("PASSED" in out or "Passed" in out),
    "latency": lambda out: _LATENCY_RE.search(out) is not None,
    "meminfo": lambda out: any(float(v) > 0 for v in _MEMINFO_RE.findall(out)),
    "success": lambda out: "success" in out,
    "completed": lambda out: "completed" in out and "Validation failed." not in out,
    "fortran": lambda out: "Succeeded testing Fortran!" in out,
}

# 11_texture_driver prints this, and then PASSED, on a device without image support.
_NO_IMAGE_SUPPORT = "Texture is not support on the device. Skipped."


def _check_pass_rule(output: str, what: str, rule: str = "passed") -> None:
    """Assert a sample's pass rule; skip a sample that reports the device has no image support."""
    if _NO_IMAGE_SUPPORT in output:
        pytest.skip(f"{what}: the device has no image support")
    assert _PASS_RULES[rule](output), f"{what} failed the '{rule}' rule:\n{output[-2000:]}"


@pytest.mark.ci.standard
@pytest.mark.runtime.medium
@pytest.mark.parametrize("hip_sample", _SAMPLES, ids=[s[0] for s in _SAMPLES], indirect=True)
def test_hip_samples(hip_sample: tuple[str, str], target_executor, ld_path: dict, rock_dir: str):
    """Run one HIP sample built with its own CMake project and apply the ``passed`` rule."""
    sample_path, binary = hip_sample
    ld = ld_path["LD_LIBRARY_PATH"]
    result = target_executor.run(f"env LD_LIBRARY_PATH={ld} ROCM_PATH={rock_dir} {binary}")
    assert result.ok, (
        f"hip sample {sample_path} run failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    _check_pass_rule(result.stdout, f"hip sample {sample_path}")


# --- Full sample list ---------------------------------------------------------


@dataclass(frozen=True)
class _FullSample:
    """One sample of the full list: its path, executables with their pass rules, and build options."""

    path: str
    executables: tuple[tuple[str, str], ...]
    cmake_args: tuple[str, ...] = field(default=())
    compiler_mode: str = "optional_cxx_hip"
    only_arch: str | None = None
    # These samples append amdgpu-arch's result to GPU_ARCH themselves, so passing
    # -DGPU_ARCH as well gives the offload bundler a duplicate target. They get the
    # session arch through OFFLOAD_ARCH_STR instead: amdgpu-arch can print the full
    # target ID (gfx950:sramecc+:xnack-), and its colons break their make rules.
    own_arch_detection: bool = False
    # Builds a Fortran executable; hip_full_sample picks the Fortran compiler.
    fortran: bool = False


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
    _FullSample("2_Cookbook/19_cmake_lang", (("test_cpp1", "passed"), ("test_fortran", "fortran")), fortran=True),
    # This one builds with CXX=amdclang++.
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


def _kernel_log_reader(target_executor) -> str | None:
    """Return ``dmesg`` or ``sudo -n dmesg``, whichever can read the kernel log here, else ``None``."""
    for cmd in ("dmesg", "sudo -n dmesg"):
        if target_executor.run(f"{cmd} 2>/dev/null | grep -q .", timeout=60.0).ok:
            return cmd
    return None


def _gpu_fault_lines(target_executor, reader: str, exe: str) -> set[str]:
    """Return the kernel log's amdgpu page-fault lines that name ``exe``'s process.

    The grep runs on the node because the executor copies command output into the
    test's artifact log.
    """
    # amdgpu prints "process <name> pid" on, or right after, the page-fault line, and
    # the kernel truncates a process name to 15 characters.
    named = shlex.quote(f"process {exe[:15]} pid")
    result = target_executor.run(f"{reader} 2>/dev/null | grep -A1 -F 'page fault' | grep -F {named}", timeout=60.0)
    return set((result.stdout or "").splitlines())


def _run_full_sample(target_executor, ld_path: dict, rock_dir: str, sample: _FullSample, build_dir: str) -> None:
    """Run each executable of a built sample in its build dir and apply its pass rule."""
    ld = ld_path["LD_LIBRARY_PATH"]
    reader = _kernel_log_reader(target_executor)
    for exe, rule in sample.executables:
        what = f"hip sample {sample.path} ({exe})"
        before = _gpu_fault_lines(target_executor, reader, exe) if reader else set()
        # Run from the build dir: several samples load a code object (.code) next to the binary.
        result = target_executor.run(
            f"cd {shlex.quote(build_dir)} && env LD_LIBRARY_PATH={ld} ROCM_PATH={rock_dir} ./{exe}",
            timeout=600.0,
        )
        output = result.stdout or ""
        assert result.ok, (
            f"{what} failed (exit={result.exit_code}):\n"
            f"stdout: {output[-2000:]}\nstderr: {(result.stderr or '')[-1000:]}"
        )
        _check_pass_rule(output, what, rule)
        if reader:
            faults = sorted(_gpu_fault_lines(target_executor, reader, exe) - before)
            assert not faults, f"{what}: GPU page fault in the kernel log:\n" + "\n".join(faults[:10])


@pytest.mark.ci.comprehensive
@pytest.mark.runtime.medium
@pytest.mark.parametrize("hip_full_sample", _FULL_SAMPLES, ids=[s.path for s in _FULL_SAMPLES], indirect=True)
def test_hip_samples_full(hip_full_sample: tuple[_FullSample, str], target_executor, ld_path: dict, rock_dir: str):
    """Run one sample of the full list with its pass rule."""
    _run_full_sample(target_executor, ld_path, rock_dir, *hip_full_sample)


@pytest.mark.ci.comprehensive
@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count(2)
@pytest.mark.runtime.medium
@pytest.mark.parametrize(
    "hip_full_sample", _FULL_MULTI_GPU_SAMPLES, ids=[s.path for s in _FULL_MULTI_GPU_SAMPLES], indirect=True
)
def test_hip_samples_full_multi_gpu(
    hip_full_sample: tuple[_FullSample, str], target_executor, ld_path: dict, rock_dir: str
):
    """Run the multi-GPU sample across at least 2 GPUs."""
    _run_full_sample(target_executor, ld_path, rock_dir, *hip_full_sample)


@pytest.mark.ci.comprehensive
@pytest.mark.runtime.fast
def test_hip_samples_full_fault_scan(target_executor):
    """Report whether the full samples' GPU-fault scan can read the kernel log; skip with the reason if not."""
    if _kernel_log_reader(target_executor) is None:
        pytest.skip(
            "the kernel log is not readable here (dmesg needs CAP_SYSLOG under kernel.dmesg_restrict=1, and "
            "sudo -n dmesg failed), so test_hip_samples_full did not scan for GPU faults"
        )
