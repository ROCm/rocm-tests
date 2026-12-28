# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
conftest.py -- CMake build fixtures for tests/e2e/rocm_libs/.

Each binary has its own cmake_build_dir call with ``target=`` so that running
a single test file compiles only the binary that test needs.

Build output layout::

    output/test-binaries/rocm_libs/small_sliding_contact/small_sliding_contact
    output/test-binaries/rocm_libs/jacobian_svd_multistream/jacobian_svd_multistream
    output/test-binaries/rocm_libs/equilibration_batch_kalman/equilibration_batch_kalman
    output/test-binaries/rocm_libs/async_mixed_precision_workflow/async_mixed_precision_workflow
    output/test-binaries/rocm_libs/sparse_csrrf_analysis_reuse/sparse_csrrf_analysis_reuse
    output/test-binaries/rocm_libs/hip_mempool_probe/hip_mempool_probe
    output/test-binaries/rocm_libs/hipblas_samples/build/clients/staging/
    output/test-binaries/rocm_libs/hip_complex_her2/hip_complex_her2
    output/test-binaries/rocm_libs/miopen_np_nts_tensors/miopen_np_nts_tensors
"""

from __future__ import annotations

import contextlib
import logging
import os
import pathlib
import shlex

import pytest

from framework.rocm.libs.stack import get_rocm_version
from tests.e2e.rocm_libs._workload import HIP_MEM_POOL_ENV

logger = logging.getLogger(__name__)

_CORE_SRC = "tests/e2e/rocm_libs/src"

# Windows binaries carry an .exe suffix; the CMake target name does not.
_EXE = ".exe" if os.name == "nt" else ""

# ---------------------------------------------------------------------------
# hipBLAS samples — sparse clone of ROCm/rocm-libraries
# ---------------------------------------------------------------------------
_HIPBLAS_LIBRARIES_REPO = "https://github.com/ROCm/rocm-libraries.git"
_HIPBLAS_SPARSE_PROJECT = "projects/hipblas"
# Sentinel binary: its presence means all samples were built successfully
_HIPBLAS_SAMPLE_SENTINEL = "hipblas-example-sgemm"
# Default branch — override with HIPBLAS_LIBRARIES_REF env var when needed
_HIPBLAS_LIBRARIES_REF = os.environ.get("HIPBLAS_LIBRARIES_REF", "develop")


def check_rocblas_library(rock_dir: str, remote: bool = False, cmake_executor=None) -> None:
    """Fail with an actionable message if ``librocblas.so`` is absent from the ROCm install.

    Args:
        rock_dir:       Path to the ROCm/TheRock install root.
        remote:         When ``True``, delegate the filesystem check to ``cmake_executor`` via SSH.
        cmake_executor: Session-scoped ``SshExecutor``; required when ``remote=True``.
    """
    fail_msg = (
        f"rocBLAS library not found under {rock_dir}/lib — "
        "ensure the rocblas artifact was downloaded and extracted correctly."
    )
    if os.name == "nt" and not remote:
        # Windows installs ship the rocBLAS runtime as a DLL under bin/.
        if not list((pathlib.Path(rock_dir) / "bin").glob("rocblas*.dll")):
            pytest.fail(f"rocBLAS DLL not found under {rock_dir}/bin — ensure the rocblas artifact was installed.")
        return
    if remote:
        if cmake_executor is not None:
            result = cmake_executor.run(f"ls {rock_dir}/lib/librocblas.so* 2>/dev/null")
            if not result.ok or not result.stdout.strip():
                pytest.fail(fail_msg)
        return
    lib_dir = pathlib.Path(rock_dir) / "lib"
    if not list(lib_dir.glob("librocblas.so*")):
        pytest.fail(fail_msg)


@pytest.fixture(scope="session")
def rocblas_library_guard(rock_dir: str, cmake_executor) -> None:
    """Session-scoped guard: fail early if rocBLAS is absent from the ROCm install.

    Tests declare this fixture to avoid threading ``rock_dir`` and ``cmake_executor``
    through their own signatures.
    """
    check_rocblas_library(rock_dir, remote=cmake_executor is not None, cmake_executor=cmake_executor)


def _rocblas_sample_dir_candidates(executor, rock_dir: str) -> list[str]:
    """Folders that can hold the rocBLAS samples, in search order.

    ``<rock_dir>/bin``; for a TheRock wheel (``_rocm_sdk_devel``) the sibling
    ``_rocm_sdk_core/bin`` and ``_rocm_sdk_libraries*/bin``; then
    ``<rock_dir>/core-<major.minor>/bin`` for this install's version only, so
    another version's samples are never picked up.
    """
    rock = rock_dir.rstrip("/")
    dirs = [f"{rock}/bin"]
    if os.path.basename(rock) == "_rocm_sdk_devel":
        parent = os.path.dirname(rock)
        dirs.append(f"{parent}/_rocm_sdk_core/bin")
        listed = executor.run(f"ls -d {shlex.quote(parent)}/_rocm_sdk_libraries*/bin 2>/dev/null")
        dirs.extend(sorted((listed.stdout or "").split()))
    version = (get_rocm_version(executor, rock) or "").split("-", 1)[0]
    major_minor = ".".join(version.split(".")[:2])
    if major_minor:
        dirs.append(f"{rock}/core-{major_minor}/bin")
    return list(dict.fromkeys(dirs))


@pytest.fixture(scope="session")
def _rocblas_samples_dir_cache() -> dict:
    return {}


@pytest.fixture
def rocblas_samples_bin_dir(target_executor, rock_dir: str, _rocblas_samples_dir_cache: dict):
    """Return a lookup: sample names -> first candidate folder holding all of them.

    Falls back to ``<rock_dir>/bin`` when no folder has the full set, so the
    missing sample fails with a not-found error.
    """

    def _find(samples: list[str]) -> str:
        key = tuple(samples)
        if key not in _rocblas_samples_dir_cache:
            candidates = _rocblas_sample_dir_candidates(target_executor, rock_dir)
            found = None
            for bin_dir in candidates:
                checks = " && ".join(f"[ -f {shlex.quote(f'{bin_dir}/{name}')} ]" for name in samples)
                if target_executor.run(checks).ok:
                    found = bin_dir
                    break
            if found is None:
                found = candidates[0]
                logger.warning("No folder holds every rocBLAS sample (searched: %s)", ", ".join(candidates))
            logger.info("rocBLAS samples folder: %s", found)
            _rocblas_samples_dir_cache[key] = found
        return _rocblas_samples_dir_cache[key]

    return _find


_COMMON_BUILD_KWARGS = dict(
    src=_CORE_SRC,
    compiler_mode="optional_cxx_hip",
    sync_dirs=[_CORE_SRC],
)


@pytest.fixture(scope="session")
def small_sliding_contact_binary(gpu_arch: str | None, cmake_build_dir, require_gpu_arch_for, built_binary) -> str:
    """Compile and return the small sliding-contact sparse solve workload."""
    require_gpu_arch_for("rocm_libs")
    build_dir = cmake_build_dir(
        **_COMMON_BUILD_KWARGS,
        subdir="rocm_libs/small_sliding_contact",
        gpu_arch=gpu_arch,
        label="rocm_libs/small_sliding_contact",
        artifact="small_sliding_contact" + _EXE,
        target="small_sliding_contact",
    )
    return str(built_binary(os.path.join(build_dir, "small_sliding_contact" + _EXE), "small_sliding_contact"))


@pytest.fixture(scope="session")
def jacobian_svd_multistream_binary(gpu_arch: str | None, cmake_build_dir, require_gpu_arch_for, built_binary) -> str:
    """Compile and return the multi-stream Jacobian/SVD workload binary."""
    require_gpu_arch_for("rocm_libs")
    build_dir = cmake_build_dir(
        **_COMMON_BUILD_KWARGS,
        subdir="rocm_libs/jacobian_svd_multistream",
        gpu_arch=gpu_arch,
        label="rocm_libs/jacobian_svd_multistream",
        artifact="jacobian_svd_multistream" + _EXE,
        target="jacobian_svd_multistream",
    )
    return str(built_binary(os.path.join(build_dir, "jacobian_svd_multistream" + _EXE), "jacobian_svd_multistream"))


@pytest.fixture(scope="session")
def equilibration_batch_kalman_binary(gpu_arch: str | None, cmake_build_dir, require_gpu_arch_for, built_binary) -> str:
    """Compile and return the batched equilibration/Kalman workload binary."""
    require_gpu_arch_for("rocm_libs")
    build_dir = cmake_build_dir(
        **_COMMON_BUILD_KWARGS,
        subdir="rocm_libs/equilibration_batch_kalman",
        gpu_arch=gpu_arch,
        label="rocm_libs/equilibration_batch_kalman",
        artifact="equilibration_batch_kalman" + _EXE,
        target="equilibration_batch_kalman",
    )
    return str(built_binary(os.path.join(build_dir, "equilibration_batch_kalman" + _EXE), "equilibration_batch_kalman"))


@pytest.fixture(scope="session")
def async_mixed_precision_workflow_binary(
    gpu_arch: str | None, cmake_build_dir, require_gpu_arch_for, built_binary
) -> str:
    """Compile and return the async mixed-precision ROCm libraries workflow binary."""
    require_gpu_arch_for("rocm_libs")
    build_dir = cmake_build_dir(
        **_COMMON_BUILD_KWARGS,
        subdir="rocm_libs/async_mixed_precision_workflow",
        gpu_arch=gpu_arch,
        label="rocm_libs/async_mixed_precision_workflow",
        artifact="async_mixed_precision_workflow" + _EXE,
        target="async_mixed_precision_workflow",
    )
    binary = built_binary(
        os.path.join(build_dir, "async_mixed_precision_workflow" + _EXE), "async_mixed_precision_workflow"
    )
    return str(binary)


@pytest.fixture(scope="session")
def sparse_csrrf_analysis_reuse_binary(
    gpu_arch: str | None, cmake_build_dir, require_gpu_arch_for, built_binary
) -> str:
    """Compile and return the sparse CSR refactorization analysis-reuse workload."""
    require_gpu_arch_for("rocm_libs")
    build_dir = cmake_build_dir(
        **_COMMON_BUILD_KWARGS,
        subdir="rocm_libs/sparse_csrrf_analysis_reuse",
        gpu_arch=gpu_arch,
        label="rocm_libs/sparse_csrrf_analysis_reuse",
        artifact="sparse_csrrf_analysis_reuse" + _EXE,
        target="sparse_csrrf_analysis_reuse",
    )
    return str(
        built_binary(os.path.join(build_dir, "sparse_csrrf_analysis_reuse" + _EXE), "sparse_csrrf_analysis_reuse")
    )


@pytest.fixture(scope="session")
def hip_mempool_probe_binary(gpu_arch: str | None, cmake_build_dir, require_gpu_arch_for, built_binary) -> str:
    """Compile and return the HIP stream-ordered memory pool capability probe.

    Returns ``""`` on Windows: the probe only drives a Linux workaround, so nothing is built there.
    """
    if os.name == "nt":
        return ""
    require_gpu_arch_for("rocm_libs")
    build_dir = cmake_build_dir(
        **_COMMON_BUILD_KWARGS,
        subdir="rocm_libs/hip_mempool_probe",
        gpu_arch=gpu_arch,
        label="rocm_libs/hip_mempool_probe",
        artifact="hip_mempool_probe",
        target="hip_mempool_probe",
    )
    return str(built_binary(os.path.join(build_dir, "hip_mempool_probe"), "hip_mempool_probe"))


@pytest.fixture(scope="session")
def hip_complex_her2_binary(gpu_arch: str | None, cmake_build_dir, require_gpu_arch_for, built_binary) -> str:
    """Compile and return the HIP complex API header workload (rocblas_cher2 via hipFloatComplex)."""
    require_gpu_arch_for("rocm_libs")
    build_dir = cmake_build_dir(
        **_COMMON_BUILD_KWARGS,
        subdir="rocm_libs/hip_complex_her2",
        gpu_arch=gpu_arch,
        label="rocm_libs/hip_complex_her2",
        artifact="hip_complex_her2",
        target="hip_complex_her2",
    )
    return str(built_binary(os.path.join(build_dir, "hip_complex_her2"), "hip_complex_her2"))


@pytest.fixture(scope="session")
def miopen_np_nts_tensors_binary(
    gpu_arch: str | None, cmake_build_dir, require_gpu_arch_for, built_binary, node_pool
) -> str:
    """Compile and return the MIOpen NP-NTS tensor convolution binary."""
    # If gpu_arch is not provided via CLI, try to detect from the GPU pool.
    resolved_gpu_arch = gpu_arch
    if not resolved_gpu_arch and node_pool:
        with contextlib.suppress(StopIteration, AttributeError):
            resolved_gpu_arch = next(iter(node_pool.gpus)).arch
    if not resolved_gpu_arch:
        require_gpu_arch_for("rocm_libs")
    build_dir = cmake_build_dir(
        **_COMMON_BUILD_KWARGS,
        subdir="rocm_libs/miopen_np_nts_tensors",
        gpu_arch=resolved_gpu_arch,
        label="rocm_libs/miopen_np_nts_tensors",
        artifact="miopen_np_nts_tensors" + _EXE,
        target="miopen_np_nts_tensors",
    )
    return str(built_binary(os.path.join(build_dir, "miopen_np_nts_tensors" + _EXE), "miopen_np_nts_tensors"))


@pytest.fixture(scope="session")
def _hip_mempool_env_cache() -> dict[str, str]:
    """Session cache: host identity -> extra env prefix for the solver run command.

    Probing once per host avoids re-running the capability probe for every test
    that lands on the same node in a fleet run.
    """
    return {}


@pytest.fixture
def hip_mempool_env(target_executor, ld_path: dict, hip_mempool_probe_binary: str, _hip_mempool_env_cache: dict) -> str:
    """Return the env-var prefix needed for the HIP stream-ordered memory pool.

    The probe runs on the node selected by ``target_executor``.  If VM-backed
    async pools are unavailable, the fixture returns the legacy
    ``DEBUG_HIP_MEM_POOL_VMHEAP=0`` prefix; otherwise it returns ``""``.  The
    decision is cached per host and does not change workload sizing or pass/fail
    criteria.
    """
    if os.name == "nt":
        # The workaround is for Linux amdgpu stacks without HIP virtual-memory
        # management. It does not apply on Windows, so skip the probe.
        return ""
    ld = ld_path["LD_LIBRARY_PATH"]
    first = next(iter(target_executor))
    host_key = getattr(getattr(first, "node_spec", None), "label", None) or type(first).__name__

    if host_key not in _hip_mempool_env_cache:
        probe = target_executor.run(f"env LD_LIBRARY_PATH={ld} {hip_mempool_probe_binary}")
        stdout = probe.stdout or ""
        if "VMM_POOL=1" in stdout:
            decision = ""
            logger.info("HIP mem-pool probe on %s: VM-backed async pool works; no workaround.", host_key)
        elif "VMM_POOL=0" in stdout:
            decision = HIP_MEM_POOL_ENV
            logger.warning(
                "HIP mem-pool probe on %s: async pool allocation failed (%s); applying %s.",
                host_key,
                stdout.strip(),
                HIP_MEM_POOL_ENV,
            )
        else:
            decision = ""
            logger.warning(
                "HIP mem-pool probe on %s inconclusive (%r); not applying workaround.", host_key, stdout.strip()
            )
        _hip_mempool_env_cache[host_key] = decision

    return str(_hip_mempool_env_cache[host_key])


# requested_gpu_count is provided by the shared suite-level conftest (tests/conftest.py).


# ---------------------------------------------------------------------------
# hipBLAS samples bin-dir fixture
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def hipblas_samples_bin_dir(
    rock_dir: str,
    compiler_build_dir: str,
    framework_config,
    external_build,
    cmake_build_dir,
    cmake_executor,
    gpu_arch: str | None,
) -> str:
    """Return the directory that contains the pre-built hipBLAS sample binaries.

    Resolution order:

    1. ``rock_dir/bin`` -- binaries shipped with the ``hipblas-samples`` package.
    2. Build from source using a sparse clone of ``ROCm/rocm-libraries`` via
       ``external_build.clone_repo`` + the framework's ``cmake_build_dir`` factory,
       which injects the ROCm compiler toolchain and explicit GPU arch.

    Returns:
        Absolute path to the directory containing the sample binaries.
    """
    if not rock_dir:
        pytest.fail("rock_dir is empty -- pass --rock-dir or set ROCK_DIR to the ROCm install path.")
    rocm_bin = os.path.join(rock_dir, "bin")
    sentinel_in_pkg = os.path.join(rocm_bin, _HIPBLAS_SAMPLE_SENTINEL)

    # --- 1. Pre-installed package -------------------------------------------
    if cmake_executor is not None:
        found_in_pkg = cmake_executor.run(f"test -f '{sentinel_in_pkg}'", timeout=15.0).ok
    else:
        found_in_pkg = os.path.isfile(sentinel_in_pkg)

    if found_in_pkg:
        logger.info("hipBLAS samples found pre-installed at %s", rocm_bin)
        return rocm_bin

    # --- 2. Build from source via framework cmake_build_dir -----------------
    if gpu_arch is None:
        pytest.fail(
            "hipBLAS samples source build requires --gpu-arch; "
            "pre-install the hipblas-samples package or pass --gpu-arch."
        )

    build_timeout = float(framework_config.therock.build_timeout_secs)

    dest = pathlib.Path(compiler_build_dir) / "rocm_libs" / "hipblas_samples" / "rocm-libraries"
    repo_dir = external_build.clone_repo(
        _HIPBLAS_LIBRARIES_REPO,
        dest,
        ref=_HIPBLAS_LIBRARIES_REF,
        sparse_subtree=_HIPBLAS_SPARSE_PROJECT,
        timeout=build_timeout,
    )
    external_build.assert_license_present(repo_dir)

    # cmake_build_dir uses projects/hipblas as the CMake source tree (-S).
    # It injects CMAKE_PREFIX_PATH, CMAKE_CXX_COMPILER, and AMDGPU_TARGETS
    # from the framework's session config and gpu_arch, and handles xdist
    # locking + incremental-build caching automatically.
    build_dir = cmake_build_dir(
        src=str(repo_dir),
        subdir="rocm_libs/hipblas_samples",
        gpu_arch=gpu_arch,
        gpu_arch_var="AMDGPU_TARGETS",
        extra_cmake_args=[
            "-DBUILD_CLIENTS_SAMPLES=ON",
            "-DBUILD_CLIENTS_TESTS=OFF",
            "-DBUILD_CLIENTS_BENCHMARKS=OFF",
        ],
        artifact=_HIPBLAS_SAMPLE_SENTINEL,
        compiler_mode="auto",
    )

    staging_dir = os.path.join(build_dir, "clients", "staging")
    sentinel_in_build = os.path.join(staging_dir, _HIPBLAS_SAMPLE_SENTINEL)

    verify_ok = (
        cmake_executor.run(f"test -f '{sentinel_in_build}'", timeout=15.0).ok
        if cmake_executor is not None
        else os.path.isfile(sentinel_in_build)
    )
    if not verify_ok:
        pytest.fail(f"hipBLAS samples build completed but sentinel binary not found: {sentinel_in_build}")

    logger.info("hipBLAS samples built at %s", staging_dir)
    return staging_dir


# ---------------------------------------------------------------------------
# gemm_column_major_oob (hipBLASLt GEMM bounds regression, gfx1201 only)
# ---------------------------------------------------------------------------
_GEMM_OOB_SRC = "tests/e2e/rocm_libs/src/gemm_column_major_oob"
_GEMM_OOB_ARCH = "gfx1201"


@pytest.fixture(scope="session")
def gemm_column_major_oob_arch(gpu_arch: str | None, node_pool, require_gpu_arch_for) -> str:
    """Return the GPU arch for the column-major GEMM bounds test; skip unless it is gfx1201.

    Falls back to the first GPU in the node pool when ``--gpu-arch`` is not passed.
    """
    resolved = gpu_arch
    if not resolved and node_pool:
        with contextlib.suppress(StopIteration, AttributeError):
            resolved = next(iter(node_pool.gpus)).arch
    if not resolved:
        require_gpu_arch_for("rocm_libs/gemm_column_major_oob")
    if resolved != _GEMM_OOB_ARCH:
        pytest.skip(f"gemm_column_major_oob requires {_GEMM_OOB_ARCH}, got {resolved}")
    return str(resolved)


@pytest.fixture(scope="session")
def gemm_column_major_oob_binary(gemm_column_major_oob_arch: str, compile_binary, rock_dir: str) -> str:
    """Compile and return the hipBLASLt column-major GEMM bounds binary (hipcc, no CMake packages needed)."""
    if not rock_dir:
        pytest.fail("rock_dir is empty -- pass --rock-dir or set ROCK_DIR to the ROCm install path.")
    return compile_binary(
        src=f"{_GEMM_OOB_SRC}/gemm_column_major_oob.cpp",
        output_name="gemm_column_major_oob",
        include_dirs=[f"{rock_dir}/include"],
        std="c++17",
        opt="-O2",
        arch=gemm_column_major_oob_arch,
        extra_flags=[f"-L{rock_dir}/lib", "-lhipblaslt", "-lhipblas", "-lamdhip64"],
        subdir="rocm_libs/gemm_column_major_oob",
    )
