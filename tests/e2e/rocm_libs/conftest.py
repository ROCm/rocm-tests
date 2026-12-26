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
import json
import logging
import os
import pathlib
import shlex

import pytest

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


def _resolve_hipblas_libraries_ref(rock_dir: str, cmake_executor) -> str:
    """Pick the rocm-libraries ref for the hipBLAS samples build.

    ``HIPBLAS_LIBRARIES_REF`` if set, else the commit the installed ROCm was built
    from (TheRock manifest ``pin_sha``), else ``develop`` for installs without a
    manifest.
    """
    override = os.environ.get("HIPBLAS_LIBRARIES_REF")
    if override:
        return override
    manifest = f"{rock_dir}/share/therock/therock_manifest.json"
    if cmake_executor is not None:
        result = cmake_executor.run(f"cat {shlex.quote(manifest)}", timeout=60)
        raw = result.stdout if result.ok else None
    else:
        try:
            raw = pathlib.Path(manifest).read_text()
        except OSError:
            raw = None
    if raw:
        try:
            for sm in json.loads(raw).get("submodules", []):
                if sm.get("submodule_name") == "rocm-libraries" or "rocm-libraries" in sm.get("submodule_url", ""):
                    sha = sm.get("pin_sha")
                    if sha:
                        logger.info("hipBLAS samples: pinning rocm-libraries to manifest commit %s", sha)
                        return sha
        except ValueError as exc:
            logger.warning("hipBLAS samples: TheRock manifest is not valid JSON (%s)", exc)
    logger.warning("hipBLAS samples: no rocm-libraries pin_sha in %s; building from 'develop'", manifest)
    return "develop"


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


@pytest.fixture
def hipblas_samples_bin_dir(_os_deps_autouse, request: pytest.FixtureRequest) -> str:
    """Return the hipBLAS samples folder, resolved after the test's ``__OS_DEPS__`` install.

    The session build runs lazily from here so the Fortran compiler the samples
    need is installed before the first cmake configure.
    """
    return request.getfixturevalue("_hipblas_samples_session_dir")


@pytest.fixture(scope="session")
def _hipblas_samples_session_dir(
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
    2. Build only the samples (``SKIP_LIBRARY``) against the hipBLAS in
       ``rock_dir``, from a sparse clone of ``ROCm/rocm-libraries`` at the
       installed ROCm's commit (see ``_resolve_hipblas_libraries_ref``).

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

    ref = _resolve_hipblas_libraries_ref(rock_dir, cmake_executor)
    # One checkout per ref: a reused checkout lacks a commit the pin has moved to.
    repo_dir = external_build.clone_repo(
        _HIPBLAS_LIBRARIES_REPO,
        pathlib.Path(compiler_build_dir, "rocm_libs", "hipblas_samples", f"rocm-libraries-{ref.replace('/', '_')}"),
        ref=ref,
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
            # Link the samples against the installed hipBLAS, not a source build of it.
            "-DSKIP_LIBRARY=ON",
            f"-DHIPBLAS_LIBRARY_DIR={rock_dir}",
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
