# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""
conftest.py -- CMake build fixtures for tests/e2e/hip_runtime/.

Each test declares the binary fixture it needs; that fixture configures/builds
only the required target rather than compiling unrelated HIP runtime binaries:

- ``_hip_host_cmake_build_dir``   — builds ``hip_invalid_codeobject_load_test``
  (pure HIP driver API, no GPU kernels; does not require ``--gpu-arch``).
- ``_hip_stream_cmake_build_dir`` — builds ``multi_stream_serialization``
  (HIP kernel code; requires ``--gpu-arch`` so ``-DGPU_ARCH`` can be forwarded).
- ``_split_barrier_stress_build_dir`` — builds ``split_barrier_stress``
  (standalone cooperative-groups stress sample; requires ``--gpu-arch``).
- ``_cgroup_memory_exhaustion_build_dir`` — builds ``cgroup_memory_exhaustion_workload``
  (HIP submission under a saturated memory cgroup; requires ``--gpu-arch``).
- ``_multi_stream_queue_hang_build_dir`` — builds ``multi_stream_queue_hang``
  (host HIP memset/stream soak binary; no ``--gpu-arch`` required).
- ``_ipc_module_load_build_dir``  — builds ``ipc_alltoall_module_load``,
  ``ipc_dup_import_module_load``, and ``noop.hsaco`` (HIP IPC regression tests;
  requires ``--gpu-arch``).
- ``_hipmempool_import_affinity_build_dir`` — builds ``mempool_import_residency``
  and ``mempool_ipc_producer_consumer`` (memPool import device affinity;
  requires ``--gpu-arch``).
- ``_device_alloc_build_dir``     — builds ``device_side_alloc`` (in-kernel
  ``malloc``/``free`` from device code; requires ``--gpu-arch``).
- ``_multi_instance_build_dir``   — builds ``hip_multi_instance_app`` (self-
  verifying vector-add run as concurrent processes to exercise
  ``HIP_VISIBLE_DEVICES`` placement; requires ``--gpu-arch``).
- ``golden_workload_binary``  — builds ``golden_workload`` (SAXPY loop for
  partition isolation; requires ``--gpu-arch`` for HIP kernel offload).
- ``buggy_workload_binary``   — builds ``buggy_workload`` (fault-injection
  binary for partition isolation; requires ``--gpu-arch``).
- ``hip_device_count_binary`` — builds ``hip_device_count`` (driver-API only;
  prints ``hipGetDeviceCount()`` to stdout; does not require ``--gpu-arch``).
- ``hip_info_binary`` — builds ``hipInfo`` from the ROCm/hip-tests
  ``samples/1_Utils/hipInfo`` CMake project through ``hip_sample_build``.
- ``mixbench_hip_binary`` — clones ekondis/mixbench and builds ``mixbench-hip``
  (mixed compute/memory throughput microbenchmark; the upstream CMake project
  selects the HIP compiler itself, so no ``--gpu-arch`` is forwarded).
- ``hip_xnack_build`` — factory that compiles ``bit_extract`` for every
  xnack/sramecc target id of a gfx id, a binary plus ``-S`` assembly per
  variant (the caller passes the gfx id, so ``--gpu-arch`` is not used).
- ``mlp_request_server_binary`` — builds ``mlp_request_server`` (stream
  capture / graph replay; requires ``--gpu-arch``).
- ``capture_event_wait_probe_binary`` — builds ``capture_event_wait_probe``
  (HIP runtime API only; no ``--gpu-arch`` required).
- ``capture_secondary_stream_event_wait_loop_binary`` — builds
  ``capture_secondary_stream_event_wait_loop`` (fork/join capture via
  secondary-stream ``hipStreamWaitEvent``; requires ``--gpu-arch``).

Build output layout::

    output/test-binaries/hip_runtime/host_build/hip_invalid_codeobject_load_test
    output/test-binaries/hip_runtime/stream_build/multi_stream_serialization
    output/test-binaries/hip_runtime/split_barrier_stress/split_barrier_stress
    output/test-binaries/hip_runtime/cgroup_memory_exhaustion/cgroup_memory_exhaustion_workload
    output/test-binaries/hip_runtime/multi_stream_queue_hang/multi_stream_queue_hang
    output/test-binaries/hip_runtime/ipc_module_load/ipc_alltoall_module_load
    output/test-binaries/hip_runtime/ipc_module_load/ipc_dup_import_module_load
    output/test-binaries/hip_runtime/ipc_module_load/noop.hsaco
    output/test-binaries/hip_runtime/hipmempool_import_device_affinity/mempool_import_residency
    output/test-binaries/hip_runtime/hipmempool_import_device_affinity/mempool_ipc_producer_consumer
    output/test-binaries/hip_runtime/device_alloc_build/device_side_alloc
    output/test-binaries/hip_runtime/multi_instance_build/hip_multi_instance_app
    output/test-binaries/hip_runtime/partition_isolation/golden_workload
    output/test-binaries/hip_runtime/partition_isolation/buggy_workload
    output/test-binaries/hip_runtime/partition_isolation/hip_device_count
    output/test-binaries/hip_runtime/hip_samples/1_Utils_hipInfo/build/hipInfo
    output/test-binaries/hip_runtime/mps/rock_mps_test
    output/test-binaries/hip_runtime/mixbench/build/mixbench-hip
    output/test-binaries/hip_runtime/xnack/<gfx_id>/{XANY,XON,...,SOFFXOFF}{,.s}
    output/test-binaries/hip_runtime/mlp_request_server/mlp_request_server
    output/test-binaries/hip_runtime/capture_secondary_stream_event_wait_loop/capture_secondary_stream_event_wait_loop
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import pathlib
import shlex
import shutil

import pytest

from tests.e2e.hip_directed.conftest import _resolve_rocm_systems_ref

logger = logging.getLogger(__name__)
_EXE = ".exe" if os.name == "nt" else ""
_SRC_DIR = "tests/e2e/hip_runtime/src"
_SPLIT_BARRIER_SRC_DIR = "tests/e2e/hip_runtime/src/split_barrier_stress"
_CGROUP_MEM_SRC_DIR = "tests/e2e/hip_runtime/src/cgroup_memory_exhaustion"
_CGROUP_MEM_NAME = "cgroup_memory_exhaustion_gpu_hang"
_CGROUP_V1_MEMORY_ROOT = "/sys/fs/cgroup/memory"
_CGROUP_V1_UNLIMITED = 9223372036854771712
_CGROUP_V2_ROOT = "/sys/fs/cgroup"
_CGROUP_MEM_LIMIT_BYTES = 32 * 1024**3
_CGROUP_MEM_MIN_AVAILABLE_KIB = _CGROUP_MEM_LIMIT_BYTES // 1024
_MULTI_STREAM_QUEUE_HANG_SRC_DIR = "tests/e2e/hip_runtime/src/multi_stream_queue_hang"
_IPC_MODULE_LOAD_SRC_DIR = "tests/e2e/hip_runtime/src/ipc_module_load"
_HIPMEMPOOL_IMPORT_AFFINITY_SRC_DIR = "tests/e2e/hip_runtime/src/hipmempool_import_device_affinity"
_ROCK_MPS_SRC_DIR = "tests/e2e/hip_runtime/src/mps"
_PARTITION_ISO_SRC_DIR = "tests/e2e/hip_runtime/src/partition_isolation"
_PARTITION_ISO_SUBDIR = "hip_runtime/partition_isolation"
_XNACK_SRC = "tests/e2e/hip_runtime/src/xnack/bit_extract.cpp"
_MLP_REQUEST_SERVER_SRC = "tests/e2e/hip_runtime/src/mlp_request_server.cpp"
_CAPTURE_SECONDARY_STREAM_SRC = "tests/e2e/hip_runtime/src/capture_secondary_stream_event_wait_loop.cpp"

# Target-id features per bit_extract variant; XANY is built for the plain gfx id.
_XNACK_VARIANTS = {
    "XANY": "",
    "XON": "xnack+",
    "XOFF": "xnack-",
    "SON": "sramecc+",
    "SOFF": "sramecc-",
    "SONXON": "sramecc+:xnack+",
    "SONXOFF": "sramecc+:xnack-",
    "SOFFXON": "sramecc-:xnack+",
    "SOFFXOFF": "sramecc-:xnack-",
}

# HIP samples: rocm-systems projects/hip-tests/samples, cloned at runtime (never
# vendored) at the commit the installed ROCm was built from.
_ROCM_SYSTEMS_URL = "https://github.com/ROCm/rocm-systems.git"
_HIP_SAMPLES_SUBTREE = "projects/hip-tests/samples"

# ekondis/mixbench mixed compute/memory throughput microbenchmark.
# Cloned at runtime (never vendored); pin the ref via env override.
_MIXBENCH_URL = "https://github.com/ekondis/mixbench.git"
_MIXBENCH_REF = os.environ.get("ROCM_TEST_MIXBENCH_REF", "master")


@pytest.fixture(scope="session")
def _hip_host_cmake_build_dir(gpu_arch: str | None, cmake_build_dir, require_gpu_arch_for) -> str:
    """Build ``hip_invalid_codeobject_load_test`` (HIP driver API only).

    ``--gpu-arch`` is not needed on Linux. The Windows build compiles with hipcc
    directly, which always takes an offload architecture.
    """
    if os.name == "nt":
        require_gpu_arch_for("hip_runtime/host")
    return cmake_build_dir(
        src=_SRC_DIR,
        subdir="hip_runtime/host_build",
        gpu_arch=gpu_arch if os.name == "nt" else None,
        extra_cmake_args=["-DBUILD_HIP_KERNEL_TESTS=OFF"],
        compiler_mode="optional_auto",
        label="hip_runtime/host",
        sync_dirs=[_SRC_DIR],
        artifact="hip_invalid_codeobject_load_test" + _EXE,
    )


@pytest.fixture(scope="session")
def _hip_stream_cmake_build_dir(gpu_arch: str | None, cmake_build_dir, require_gpu_arch_for) -> str:
    """Build ``multi_stream_serialization`` (HIP kernel code; pass ``--gpu-arch``)."""
    require_gpu_arch_for("hip_runtime/stream")
    return cmake_build_dir(
        src=_SRC_DIR,
        subdir="hip_runtime/stream_build",
        gpu_arch=gpu_arch,
        extra_cmake_args=["-DBUILD_HOST_ONLY_TESTS=OFF"],
        compiler_mode="optional_cxx_hip",
        label="hip_runtime/stream",
        sync_dirs=[_SRC_DIR],
        artifact="multi_stream_serialization" + _EXE,
    )


@pytest.fixture(scope="session")
def _split_barrier_stress_build_dir(gpu_arch: str | None, cmake_build_dir, require_gpu_arch_for) -> str:
    """Build the vendored ``split_barrier_stress`` HIP cooperative-groups sample.

    The sample ships its own self-contained ``CMakeLists.txt`` and is built in
    its own subdirectory independent of the shared ``hip_runtime`` CMake project.
    Require the TheRock/ROCm HIP compiler because this test exercises HIP
    cooperative groups and must not silently fall back to a system compiler.
    """
    require_gpu_arch_for("hip_runtime/split_barrier_stress")
    return cmake_build_dir(
        src=_SPLIT_BARRIER_SRC_DIR,
        subdir="hip_runtime/split_barrier_stress",
        gpu_arch=gpu_arch,
        compiler_mode="cxx_hip",
        label="hip_runtime/split_barrier_stress",
        sync_dirs=[_SPLIT_BARRIER_SRC_DIR],
        artifact="split_barrier_stress",
        target="split_barrier_stress",
    )


@pytest.fixture(scope="session")
def _rock_mps_build_dir(gpu_arch: str | None, cmake_build_dir, require_gpu_arch_for) -> str:
    """Build the vendored ``rock_mps_test`` multi-process integration binary.

    Self-contained CMake project under ``src/mps``; all sources are compiled
    as HIP (cross-TU kernel launches), so ``--gpu-arch`` is required. Optional
    LIBRARY/COMPILER/MONITOR roles link hipBLASLt/hipRTC/amd_smi when present.
    """
    require_gpu_arch_for("hip_runtime/mps")
    return cmake_build_dir(
        src=_ROCK_MPS_SRC_DIR,
        subdir="hip_runtime/mps",
        gpu_arch=gpu_arch,
        compiler_mode="optional_cxx_hip",
        label="hip_runtime/mps",
        sync_dirs=[_ROCK_MPS_SRC_DIR],
        artifact="rock_mps_test",
        target="rock_mps_test",
    )


@pytest.fixture(scope="session")
def rock_mps_binary(_rock_mps_build_dir: str, built_binary) -> str:
    """Compiled ``rock_mps_test`` binary path."""
    return built_binary(os.path.join(_rock_mps_build_dir, "rock_mps_test"), "rock_mps_test")


@pytest.fixture(scope="session")
def hip_invalid_codeobject_load_binary(_hip_host_cmake_build_dir: str, built_binary) -> str:
    """Compiled ``hip_invalid_codeobject_load_test`` binary path."""
    return built_binary(
        os.path.join(_hip_host_cmake_build_dir, "hip_invalid_codeobject_load_test" + _EXE),
        "hip_invalid_codeobject_load_test",
    )


@pytest.fixture(scope="session")
def _hip_invalid_codeobject_load_cache() -> dict:
    return {}


@pytest.fixture
def hip_invalid_codeobject_load_run(
    target_executor,
    binary_cmd,
    rock_dir: str,
    hip_invalid_codeobject_load_binary: str,
    _hip_invalid_codeobject_load_cache: dict,
) -> dict:
    """Run every sub-test in one process; the result is cached per worker process for the session.

    Returns ``cases`` (case name -> its stdout lines, from its ``[RUN ]`` line
    up to the next one), ``failures`` (the ``FAIL:`` lines from stderr), and
    ``exit_code``.
    """
    if not _hip_invalid_codeobject_load_cache:
        result = target_executor.run(
            binary_cmd(hip_invalid_codeobject_load_binary, env={"ROCM_PATH": rock_dir}),
        )
        stdout, stderr = result.stdout or "", result.stderr or ""
        logger.info(
            "hip_invalid_codeobject_load_test exited %s\nstdout:\n%s\nstderr:\n%s", result.exit_code, stdout, stderr
        )
        cases: dict[str, list[str]] = {}
        current = None
        for line in stdout.splitlines():
            line = line.strip()
            if line.startswith("[RUN ]"):
                current = line[len("[RUN ]") :].strip()
                cases[current] = []
            elif current is not None:
                cases[current].append(line)
        _hip_invalid_codeobject_load_cache.update(
            cases=cases,
            failures=[line.strip() for line in stderr.splitlines() if "FAIL:" in line],
            exit_code=result.exit_code,
        )
    return _hip_invalid_codeobject_load_cache


@pytest.fixture(scope="session")
def multi_stream_serialization_binary(_hip_stream_cmake_build_dir: str, built_binary) -> str:
    """Compiled ``multi_stream_serialization`` binary path."""
    return built_binary(
        os.path.join(_hip_stream_cmake_build_dir, "multi_stream_serialization" + _EXE),
        "multi_stream_serialization",
    )


@pytest.fixture(scope="session")
def split_barrier_stress_binary(_split_barrier_stress_build_dir: str, built_binary) -> str:
    """Compiled ``split_barrier_stress`` binary path."""
    return built_binary(os.path.join(_split_barrier_stress_build_dir, "split_barrier_stress"), "split_barrier_stress")


@pytest.fixture(scope="session")
def _multi_stream_queue_hang_build_dir(cmake_build_dir) -> str:
    """Build the vendored ``multi_stream_queue_hang`` host HIP soak binary.

    Host driver-API only (no device kernels), so ``--gpu-arch`` is not required.
    Self-contained CMake project under ``src/multi_stream_queue_hang``.
    """
    return cmake_build_dir(
        src=_MULTI_STREAM_QUEUE_HANG_SRC_DIR,
        subdir="hip_runtime/multi_stream_queue_hang",
        compiler_mode="optional_auto",
        label="hip_runtime/multi_stream_queue_hang",
        sync_dirs=[_MULTI_STREAM_QUEUE_HANG_SRC_DIR],
        artifact="multi_stream_queue_hang",
        target="multi_stream_queue_hang",
    )


@pytest.fixture(scope="session")
def multi_stream_queue_hang_binary(_multi_stream_queue_hang_build_dir: str, built_binary) -> str:
    """Compiled ``multi_stream_queue_hang`` binary path."""
    return built_binary(
        os.path.join(_multi_stream_queue_hang_build_dir, "multi_stream_queue_hang"),
        "multi_stream_queue_hang",
    )


@pytest.fixture(scope="session")
def _ipc_module_load_build_dir(gpu_arch: str | None, cmake_build_dir, require_gpu_arch_for) -> str:
    """Build IPC module-load regression binaries and noop.hsaco (requires ``--gpu-arch``)."""
    require_gpu_arch_for("hip_runtime/ipc_module_load")
    return cmake_build_dir(
        src=_IPC_MODULE_LOAD_SRC_DIR,
        subdir="hip_runtime/ipc_module_load",
        gpu_arch=gpu_arch,
        compiler_mode="optional_cxx_hip",
        label="hip_runtime/ipc_module_load",
        sync_dirs=[_IPC_MODULE_LOAD_SRC_DIR],
        artifact="ipc_alltoall_module_load",
    )


@pytest.fixture(scope="session")
def ipc_alltoall_module_load_binary(_ipc_module_load_build_dir: str, built_binary) -> str:
    """Compiled ``ipc_alltoall_module_load`` binary path."""
    return built_binary(
        os.path.join(_ipc_module_load_build_dir, "ipc_alltoall_module_load"),
        "ipc_alltoall_module_load",
    )


@pytest.fixture(scope="session")
def ipc_dup_import_module_load_binary(_ipc_module_load_build_dir: str, built_binary) -> str:
    """Compiled ``ipc_dup_import_module_load`` binary path."""
    return built_binary(
        os.path.join(_ipc_module_load_build_dir, "ipc_dup_import_module_load"),
        "ipc_dup_import_module_load",
    )


@pytest.fixture(scope="session")
def _hipmempool_import_affinity_build_dir(gpu_arch: str | None, cmake_build_dir, require_gpu_arch_for) -> str:
    """Build memPool import device-affinity binaries (requires ``--gpu-arch``)."""
    require_gpu_arch_for("hip_runtime/hipmempool_import_device_affinity")
    return cmake_build_dir(
        src=_HIPMEMPOOL_IMPORT_AFFINITY_SRC_DIR,
        subdir="hip_runtime/hipmempool_import_device_affinity",
        gpu_arch=gpu_arch,
        compiler_mode="optional_cxx_hip",
        label="hip_runtime/hipmempool_import_device_affinity",
        sync_dirs=[_HIPMEMPOOL_IMPORT_AFFINITY_SRC_DIR],
        artifact="mempool_import_residency",
    )


@pytest.fixture(scope="session")
def mempool_import_residency_binary(_hipmempool_import_affinity_build_dir: str, built_binary) -> str:
    """Compiled ``mempool_import_residency`` binary path."""
    return built_binary(
        os.path.join(_hipmempool_import_affinity_build_dir, "mempool_import_residency"),
        "mempool_import_residency",
    )


@pytest.fixture(scope="session")
def mempool_ipc_producer_consumer_binary(_hipmempool_import_affinity_build_dir: str, built_binary) -> str:
    """Compiled ``mempool_ipc_producer_consumer`` binary path."""
    return built_binary(
        os.path.join(_hipmempool_import_affinity_build_dir, "mempool_ipc_producer_consumer"),
        "mempool_ipc_producer_consumer",
    )


@pytest.fixture(scope="session")
def _device_alloc_build_dir(gpu_arch: str | None, cmake_build_dir, require_gpu_arch_for) -> str:
    """Build ``device_side_alloc`` (HIP in-kernel allocation; pass ``--gpu-arch``)."""
    require_gpu_arch_for("hip_runtime/device_side_alloc")
    return cmake_build_dir(
        src=_SRC_DIR,
        subdir="hip_runtime/device_alloc_build",
        gpu_arch=gpu_arch,
        extra_cmake_args=[
            "-DBUILD_HOST_ONLY_TESTS=OFF",
            "-DBUILD_HIP_KERNEL_TESTS=OFF",
            "-DBUILD_DEVICE_ALLOC_TEST=ON",
        ],
        compiler_mode="optional_cxx_hip",
        label="hip_runtime/device_side_alloc",
        sync_dirs=[_SRC_DIR],
        artifact="device_side_alloc" + _EXE,
        target="device_side_alloc",
    )


@pytest.fixture(scope="session")
def device_side_alloc_binary(_device_alloc_build_dir: str, built_binary) -> str:
    """Compiled ``device_side_alloc`` binary path."""
    return built_binary(os.path.join(_device_alloc_build_dir, "device_side_alloc" + _EXE), "device_side_alloc")


@pytest.fixture(scope="session")
def _multi_instance_build_dir(gpu_arch: str | None, cmake_build_dir, require_gpu_arch_for) -> str:
    """Build ``hip_multi_instance_app`` (HIP kernel workload; pass ``--gpu-arch``)."""
    require_gpu_arch_for("hip_runtime/multi_instance")
    return cmake_build_dir(
        src=_SRC_DIR,
        subdir="hip_runtime/multi_instance_build",
        gpu_arch=gpu_arch,
        extra_cmake_args=[
            "-DBUILD_HOST_ONLY_TESTS=OFF",
            "-DBUILD_HIP_KERNEL_TESTS=OFF",
            "-DBUILD_MULTI_INSTANCE_TEST=ON",
        ],
        compiler_mode="optional_cxx_hip",
        label="hip_runtime/multi_instance",
        sync_dirs=[_SRC_DIR],
        artifact="hip_multi_instance_app",
        target="hip_multi_instance_app",
    )


@pytest.fixture(scope="session")
def hip_multi_instance_app_binary(_multi_instance_build_dir: str, built_binary) -> str:
    """Compiled ``hip_multi_instance_app`` binary path."""
    return built_binary(os.path.join(_multi_instance_build_dir, "hip_multi_instance_app"), "hip_multi_instance_app")


# Each HIP sample is its own CMake project, built with CMAKE_PREFIX_PATH pointing at
# ROCm. The HIP compiler is injected as well so CMake does not fall back to probing
# fixed ROCm install paths such as /opt/rocm.


@pytest.fixture(scope="session")
def hip_samples_repo(external_build, compiler_build_dir: str, rock_dir: str, cmake_executor) -> str:
    """Clone the HIP ``samples/`` subtree at the ROCm's pinned commit once per session; return its path."""
    dest = pathlib.Path(compiler_build_dir) / "hip_runtime" / "rocm-systems"
    samples_dir = external_build.clone_repo(
        _ROCM_SYSTEMS_URL,
        dest,
        ref=_resolve_rocm_systems_ref(rock_dir, cmake_executor),
        sparse_subtree=_HIP_SAMPLES_SUBTREE,
    )
    # Cone-mode sparse checkout materialises the files of each parent directory,
    # so hip-tests' LICENSE.md sits one level above the samples subtree.
    external_build.assert_license_present(samples_dir.parent)
    return str(samples_dir)


@pytest.fixture(scope="session")
def hip_sample_build(cmake_build_dir, hip_samples_repo: str, built_binary):
    """Return a factory that builds one HIP sample's CMake project and returns its binary path.

    Mirrors the legacy per-sample ``cmake .. -DCMAKE_PREFIX_PATH=<rocm>`` + ``make``:
    each sample is its own self-contained CMake project built into a dedicated
    sub-directory.  Session scope + fingerprint caching (``artifact=exec_name``)
    ensure each sample is configured/built at most once per session.
    """

    def _build(
        sample_relpath: str,
        exec_name: str,
        *,
        compiler_mode: str = "optional_cxx_hip",
        extra_cmake_args: list[str] | None = None,
        gpu_arch: str | None = None,
    ) -> str:
        sample_src = os.path.join(hip_samples_repo, *sample_relpath.split("/"))
        subdir = "hip_runtime/hip_samples/" + sample_relpath.replace("/", "_")
        build_dir = cmake_build_dir(
            src=sample_src,
            subdir=subdir,
            compiler_mode=compiler_mode,
            extra_cmake_args=extra_cmake_args,
            gpu_arch=gpu_arch,
            artifact=exec_name,
            label="hip_samples/" + sample_relpath,
        )
        return built_binary(os.path.join(build_dir, exec_name), exec_name)

    return _build


@pytest.fixture(scope="session")
def hip_sample_spirv_build(cmake_build_dir, hip_samples_repo: str, built_binary):
    """Return a factory that builds one HIP sample targeting SPIR-V."""

    def _build(sample_relpath: str, exec_name: str) -> str:
        sample_src = os.path.join(hip_samples_repo, *sample_relpath.split("/"))
        subdir = "hip_runtime/hip_samples_spirv/" + sample_relpath.replace("/", "_")
        build_dir = cmake_build_dir(
            src=sample_src,
            subdir=subdir,
            gpu_arch=None,
            extra_cmake_args=["-DCMAKE_HIP_ARCHITECTURES=amdgcnspirv"],
            compiler_mode="optional_cxx_hip",
            artifact=exec_name,
            label="hip_samples_spirv/" + sample_relpath,
        )
        return built_binary(os.path.join(build_dir, exec_name), exec_name)

    return _build


def _fortran_compiler(rock_dir: str, cmake_executor, label: str) -> str:
    """Return the ROCm install's flang, else ``gfortran`` on the build node; fail when neither is there."""
    for name in ("amdflang", "flang"):
        flang = os.path.join(rock_dir, "lib", "llvm", "bin", name)
        if cmake_executor is not None:
            found = cmake_executor.run(f"test -x {shlex.quote(flang)}", timeout=15.0).ok
        else:
            found = os.access(flang, os.X_OK)
        if found:
            return flang
    if cmake_executor is not None:
        result = cmake_executor.run("command -v gfortran", timeout=15.0)
        gfortran = result.stdout.strip() if result.ok else None
    else:
        gfortran = shutil.which("gfortran")
    if not gfortran:
        pytest.fail(
            f"{label} needs a Fortran compiler: gfortran on the build node or flang in the ROCm install "
            f"(looked for amdflang and flang under {rock_dir}/lib/llvm/bin)"
        )
    return gfortran


# The sample fixtures below are session-scoped and parametrized indirectly, one
# instance per sample. pytest sets up session fixtures before the function-scoped
# autouse fixture that reserves the test's GPU, so each sample is built first and a
# build failure is a setup error.


@pytest.fixture(scope="session")
def hip_sample(request, hip_sample_build) -> tuple[str, str]:
    """Build the ``(sample_path, exec_name)`` sample; return ``(sample_path, binary)``."""
    sample_path, exec_name = request.param
    return sample_path, hip_sample_build(sample_path, exec_name)


@pytest.fixture(scope="session")
def hip_sample_spirv(request, hip_sample_spirv_build) -> tuple[str, str]:
    """Build the ``(sample_path, exec_name)`` sample for SPIR-V; return ``(sample_path, binary)``."""
    sample_path, exec_name = request.param
    return sample_path, hip_sample_spirv_build(sample_path, exec_name)


@pytest.fixture(scope="session")
def hip_full_sample(request, hip_sample_build, built_binary, rock_dir: str, gpu_arch: str | None, cmake_executor):
    """Build one ``_FullSample`` of ``test_hip_samples`` with its options; return ``(sample, build_dir)``.

    A sample gated to another arch is skipped before it is built. A sample that picks
    its own targets gets the session arch, without target features, as ``OFFLOAD_ARCH_STR``.
    """
    sample = request.param
    if sample.only_arch and not (gpu_arch or "").startswith(sample.only_arch):
        pytest.skip(f"{sample.path} runs only on {sample.only_arch}")
    cmake_args = [arg.format(rock_dir=rock_dir) for arg in sample.cmake_args]
    if sample.fortran:
        cmake_args.append(f"-DCMAKE_Fortran_COMPILER={_fortran_compiler(rock_dir, cmake_executor, sample.path)}")
    if sample.own_arch_detection and gpu_arch:
        cmake_args.append(f"-DOFFLOAD_ARCH_STR=--offload-arch={gpu_arch.split(':')[0]}")
    binary = hip_sample_build(
        sample.path,
        sample.executables[0][0],
        compiler_mode=sample.compiler_mode,
        extra_cmake_args=cmake_args or None,
        gpu_arch="" if sample.own_arch_detection else None,
    )
    build_dir = os.path.dirname(binary)
    for exe, _ in sample.executables[1:]:
        built_binary(os.path.join(build_dir, exe), exe)
    return sample, build_dir


@pytest.fixture(scope="session")
def hip_info_binary(hip_sample_build) -> str:
    """Build the ``hipInfo`` utility from ROCm/hip-tests ``samples/1_Utils/hipInfo``."""
    return hip_sample_build("1_Utils/hipInfo", "hipInfo")


@pytest.fixture(scope="session")
def golden_workload_binary(compile_binary, require_gpu_arch_for) -> str:
    """Compile ``golden_workload`` for partition isolation testing."""
    require_gpu_arch_for("hip_runtime/partition_isolation/golden_workload")
    return compile_binary(
        src=f"{_PARTITION_ISO_SRC_DIR}/golden_workload.cpp",
        output_name="golden_workload",
        std="c++17",
        opt="-O0",
        extra_flags=["-g"],
        subdir=_PARTITION_ISO_SUBDIR,
    )


@pytest.fixture(scope="session")
def buggy_workload_binary(compile_binary, require_gpu_arch_for) -> str:
    """Compile ``buggy_workload`` for partition isolation testing."""
    require_gpu_arch_for("hip_runtime/partition_isolation/buggy_workload")
    return compile_binary(
        src=f"{_PARTITION_ISO_SRC_DIR}/buggy_workload.cpp",
        output_name="buggy_workload",
        std="c++17",
        opt="-O0",
        extra_flags=["-g"],
        subdir=_PARTITION_ISO_SUBDIR,
    )


@pytest.fixture(scope="session")
def hip_device_count_binary(compile_binary) -> str:
    """Compile ``hip_device_count`` (driver API only; no ``--gpu-arch`` required)."""
    return compile_binary(
        src=f"{_PARTITION_ISO_SRC_DIR}/hip_device_count.cpp",
        output_name="hip_device_count",
        std="c++17",
        opt="-O0",
        subdir=_PARTITION_ISO_SUBDIR,
    )


@pytest.fixture(scope="session")
def capture_event_wait_probe_binary(compile_binary) -> str:
    """Compile ``capture_event_wait_probe`` (HIP runtime API only; no ``--gpu-arch`` required)."""
    return compile_binary(
        src=f"{_SRC_DIR}/capture_event_wait_probe.cpp",
        output_name="capture_event_wait_probe",
        std="c++17",
        subdir="hip_runtime",
    )


@pytest.fixture(scope="session")
def mlp_request_server_binary(compile_binary, require_gpu_arch_for) -> str:
    """Compile ``mlp_request_server`` (HIP stream capture / graph runtime test)."""
    require_gpu_arch_for("hip_runtime/mlp_request_server")
    return compile_binary(
        src=_MLP_REQUEST_SERVER_SRC,
        output_name="mlp_request_server",
        std="c++17",
        opt="-O2",
        extra_flags=["-Wall", "-Wextra"],
        subdir="hip_runtime/mlp_request_server",
    )


@pytest.fixture(scope="session")
def capture_secondary_stream_event_wait_loop_binary(compile_binary, require_gpu_arch_for) -> str:
    """Compile ``capture_secondary_stream_event_wait_loop`` (fork/join stream capture)."""
    require_gpu_arch_for("hip_runtime/capture_secondary_stream_event_wait_loop")
    return compile_binary(
        src=_CAPTURE_SECONDARY_STREAM_SRC,
        output_name="capture_secondary_stream_event_wait_loop",
        std="c++17",
        opt="-O2",
        extra_flags=["-Wall", "-Wextra", "-pthread"],
        subdir="hip_runtime/capture_secondary_stream_event_wait_loop",
    )


@pytest.fixture(scope="session")
def _mixbench_repo(external_build, compiler_build_dir: str) -> str:
    """Clone ekondis/mixbench once per session; return the checkout path."""
    dest = pathlib.Path(compiler_build_dir) / "hip_runtime" / "mixbench"
    repo = external_build.clone_repo(_MIXBENCH_URL, dest, ref=_MIXBENCH_REF)
    external_build.assert_license_present(repo)
    return str(repo)


@pytest.fixture(scope="session")
def mixbench_hip_binary(cmake_build_dir, _mixbench_repo: str, built_binary) -> str:
    """Configure and build ``mixbench-hip``; return the compiled binary path.

    The upstream ``mixbench-hip`` CMake project sets ``CMAKE_CXX_COMPILER`` to the
    detected HIP compiler itself, so ``compiler_mode="none"`` leaves compiler
    discovery to the project (``-DCMAKE_PREFIX_PATH`` points ``find_package(HIP)``
    at the ROCm install).
    """
    build_dir = cmake_build_dir(
        src=os.path.join(_mixbench_repo, "mixbench-hip"),
        subdir="hip_runtime/mixbench",
        compiler_mode="none",
        artifact="mixbench-hip",
        label="hip_runtime/mixbench",
    )
    return built_binary(os.path.join(build_dir, "mixbench-hip"), "mixbench-hip")


@pytest.fixture(scope="session")
def _cgroup_memory_exhaustion_build_dir(gpu_arch: str | None, cmake_build_dir, require_gpu_arch_for) -> str:
    """Build ``cgroup_memory_exhaustion_workload`` (HIP kernel code; requires ``--gpu-arch``)."""
    require_gpu_arch_for("hip_runtime/cgroup_memory_exhaustion")
    return cmake_build_dir(
        src=_CGROUP_MEM_SRC_DIR,
        subdir="hip_runtime/cgroup_memory_exhaustion",
        gpu_arch=gpu_arch,
        compiler_mode="optional_cxx_hip",
        label="hip_runtime/cgroup_memory_exhaustion",
        sync_dirs=[_CGROUP_MEM_SRC_DIR],
        artifact="cgroup_memory_exhaustion_workload",
        target="cgroup_memory_exhaustion_workload",
    )


@pytest.fixture(scope="session")
def cgroup_memory_exhaustion_binary(_cgroup_memory_exhaustion_build_dir: str, built_binary) -> str:
    """Compiled ``cgroup_memory_exhaustion_workload`` binary path."""
    return built_binary(
        os.path.join(_cgroup_memory_exhaustion_build_dir, "cgroup_memory_exhaustion_workload"),
        "cgroup_memory_exhaustion_workload",
    )


@dataclass(frozen=True)
class MemoryCgroup:
    """Memory cgroup layout of the node: where the child cgroup goes and which files cap it."""

    version: str
    path: str
    limit_files: tuple[str, ...]
    limit_values: tuple[str, ...]
    unlimited_values: tuple[str, ...]


@pytest.fixture
def memory_cgroup_host(target_executor) -> MemoryCgroup:
    """Skip unless the node offers passwordless sudo, a writable cgroup v1/v2 memory controller and enough free RAM.

    Returns the layout for the hierarchy found: v1 caps memory+swap together, v2 caps memory and
    sets ``memory.swap.max=0`` so swap cannot keep usage below the cap.
    """
    sudo = target_executor.run("sudo -n true", timeout=30.0)
    if not sudo.ok:
        pytest.skip("passwordless sudo is not available on this node")
    fstype = target_executor.run("stat -fc %T /sys/fs/cgroup", timeout=30.0)
    limit = str(_CGROUP_MEM_LIMIT_BYTES)
    if fstype.ok and fstype.stdout.strip() == "cgroup2fs":
        root = _CGROUP_V2_ROOT
        layout = MemoryCgroup(
            version="v2",
            path=f"{root}/{_CGROUP_MEM_NAME}",
            limit_files=("memory.max", "memory.swap.max"),
            limit_values=(limit, "0"),
            unlimited_values=("max", "max"),
        )
        # A child only gets memory.max when the memory controller is delegated from the root.
        delegated = target_executor.run(f"grep -qw memory {root}/cgroup.subtree_control", timeout=30.0)
        if not delegated.ok:
            pytest.skip(f"memory controller is not enabled in {root}/cgroup.subtree_control")
        writable = target_executor.run(f"sudo -n test -w {root}/cgroup.subtree_control", timeout=30.0)
    else:
        root = _CGROUP_V1_MEMORY_ROOT
        layout = MemoryCgroup(
            version="v1",
            path=f"{root}/{_CGROUP_MEM_NAME}",
            limit_files=("memory.limit_in_bytes", "memory.memsw.limit_in_bytes"),
            limit_values=(limit, limit),
            unlimited_values=(str(_CGROUP_V1_UNLIMITED),) * 2,
        )
        controller = target_executor.run(f"test -r {root}/memory.limit_in_bytes", timeout=30.0)
        if not controller.ok:
            pytest.skip(f"no cgroup v1 memory controller at {root} and /sys/fs/cgroup is not cgroup v2")
        writable = target_executor.run(f"sudo -n test -w {root}/memory.limit_in_bytes", timeout=30.0)
        # The fill can only reach the 32 GiB cap if no parent limit is tighter.
        parent = target_executor.run(f"cat {root}/memory.limit_in_bytes", timeout=30.0)
        parent_limit = int(parent.stdout.strip()) if parent.ok and parent.stdout.strip().isdigit() else 0
        if 0 < parent_limit < _CGROUP_MEM_LIMIT_BYTES:
            pytest.skip(f"parent memory cgroup limit {parent_limit} B is below the 32 GiB cap; fill cannot reach it")
    if not writable.ok:
        pytest.skip(f"cgroup {layout.version} memory hierarchy at {root} is not writable (read-only mount?)")
    meminfo = target_executor.run("awk '/^MemAvailable:/ {print $2}' /proc/meminfo", timeout=30.0)
    available_kib = int(meminfo.stdout.strip() or 0) if meminfo.ok else 0
    if available_kib < _CGROUP_MEM_MIN_AVAILABLE_KIB:
        pytest.skip(f"needs >= 32 GiB available host RAM (MemAvailable={available_kib} KiB)")
    return layout


@dataclass(frozen=True)
class XnackVariant:
    """One ``bit_extract`` build for a single target id.

    Attributes:
        features: Target-id feature string such as ``sramecc+:xnack-``; empty for the plain gfx id.
        binary:   Compiled executable.
        assembly: ``-S`` output that carries the ``.amdgcn_target`` directive.
    """

    features: str
    binary: str
    assembly: str


@pytest.fixture(scope="session")
def hip_xnack_build(compile_binary):
    """Return a factory that builds ``bit_extract`` for every xnack/sramecc target id of a gfx id.

    ``_build(gfx_id)`` compiles each variant with ``--offload-arch=<gfx_id>[:<features>]
    -fno-offload-lto``, once into a binary and once with ``-S`` into assembly, and returns
    ``{variant: XnackVariant}``. Each gfx id builds into its own directory, so binaries for
    one arch are never reused for another.
    """

    def _build(gfx_id: str) -> dict[str, XnackVariant]:
        subdir = f"hip_runtime/xnack/{gfx_id}"
        variants = {}
        for name, features in _XNACK_VARIANTS.items():
            target_id = f"{gfx_id}:{features}" if features else gfx_id
            assembly = compile_binary(
                src=_XNACK_SRC,
                output_name=f"{name}.s",
                arch=target_id,
                extra_flags=["-S", "-Wno-everything", "-fno-offload-lto"],
                subdir=subdir,
            )
            binary = compile_binary(
                src=_XNACK_SRC,
                output_name=name,
                arch=target_id,
                extra_flags=["-fno-offload-lto"],
                subdir=subdir,
            )
            variants[name] = XnackVariant(features=features, binary=binary, assembly=assembly)
        return variants

    return _build
