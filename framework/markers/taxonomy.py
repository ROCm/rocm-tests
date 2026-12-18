# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
taxonomy.py -- Marker schema and category profile definitions.

MARKER_SCHEMA: authoritative set of valid marker values per dimension.
CATEGORY_PROFILES: per-directory default marker injection (markers_plugin reads this).
PARAMETRIC_MARKERS: markers that take arguments (gpu_vram, gpu_count, etc.).
Add new values to MARKER_SCHEMA before using them in test files.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Marker taxonomy
# ---------------------------------------------------------------------------

MARKER_SCHEMA: dict[str, set[str]] = {
    # Hardware requirement (REQUIRED)
    "hw": {"gpu", "multi_gpu", "cpu_only"},
    # CI gate membership (REQUIRED)
    "ci": {"pr", "nightly", "weekly"},
    # ROCm stack layer under test (REQUIRED)
    "layer": {"driver", "runtime", "math_lib", "debug_stack"},
    # Expected duration (optional but strongly recommended)
    "runtime": {"fast", "medium", "soak"},
    # Target platform (optional)
    "os": {"linux", "windows", "both"},
    # Scenario type (optional)
    "e2e": {"stack", "multinode"},
    # Persistent GPU configuration or host driver changes (optional)
    "gpu_state": {"mutating"},
    # Compute partition (spx/dpx/tpx/qpx/cpx) and memory partition (nps1/nps2/nps4).
    # Optional. A test runs only when the host mode matches.
    "partition": {"spx", "dpx", "tpx", "qpx", "cpx", "nps1", "nps2", "nps4"},
}

REQUIRED_DIMENSIONS: set[str] = {"hw", "ci", "layer"}

# Parametric markers — accept arguments; not dimensions; no linting enforcement.
# gpu_count(N): minimum GPUs required (used by multi_gpu_fixture and NodePool)
PARAMETRIC_MARKERS: dict[str, str] = {
    "gpu_vram": "Minimum VRAM in GB (@pytest.mark.gpu_vram(16))",
    "gpu_count": "Minimum GPU count per node (@pytest.mark.gpu_count(4))",
    "container_image": "Override container image (@pytest.mark.container_image('rocm/pytorch:6.3'))",
    "gpu_indices": "Exact GPU indices to acquire, bypassing NUMA selection (@pytest.mark.gpu_indices([0, 2]))",
    "container": "Per-test container options (@pytest.mark.container(ipc='host', extra_run_flags='...'))",
    "os_deps": (
        "OS packages to install before this test runs via the native package manager. "
        "Prefer @OS_DEPS decorator or class __OS_DEPS__ = OS_DEPS(...) over this marker. "
        "Linux: apt/dnf/yum/zypper/apk/pacman (auto-detected). "
        "Windows: winget/choco/scoop (auto-detected; bootstrapped if missing). "
        "pkg_specs: str or dict({'mgr': 'name', '*': 'fallback'}). "
        "src=: one URL for all managers; sources={'mgr': 'url'}: per-manager URLs. "
        "Decorator: @OS_DEPS('cmake', 'libdrm-dev') or class __OS_DEPS__ = OS_DEPS('cmake'). "
        "Marker (compat): @pytest.mark.os_deps('cmake', src='https://my-repo/'). "
        "Callable mid-test: os_deps('libnuma-dev', src='https://...')"
    ),
}

# Duration guidance (informational — not enforced programmatically)
DURATION_GUIDANCE: dict[str, str] = {
    "fast": "< 5 minutes    — use with ci.pr",
    "medium": "< 30 minutes   — use with ci.nightly",
    "soak": "hours          — use with ci.weekly",
}

# ---------------------------------------------------------------------------
# Allure label mapping (single source of truth for reports_plugin.py)
# ---------------------------------------------------------------------------

# Maps each marker dimension to the Allure label type it should populate.
# reports_plugin.py reads this instead of hard-coding "if dim == 'hw'" chains.
# To wire a new dimension into Allure: add it here only.
ALLURE_DIMENSION_MAP: dict[str, str] = {
    "hw": "severity",  # allure.dynamic.severity(...)
    "ci": "feature",  # allure.dynamic.feature(...)
    "layer": "story",  # allure.dynamic.story(...)
    "e2e": "epic",  # allure.dynamic.epic(...)
    "os": "tag",  # allure.dynamic.tag(...)
    "runtime": "tag",
    "gpu_state": "tag",
    "partition": "tag",
}

# Allure severity level for each hw.* value.
# Used by reports_plugin when ALLURE_DIMENSION_MAP[dim] == "severity".
HW_SEVERITY_MAP: dict[str, str] = {
    "gpu": "critical",
    "multi_gpu": "critical",
    "cpu_only": "minor",
}

# ---------------------------------------------------------------------------
# Per-directory category profiles
# ---------------------------------------------------------------------------

# Maps path prefixes (relative to repo root, POSIX forward-slash) to a list of
# "dim.val" marker strings that apply to every test under that path.
#
# Rules:
#   - Profiles are ADDITIVE: a profile marker is injected only when the test
#     function has no existing marker in that dimension (function always wins).
#   - The longest matching prefix wins (no overlap in practice, but safe).
#   - runtime.* is intentionally absent from all profiles — duration varies
#     per test and must be declared explicitly on each function.
#
# Used by:
#   - framework/plugins/markers_plugin.py  (collection-time injection)
#   - framework/markers/linter.py          (profile-aware lint checks)
CATEGORY_PROFILES: dict[str, list[str]] = {
    "tests/e2e/compiler": [
        "hw.gpu",
        "layer.runtime",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    # hipstdpar zero-size allocation. Same dimensions as the compiler profile;
    # registered on this directory so the suite does not depend on the parent
    # prefix. runtime.* stays on each test: the header checks are fast and the
    # probe runs are medium.
    "tests/e2e/compiler/hipstdpar": [
        "hw.gpu",
        "layer.runtime",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    "tests/e2e/hwq_heuristic": [
        "hw.gpu",
        "layer.runtime",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    "tests/e2e/hipblaslt": [
        "hw.gpu",
        "layer.math_lib",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    "tests/e2e/hip_runtime": [
        "hw.gpu",
        "layer.runtime",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    # hipFile (GPU direct storage) system suites, built on the shared harness in
    # tests/e2e/hipFile/common. Weekly cadence: the storage scenarios wipe the NVMe
    # drives an operator lists and are marked gpu_state.mutating per test function.
    "tests/e2e/hipFile": [
        "hw.gpu",
        "layer.runtime",
        "ci.weekly",
        "e2e.stack",
        "os.linux",
    ],
    # Media pipelines (rocDecode and later video paths). The rocDecode test
    # overrides hw.gpu with hw.multi_gpu + gpu_count("all") so every partition
    # on the node is visible.
    "tests/e2e/media": [
        "hw.gpu",
        "layer.runtime",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    # DMA-BUF interoperability and VRAM-accounting tests spanning HIP exports,
    # RDMA registration, peer-GPU imports, and the amdgpu/KFD driver path.
    "tests/e2e/dmabuf": [
        "hw.multi_gpu",
        "layer.driver",
        "ci.weekly",
        "e2e.stack",
        "os.linux",
    ],
    # KFD (Kernel Fusion Driver) — lowest layer of the ROCm stack, exercised via
    # the libhsakmt kfdtest GTest suite. layer.driver because KFD is the kernel
    # driver / thunk layer under the HIP runtime.
    "tests/e2e/kfd": [
        "hw.gpu",
        "layer.driver",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    # hipFile (AMD Infinity Storage) direct GPU-to-storage I/O system tests. Needs an NVMe
    # mount supplied by the node (ROCM_TEST_HIPFILE_NVME_PATH); runtime.* is per test function.
    "tests/e2e/hipfile": [
        "hw.gpu",
        "layer.runtime",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    # VAST NFS client + amdgpu interoperability and the GPU data path over NFS. The tests skip on
    # nodes without the VAST NFS client (vastnfs-dkms); the host-level driver checks override hw.gpu with
    # hw.cpu_only and the multi-node test overrides ci.nightly with ci.weekly. runtime.* is per test function.
    "tests/e2e/functional/vast_nfs_test": [
        "hw.gpu",
        "layer.driver",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    # RCCL collective / error-handling ports (Tier 4). rccl_error_handling is
    # single-GPU and overrides hw.multi_gpu -> hw.gpu at the function level.
    "tests/e2e/rccl": [
        "hw.multi_gpu",
        "layer.math_lib",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    "tests/e2e/rocm_libs": [
        "hw.gpu",
        "layer.math_lib",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    # QUDA lattice-QCD HPC suite: third-party CMake build + MPI ctest run.
    # Nightly by default; hw.multi_gpu is the default, but the test overrides hw.*
    # to hw.gpu when QUDA_NUM_GPUS=1 (single-GPU mode).
    "tests/e2e/hpc/quda": [
        "hw.multi_gpu",
        "layer.math_lib",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    # Kokkos HIP RDC (Relocatable Device Code, -fgpu-rdc) validation: third-party
    # CMake configure/build of the Kokkos HPC library with
    # Kokkos_ENABLE_HIP_RELOCATABLE_DEVICE_CODE=ON, then the Kokkos ctest suite.
    # layer.runtime (not math_lib): the feature under test is the HIP compiler's
    # -fgpu-rdc codegen path (a runtime/toolchain capability); Kokkos is only the
    # vehicle that drives RDC compilation, not the compute-under-test (contrast
    # QUDA/UCX, where the library's own numerics are the thing validated).
    # ci.weekly: VERBOSE build (~6 min) + full ctest suite (~50 min) exceeds the
    # 30 min nightly threshold — runtime.soak pairs with ci.weekly per taxonomy.
    "tests/e2e/hpc/kokkos": [
        "hw.gpu",
        "layer.runtime",
        "ci.weekly",
        "e2e.stack",
        "os.linux",
    ],
    # GROMACS HIP MPI functional suite: third-party build of UCX, Open MPI, and
    # GROMACS with GMX_GPU=HIP, then ctest. layer.math_lib: the library's own
    # HIP kernels are the thing validated. ci.weekly: the dependency build plus
    # ctest exceeds the 30 min nightly threshold — runtime.soak pairs with
    # ci.weekly per taxonomy. The build uses apt, so the test skips non-Debian.
    "tests/e2e/hpc/gromacs": [
        "hw.gpu",
        "layer.math_lib",
        "ci.weekly",
        "e2e.stack",
        "os.linux",
    ],
    # RAJA HIP unit suite (raja_ut): third-party CMake build of LLNL/RAJA with
    # ENABLE_HIP, then ctest. layer.math_lib: the library's own HIP kernels are
    # the thing validated. ci.weekly: clone + full ctest exceeds the 30 min
    # nightly threshold — runtime.soak pairs with ci.weekly per taxonomy.
    "tests/e2e/hpc/raja": [
        "hw.gpu",
        "layer.math_lib",
        "ci.weekly",
        "e2e.stack",
        "os.linux",
    ],
    # rocHPL (High-Performance Linpack) HPC benchmark: third-party CMake/install.sh
    # build + MPI mpirun_rochpl launch. Weekly by default (a tuned Linpack solve is
    # a long, GPU-saturating run); hw.multi_gpu is the default, but the test
    # overrides hw.* to hw.gpu when ROCHPL_NUM_GPUS=1 (single-GPU mode).
    "tests/e2e/hpc/rochpl": [
        "hw.multi_gpu",
        "layer.math_lib",
        "ci.weekly",
        "e2e.stack",
        "os.linux",
    ],
    "tests/e2e/rocprim": [
        "hw.gpu",
        "layer.math_lib",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    "tests/e2e/rocsolver": [
        "hw.gpu",
        "layer.math_lib",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    "tests/e2e/rocwmma": [
        "hw.gpu",
        "layer.math_lib",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    # CRIU checkpoint/restore suite: GPU workloads checkpointed and restored with CRIU +
    # amdgpu_plugin. Weekly cadence (happy path is a soak run); runtime.* is per test function.
    "tests/e2e/recovery/criu": [
        "hw.gpu",
        "layer.runtime",
        "ci.weekly",
        "e2e.stack",
        "os.linux",
    ],
    # TorchVision P1 image-transform correctness UT suite (ML frameworks):
    # builds the torchvision ops in-tree and runs the cuda-tagged functional /
    # transforms tensor UTs, validating the transform-op compute against CPU/PIL.
    "tests/e2e/ml_frameworks/torchvision": [
        "hw.multi_gpu",
        "layer.math_lib",
        "ci.weekly",
        "e2e.stack",
        "os.linux",
    ],
    "tests/e2e/miopen": [
        "hw.gpu",
        "layer.math_lib",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    "tests/e2e/rocm_examples": [
        "hw.gpu",
        "layer.runtime",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    # amd-smi system tool suite: UBB_POWER/node THRESHOLD power metric checks plus
    # amd-smi telemetry sampled while RVS IET loads the node. Read-only; nightly.
    # runtime.* declared per function; tests that qualify every GPU on the node
    # (RVS clock-violation, UBB power-under-load) declare hw.multi_gpu per function.
    "tests/e2e/system_tools/amd_smi": [
        "hw.gpu",
        "layer.runtime",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    # amd-smi event tests: GPU reset event correctness and concurrency.
    # Weekly cadence (destructive reset); runtime.* is per test function.
    "tests/e2e/system_tools/amd_smi/events": [
        "hw.gpu",
        "layer.runtime",
        "ci.weekly",
        "e2e.stack",
        "os.linux",
    ],
    # GPU robustness tests exercise long-running runtime stability scenarios.
    "tests/e2e/robustness": [
        "hw.gpu",
        "layer.runtime",
        "ci.weekly",
        "e2e.stack",
        "os.linux",
    ],
    "tests/e2e/hip_directed": [
        "hw.gpu",
        "layer.runtime",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    # Apex fused-kernel L0 unit-test suite (ML frameworks): builds the Apex HIP
    # extensions and runs the L0 unittest suite in a container via target_executor.
    "tests/e2e/ml_frameworks/apex": [
        "hw.multi_gpu",
        "layer.math_lib",
        "ci.weekly",
        "e2e.stack",
        "os.linux",
    ],
    # UCX HPC communication library: configure/make build + filtered *rocm* gtest suite.
    "tests/e2e/hpc/ucx": [
        "hw.gpu",
        "layer.math_lib",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    # CMake packaging path verifier: checks that ROCm packages ship cmake config
    # files under lib/cmake/<package>/ without hardcoded /opt/rocm paths.
    # cpu_only because no GPU computation is needed — pure filesystem inspection.
    "tests/e2e/system_tools/cmake_path_verifier": [
        "hw.cpu_only",
        "layer.runtime",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    # CK (Composable Kernel) tile tests: FMHA dropout and stream-k GEMM.
    # Sparse-clones rocm-libraries; nightly; MI3xx (gfx942/gfx950) only.
    "tests/e2e/ck": [
        "hw.gpu",
        "layer.math_lib",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    # rocm_agent_enumerator system tool: validates GPU agent discovery and
    # cross-tool consistency between rocm_agent_enumerator and rocminfo.
    "tests/e2e/system_tools/rocm_agent_enumerator": [
        "hw.gpu",
        "layer.runtime",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    # Orochi's unit suite uses the Windows premake/MSBuild toolchain and tests
    # the ROCm runtime DLLs loaded by its GPU-backed HIP unit tests.
    "tests/e2e/system_tools/orochi": [
        "hw.gpu",
        "layer.runtime",
        "ci.nightly",
        "e2e.stack",
        "os.windows",
    ],
    # rocm-cli system tool: validates that `rocm examine`'s AMD GPU detection
    # and KFD driver-state reporting are consistent with the amd-smi/lsmod
    # reference state. rocm-cli is a standalone tool, not part of any ROCm
    # package.
    "tests/e2e/system_tools/rocm_cli": [
        "hw.gpu",
        "layer.runtime",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    # ROCm Validation Suite modules: each test drives one RVS module against its
    # own conf and asserts on the verdicts RVS reports. Every module qualifies
    # the whole node, hence multi_gpu rather than the system_tools default.
    "tests/e2e/system_tools/rvs": [
        "hw.multi_gpu",
        "layer.runtime",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    # rocprof-compute roofline HTML stable-frame check: profiles two kernels and
    # verifies both reports share one machine-fixed decade-aligned frame.
    "tests/e2e/system_tools/rocprof_compute": [
        "hw.gpu",
        "layer.runtime",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    # ROCm tarball / pip install sanity: may install a full multi-arch nightly
    # (~35 GB tarball or all device wheels), then runs every shipped tool; whole node, weekly.
    "tests/e2e/system_tools/install_sanity": [
        "hw.multi_gpu",
        "layer.runtime",
        "ci.weekly",
        "e2e.stack",
        "os.linux",
    ],
    # System tools (rocminfo, amd-smi, etc.): validate ROCm stack enumeration and diagnostics.
    "tests/e2e/system_tools": [
        "hw.gpu",
        "layer.runtime",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    "tests/e2e/ucc": [
        "hw.multi_gpu",
        "layer.math_lib",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    "tests/e2e/gpu_monitored": [
        "hw.multi_gpu",
        "layer.runtime",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    # roc-optiq GUI profiling tool validation: headless Dear ImGui binary under Xvfb,
    # exercises tooltip descriptions and column-label correctness in the Table View UI.
    # Requires a real GPU for rocprof-compute profile + analyze; nightly cadence.
    "tests/e2e/roc_optiq": [
        "hw.gpu",
        "layer.runtime",
        "ci.nightly",
        "e2e.stack",
        "os.linux",
    ],
    # Profiler impact and fidelity (rocprofv3, rocprofiler-sdk, torch.profiler, Triton Proton): records
    # complete, application unharmed. Weekly by default; single-GPU unprivileged cases opt in to ci.nightly.
    "tests/e2e/profiler": [
        "hw.gpu",
        "layer.debug_stack",
        "ci.weekly",
        "e2e.stack",
        "os.linux",
    ],
}
