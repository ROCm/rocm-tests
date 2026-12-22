# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
conftest.py -- Compiler area fixtures for tests/e2e/compiler/.

Binary registry
---------------
Every C++ source file compiled in this area is declared in ``_SPECS`` as a
``CompileSpec`` entry.  Adding a new binary is two steps:

    1. Add one ``CompileSpec`` entry to ``_SPECS``.
    2. Add one ``@pytest.fixture(scope="session")`` that calls ``_build()``.

All per-binary compile options (std, opt, arch, flags, include_dirs) live in
``_SPECS`` — never scattered across test files.  Shared binaries (one .cpp
used by multiple test_*.py files) appear as a single fixture here; pytest
session scope ensures they are compiled exactly once regardless of how many
test files declare them.

Generic flags string
--------------------
``CompileSpec.flags`` accepts any extra compiler flags as a plain string
(e.g. ``"-O3 -ffast-math -DENABLE_LOGGING"``).  ``_build()`` calls
``shlex.split()`` internally before forwarding to ``compile_binary``.  This
avoids list literals at the call site and matches the ergonomics of writing a
shell variable or Makefile ``CXXFLAGS``.

Multi-binary tests
------------------
A test that needs two compiled binaries simply declares both fixtures in its
parameter list.  Because every fixture here is session-scoped, a binary
compiled for one test is already cached when a second test requests it — no
extra compilation cost.

Compilation / execution separation
-----------------------------------
``compile_binary`` delegates to ``BinaryBuilder`` (framework.builder.binary_builder),
which runs hipcc in a CPU-only subprocess.  All GPU device-selection env vars
(HIP_VISIBLE_DEVICES, ROCR_VISIBLE_DEVICES, …) are stripped so the compiler is
never bound to a specific GPU ordinal.

The compiled binary is executed on the GPU by test functions via
``target_executor`` (which injects ROCR_VISIBLE_DEVICES automatically).

Layout
------
tests/e2e/compiler/
├── src/
│   ├── llvm_memIntrinsic_stress.cpp   ← unique: test_llvm.py
│   └── bf16_topk_pattern.hip          ← unique: test_bf16_topk_compile_matrix.py
├── conftest.py  (this file)
├── test_llvm.py
└── test_bf16_topk_compile_matrix.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
import pathlib
import shlex
import shutil

import pytest

logger = logging.getLogger(__name__)

_SUBDIR = "compiler"
_COMMON_INCLUDE = "tests/common/include"
_HIPCC_CXX_SRC_DIR = "tests/e2e/compiler/src/hipcc_cxx_different_compiler"

# HIP-Examples is cloned at runtime; keep the ref overridable for reproducibility.
_HIP_EXAMPLES_URL = "https://github.com/ROCm/HIP-Examples.git"
_HIP_EXAMPLES_REF = os.environ.get("ROCM_TEST_HIP_EXAMPLES_REF", "master")
_ROCM_EXAMPLES_URL = "https://github.com/ROCm/rocm-examples.git"
_ROCM_EXAMPLES_REF = os.environ.get("ROCM_TEST_ROCM_EXAMPLES_REF", "amd-mainline")


# ---------------------------------------------------------------------------
# CompileSpec — per-binary compile options
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompileSpec:
    """Compile-time options for a single HIP/C++ binary.

    All source paths are relative to the repo root (where pytest is invoked).
    ``include_dirs`` always includes ``tests/common/include``; extend it for
    binaries that need extra headers.

    Attributes:
        src:          Source file path, relative to repo root.
        output_name:  Binary filename written under ``output/test-binaries/compiler/``.
        std:          C++ standard (default ``"c++17"``).
        opt:          Optimisation flag (default ``"-O2"``).
        arch:         GFX target for ``--offload-arch`` (``None`` = hipcc auto-detect).
        include_dirs: ``-I`` paths.  Defaults to ``["tests/common/include"]``.
        flags:        Extra compiler flags as a single string, e.g.
                      ``"-O3 -ffast-math -DENABLE_LOGGING"``.  Split by
                      ``shlex.split()`` before being forwarded to hipcc.
                      Leave empty (default) when no extra flags are needed.
    """

    src: str
    output_name: str
    std: str = "c++17"
    opt: str = "-O2"
    arch: str | None = None
    include_dirs: list[str] = field(default_factory=lambda: [_COMMON_INCLUDE])
    flags: str = ""


# ---------------------------------------------------------------------------
# Binary registry — one entry per .cpp file in src/
#
# Unique  binaries: src used by exactly one test_*.py file.
# Shared  binaries: src declared by multiple test_*.py files; compiled once.
#
# To change compile options for any binary: edit this table only.
# ---------------------------------------------------------------------------

_SPECS: dict[str, CompileSpec] = {
    "llvm_mem_intrinsic_stress": CompileSpec(
        src="tests/e2e/compiler/src/llvm_memIntrinsic_stress.cpp",
        output_name="llvm_mem_intrinsic_stress",
        std="c++17",
        opt="-O2",
    ),
}


# ---------------------------------------------------------------------------
# Internal helper — eliminates the repetition in every fixture body.
# Extra flags are passed as a plain string in CompileSpec.flags and split
# here so callers never deal with list construction.
# ---------------------------------------------------------------------------


def _build(compile_binary, name: str) -> str:
    """Look up *name* in ``_SPECS`` and delegate to the ``compile_binary`` factory.

    Args:
        compile_binary: Session-scoped factory fixture from ``builder_plugin``.
        name:           Key in ``_SPECS``.

    Returns:
        Path to the compiled binary.
    """
    spec = _SPECS[name]
    return compile_binary(
        src=spec.src,
        output_name=spec.output_name,
        include_dirs=spec.include_dirs,
        std=spec.std,
        opt=spec.opt,
        arch=spec.arch,
        extra_flags=shlex.split(spec.flags) if spec.flags else None,
        subdir=_SUBDIR,
    )


# ---------------------------------------------------------------------------
# Session-scoped binary fixtures
#
# Naming convention: <output_name>_binary
# Adding a new binary: one _SPECS entry + one 2-line fixture below.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def llvm_mem_intrinsic_stress_binary(compile_binary) -> str:
    """Compile llvm_memIntrinsic_stress.cpp → binary path.  Used by test_llvm.py."""
    return _build(compile_binary, "llvm_mem_intrinsic_stress")


def _windows_hipcc_flags(rock_dir: str) -> list[str]:
    """Extra hipcc flags the HIP SDK needs on Windows: the ROCm root and the device bitcode folder."""
    flags = [f"--rocm-path={rock_dir}"]
    for rel in ("lib/llvm/amdgcn/bitcode", "llvm/amdgcn/bitcode", "amdgcn/bitcode", "lib/amdgcn/bitcode"):
        candidate = pathlib.Path(rock_dir) / rel
        if candidate.is_dir():
            flags.append(f"--rocm-device-lib-path={candidate}")
            break
    return flags


def _copy_windows_runtime_dlls(rock_dir: str, exe: str) -> None:
    """Copy the HIP runtime DLLs next to ``exe``.

    Windows loads the exe folder and System32 before PATH, so a different HIP runtime in
    System32 would otherwise be loaded instead of the one in ``rock_dir``.
    """
    dest = pathlib.Path(exe).parent
    bin_dir = pathlib.Path(rock_dir) / "bin"
    for pattern in ("amdhip64*.dll", "amd_comgr*.dll"):
        for dll in bin_dir.glob(pattern):
            shutil.copy2(dll, dest / dll.name)


@pytest.fixture
def hipcc_std_array_binary(request, compile_binary, rock_dir: str) -> str:
    """Compile one std::array sample at the C++ standard selected by test_hipcc_std_array.py."""
    source = request.node.callspec.params["source"]
    std = request.node.callspec.params["std"]
    on_windows = os.name == "nt"
    binary = compile_binary(
        src=f"tests/e2e/compiler/src/{source}.hip",
        output_name=f"hipcc_std_array_{source}_{std.replace('+', 'x')}" + (".exe" if on_windows else ""),
        std=std,
        opt="-O2",
        extra_flags=_windows_hipcc_flags(rock_dir) if on_windows else None,
        subdir=_SUBDIR,
    )
    if on_windows:
        _copy_windows_runtime_dlls(rock_dir, binary)
    return binary


@pytest.fixture(scope="session")
def hip_examples_repo(external_build, compiler_build_dir: str):
    """Clone HIP-Examples once per session and return the checkout path."""
    dest = pathlib.Path(compiler_build_dir) / _SUBDIR / "HIP-Examples"
    repo = external_build.clone_repo(_HIP_EXAMPLES_URL, dest, ref=_HIP_EXAMPLES_REF)
    external_build.assert_license_present(repo)  # provenance guard
    return repo


@pytest.fixture(scope="session")
def vectoradd_hip_binary(compile_binary, hip_examples_repo) -> str:
    """Build the basic HIP vector-add sample via hipcc."""
    return compile_binary(
        src=str(hip_examples_repo / "vectorAdd" / "vectoradd_hip.cpp"),
        output_name="vectoradd_hip",
        subdir=_SUBDIR,
    )


@pytest.fixture(scope="session")
def openmp_helloworld_binary(compile_binary, hip_examples_repo) -> str:
    """Build the OpenMP HIP sample; ``-fopenmp`` matches its upstream Makefile."""
    return compile_binary(
        src=str(hip_examples_repo / "openmp-helloworld" / "openmp_helloworld.cpp"),
        output_name="openmp_helloworld",
        extra_flags=["-fopenmp"],
        subdir=_SUBDIR,
    )


@pytest.fixture(scope="session")
def matrixmultiplication_binary(compile_binary, hip_examples_repo) -> str:
    """Build the larger HIP-Examples matrix-multiplication app via hipcc."""
    return compile_binary(
        src=str(hip_examples_repo / "HIP-Examples-Applications" / "MatrixMultiplication" / "MatrixMultiplication.cpp"),
        output_name="MatrixMultiplication",
        subdir=_SUBDIR,
    )


@pytest.fixture(scope="session")
def rocm_examples_repo(external_build, compiler_build_dir: str):
    """Clone ROCm/rocm-examples once per session and return the checkout path."""
    dest = pathlib.Path(compiler_build_dir) / _SUBDIR / "rocm-examples"
    repo = external_build.clone_repo(_ROCM_EXAMPLES_URL, dest, ref=_ROCM_EXAMPLES_REF)
    external_build.assert_license_present(repo)
    return repo


@pytest.fixture(scope="session")
def hip_basic_spirv_build(cmake_build_dir, rock_dir: str, rocm_examples_repo, built_binary):
    """Return a factory that builds one ROCm/rocm-examples HIP-Basic sample for SPIR-V."""

    def _build(sample_relpath: str, exec_name: str) -> str:
        sample_src = rocm_examples_repo / "HIP-Basic" / sample_relpath
        build_dir = cmake_build_dir(
            src=str(sample_src),
            subdir="compiler/hip_basic_spirv/" + sample_relpath,
            gpu_arch=None,
            extra_cmake_args=[
                "-DCMAKE_HIP_ARCHITECTURES=amdgcnspirv",
                f"-DCMAKE_HIP_COMPILER_ROCM_ROOT={rock_dir}",
            ],
            compiler_mode="optional_cxx_hip",
            artifact=exec_name,
            label="hip_basic_spirv/" + sample_relpath,
        )
        return built_binary(os.path.join(build_dir, exec_name), exec_name)

    return _build


@pytest.fixture(scope="session")
def hipcc_cxx_binaries(cmake_build_dir, rock_dir: str, built_binary) -> dict[str, str]:
    """Build ``src/hipcc_cxx_different_compiler`` with ``<rock_dir>/bin/hipcc`` as the CMake CXX compiler.

    ``CMAKE_HIP_COMPILER`` is pinned to the build's clang++: FindHIP enables CMake's HIP language, which
    otherwise looks the compiler up through ``hipconfig`` on ``PATH``. ``--gpu-arch`` sets the project's
    ``TARGETS`` list. No ``artifact`` sentinel, so CMake configures and builds every session: the build
    is part of what the test checks. Returns the ``hip_test`` and ``hip_test_cxx`` paths keyed by name.
    """
    build_dir = cmake_build_dir(
        src=_HIPCC_CXX_SRC_DIR,
        subdir=f"{_SUBDIR}/hipcc_cxx_different_compiler",
        extra_cmake_args=[
            f"-DCMAKE_CXX_COMPILER={rock_dir}/bin/hipcc",
            f"-DCMAKE_HIP_COMPILER={rock_dir}/lib/llvm/bin/clang++",
        ],
        gpu_arch_var="TARGETS",
        compiler_mode="none",
        label="compiler/hipcc_cxx_different_compiler",
        sync_dirs=[_HIPCC_CXX_SRC_DIR],
    )
    return {name: built_binary(os.path.join(build_dir, name), name) for name in ("hip_test", "hip_test_cxx")}


# ---------------------------------------------------------------------------
# bf16 top-K compile-matrix fixtures — used by test_bf16_topk_compile_matrix.py.
#
# This source is never linked or executed: hipcc is invoked in compile-only
# mode (-c) once per (--offload-arch, -O level) cell to check AMDGPU backend
# codegen, so it does not go through the compile_binary / _SPECS registry
# above (which always links a runnable binary). Both fixtures resolve once
# per session and are consumed directly by cpu_executor.run() in the test.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def bf16_topk_hip_source() -> str:
    """Return the absolute path to the bf16 top-K comparator-pattern HIP source."""
    path = pathlib.Path(__file__).resolve().parent / "src" / "bf16_topk_pattern.hip"
    if not path.is_file():
        pytest.fail(f"bf16 top-K pattern source not found: {path}")
    return str(path)


@pytest.fixture(scope="session")
def bf16_topk_hipcc_path(request: pytest.FixtureRequest, rock_dir: str) -> str:
    """Return the absolute path to hipcc inside the configured ROCm install.

    Resolves both Linux-style ``hipcc`` and Windows ``hipcc.exe``.
    """
    if not request.config.getoption("--gpu-arch", default=None):
        pytest.skip("test_bf16_topk_compile_matrix requires --gpu-arch; skipping.")
    if not rock_dir:
        pytest.fail("bf16_topk_hipcc_path requires --rock-dir to be set.")
    bin_dir = pathlib.Path(rock_dir) / "bin"
    candidates = [bin_dir / "hipcc.exe", bin_dir / "hipcc"]
    for path in candidates:
        if path.is_file():
            return str(path)
    pytest.fail(f"hipcc not found under rock_dir (checked {', '.join(str(p) for p in candidates)})")
