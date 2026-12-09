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
│   ├── array_kernels.hip              ← unique: test_hipcc_std_array.py
│   └── llvm_memIntrinsic_stress.cpp   ← unique: test_llvm.py
├── conftest.py  (this file)
├── test_hipcc_std_array.py
└── test_llvm.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
import pathlib
import shlex
import subprocess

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

_STD_ARRAY_SRC_DIR = "tests/e2e/compiler/src"
_STD_ARRAY_BUILD_FAILURES = (Exception, pytest.fail.Exception)
_LLVM_TEST_SUITE_URL = "https://github.com/llvm/llvm-test-suite"
_LLVM_HIP_SUBTREE = "External/HIP"
_GIT_TIMEOUT = 1800.0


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


def _git(cmake_executor, repo: pathlib.Path, *args: str) -> None:
    """Run git in *repo* on the build node; raise on failure."""
    cmd = ["git", "-C", str(repo), *args]
    if cmake_executor is not None:
        result = cmake_executor.run(shlex.join(cmd), timeout=_GIT_TIMEOUT)
        ok, err = result.ok, result.stderr
    else:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=_GIT_TIMEOUT, check=False)
        ok, err = proc.returncode == 0, proc.stderr
    if not ok:
        raise RuntimeError(f"{shlex.join(cmd)} failed:\n{(err or '')[-2000:]}")


@pytest.fixture(scope="session")
def llvm_test_suite_hip_dir(external_build, compiler_build_dir: str, cmake_executor) -> tuple[pathlib.Path | None, str]:
    """llvm-test-suite External/HIP at the latest default branch; (dir, "") or (None, error)."""
    dest = pathlib.Path(compiler_build_dir) / _SUBDIR / "llvm-test-suite"
    try:
        # Own key: external_build_lock is not re-entrant and clone_repo locks dest.
        with external_build.build_lock(f"{dest}-refresh"):
            # A sparse clone checks out nothing without a ref; main is the default branch.
            hip_dir = external_build.clone_repo(
                _LLVM_TEST_SUITE_URL, dest, ref="main", sparse_subtree=_LLVM_HIP_SUBTREE
            )
            # clone_repo reuses an existing checkout; move it to today's upstream HEAD.
            repo = hip_dir.parent.parent
            _git(cmake_executor, repo, "fetch", "origin", "HEAD")
            _git(cmake_executor, repo, "reset", "--hard", "FETCH_HEAD")
    except _STD_ARRAY_BUILD_FAILURES as err:
        return None, f"llvm-test-suite clone failed: {err}"
    return hip_dir, ""


@pytest.fixture
def hipcc_std_array_binary(request, compile_binary) -> tuple[str | None, str]:
    """Compile one sample at the selected C++ standard; return (path, "") or (None, error)."""
    source = request.node.callspec.params["source"]
    std = request.node.callspec.params["std"]
    if source == "array":
        src_dir, error = request.getfixturevalue("llvm_test_suite_hip_dir")
        if src_dir is None:
            return None, error
    else:
        src_dir = _STD_ARRAY_SRC_DIR
    output_name = f"hipcc_std_array_{source}_{std.replace('+', 'x')}"
    try:
        path = compile_binary(
            src=f"{src_dir}/{source}.hip",
            output_name=output_name,
            std=std,
            # -O3 is hipcc's default optimization level.
            opt="-O3",
            # Empty arch: no --offload-arch, hipcc picks the local GPU.
            arch="",
            subdir=_SUBDIR,
        )
    except _STD_ARRAY_BUILD_FAILURES as err:
        return None, str(err)
    return path, ""


@pytest.fixture
def hipcc_std_array_run(target_executor, ld_path):
    """Return run(binary) -> combined stdout+stderr."""

    def run(binary: str) -> str:
        env = shlex.join(["env", f"LD_LIBRARY_PATH={ld_path['LD_LIBRARY_PATH']}", binary])
        result = target_executor.run(f"{env} 2>&1")
        return (result.stdout or "") + (result.stderr or "")

    return run
