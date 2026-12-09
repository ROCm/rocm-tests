# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""conftest.py -- Clone and build fixtures for tests/e2e/ck/."""

from __future__ import annotations

import json
import logging
import os
import pathlib
import shlex

import pytest

logger = logging.getLogger(__name__)

_ROCM_LIBRARIES_URL = "https://github.com/ROCm/rocm-libraries.git"
_CK_SPARSE_SUBTREE = "projects/composablekernel"
_SUBDIR = "ck"

# FMHA (Flash Multi-Head Attention) targets — used by test_ck_hipgraph_dropout.py
_FMHA_FWD_TARGET = "tile_example_fmha_fwd"
_FMHA_BWD_TARGET = "tile_example_fmha_bwd"
_FMHA_FWD_BINARY = f"bin/{_FMHA_FWD_TARGET}"
_FMHA_BWD_BINARY = f"bin/{_FMHA_BWD_TARGET}"

# Stream-K GEMM target — used by test_ck_streamk.py
_STREAMK_TARGET = "tile_example_streamk_gemm_basic"
_STREAMK_BINARY = f"bin/{_STREAMK_TARGET}"

_SUPPORTED_ARCHS = frozenset({"gfx942", "gfx950"})

_FMHA_CMAKE_ARGS = [
    "-DBUILD_DEV=ON",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DCMAKE_CXX_FLAGS=-O3 -ftemplate-backtrace-limit=0",
    "-DCMAKE_VERBOSE_MAKEFILE=ON",
    "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
]


def _resolve_rocm_libraries_ref(rock_dir: str, cmake_executor) -> str:
    """Pick the rocm-libraries ref to clone.

    ``ROCM_TEST_CK_REF`` if set, else the commit the installed ROCm was built from
    (TheRock manifest ``pin_sha``), which keeps the CK sources in step with the
    installed ROCm. Fails when neither is available.
    """
    override = os.environ.get("ROCM_TEST_CK_REF")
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
                        logger.info("ck: pinning rocm-libraries to manifest commit %s", sha)
                        return sha
        except ValueError as exc:
            logger.warning("ck: TheRock manifest is not valid JSON (%s)", exc)
    pytest.fail(
        f"no rocm-libraries pin_sha in {manifest}; set ROCM_TEST_CK_REF to the rocm-libraries commit "
        "to build CK from"
    )


@pytest.fixture(scope="session")
def ck_gpu_arch(gpu_arch: str | None, require_gpu_arch_for) -> str:
    """Return the GPU arch to build CK for; skip on an arch the CK tests do not support."""
    if gpu_arch is None:
        require_gpu_arch_for("ck")
    if gpu_arch not in _SUPPORTED_ARCHS:
        pytest.skip(f"CK tests require gfx942 or gfx950; detected arch: {gpu_arch}")
    return gpu_arch


@pytest.fixture(scope="session")
def ck_repo(ck_gpu_arch: str, external_build, compiler_build_dir: str, rock_dir: str, cmake_executor) -> pathlib.Path:
    """Sparse-clone rocm-libraries (projects/composablekernel) at the ROCm's pinned commit.

    Requests ``ck_gpu_arch`` so an unsupported GPU skips before the ref is resolved.
    """
    ref = _resolve_rocm_libraries_ref(rock_dir, cmake_executor)
    # One checkout per ref: a reused checkout lacks a commit the pin has moved to.
    dest = pathlib.Path(compiler_build_dir) / _SUBDIR / f"rocm-libraries-{ref.replace('/', '_')}"
    return external_build.clone_repo(_ROCM_LIBRARIES_URL, dest, ref=ref, sparse_subtree=_CK_SPARSE_SUBTREE)


@pytest.fixture(scope="session")
def ck_fmha_build(ck_repo: pathlib.Path, cmake_build_dir, ck_gpu_arch: str) -> str:
    """Build CK FMHA forward and backward targets; return build directory."""
    # Build fwd target first (also runs cmake configure).
    # Both calls share the same subdir (same cmake build directory is intentional —
    # cmake configure runs once, then each target is built separately). Distinct
    # `label` values ensure the fingerprint cache treats them independently and
    # does not short-circuit the backward build when the forward artifact exists.
    build_dir = cmake_build_dir(
        src=str(ck_repo),
        subdir=_SUBDIR,
        gpu_arch=ck_gpu_arch,
        extra_cmake_args=_FMHA_CMAKE_ARGS,
        gpu_arch_var="GPU_TARGETS",
        target=_FMHA_FWD_TARGET,
        artifact=_FMHA_FWD_BINARY,
        label="ck_fmha_fwd",
    )

    # Build bwd target reusing the same configured build tree.
    cmake_build_dir(
        src=str(ck_repo),
        subdir=_SUBDIR,
        gpu_arch=ck_gpu_arch,
        extra_cmake_args=_FMHA_CMAKE_ARGS,
        gpu_arch_var="GPU_TARGETS",
        target=_FMHA_BWD_TARGET,
        artifact=_FMHA_BWD_BINARY,
        label="ck_fmha_bwd",
    )

    return build_dir


@pytest.fixture(scope="session")
def ck_streamk_build(ck_repo: pathlib.Path, cmake_build_dir, ck_gpu_arch: str) -> str:
    """Configure and build the CK tile stream-k GEMM example; return build directory."""
    return cmake_build_dir(
        src=str(ck_repo),
        subdir=_SUBDIR,
        gpu_arch=ck_gpu_arch,
        extra_cmake_args=[
            "-DBUILD_DEV=ON",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_CXX_FLAGS=-O3 -ftemplate-backtrace-limit=0",
            "-DCMAKE_VERBOSE_MAKEFILE=ON",
            "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
        ],
        gpu_arch_var="GPU_TARGETS",
        target=_STREAMK_TARGET,
        artifact=_STREAMK_BINARY,
        label="ck_streamk",
    )
