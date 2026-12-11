# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""conftest.py -- Clone/build fixtures for tests/e2e/hpc/rochpl/.

rocHPL (https://github.com/ROCm/rocHPL) is AMD's GPU-accelerated High-Performance
Linpack benchmark.  It is a full CMake project driven by an ``install.sh`` wrapper
that links against an MPI runtime and rocBLAS -- it cannot be built with the
single-file ``compile_binary``/``hipcc`` path.  This module therefore uses the
framework's remote-transparent external-build primitives:

    * ``external_build.clone_repo``             -- idempotent git clone (local/remote)
    * ``external_build.assert_license_present``  -- provenance guard
    * ``external_build.detect_mpi_runtime`` /
      ``external_build.provision_openmpi_runtime`` -- MPI discovery / bootstrap
    * a bespoke ``./install.sh`` runner (streaming subprocess locally, or the
      ``cmake_executor`` on the remote build node) with the MPI + ROCm build
      environment injected via an ``env VAR=... cmd`` prefix rather than by
      mutating ``os.environ``.

The resulting ``mpirun_rochpl`` launcher is then executed by ``target_executor``
on the GPU node in ``tests/e2e/hpc/rochpl/test_rochpl.py``.
"""

from __future__ import annotations

import logging
import os
import pathlib
import re
import shutil

import pytest

from framework.executors.background_process import _blocking_stream_run
from tests.common.hpc import build_hpc_env_prefix, ensure_mpi_runtime

logger = logging.getLogger(__name__)

# Upstream AMD ROCm High-Performance Linpack benchmark.
_ROCHPL_URL = "https://github.com/ROCm/rocHPL"
# Pin to v7.1.0 -- the latest stable release (Sep 2026), validated with ROCm 10.x.
# "main" has a regression where HPL_pdlamch returns eps=0 on gfx942/gfx950 with
# ROCm 10.3, making every residual check produce inf. Override with ROCHPL_REF env
# var when a different ref is needed.
_DEFAULT_ROCHPL_REF = "v7.1.0"
_ROCHPL_REF = os.environ.get("ROCHPL_REF", _DEFAULT_ROCHPL_REF)

# install.sh drops the launcher wrapper here on success -- used for idempotency.
_BUILD_SENTINEL = "mpirun_rochpl"

# OpenMPI version to provision when no MPI runtime is discovered on the node.
# Kept in lockstep with the OpenMPI that rocHPL's own ``install.sh`` bootstraps
# (``git clone --branch v5.0.7 ... ompi.git``) so the provisioned launcher matches
# the toolchain rocHPL is validated against. Override with
# ``ROCM_TEST_ROCHPL_OPENMPI_VERSION`` / ``OPENMPI_VERSION`` if a node needs a
# different release.
_OPENMPI_VERSION = "5.0.7"


def _safe_ref_name(ref: str) -> str:
    """Return a filesystem-safe label for a git ref."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", ref).strip("_") or "default"


def _path_exists(path: str, cmake_executor) -> bool:
    """Return True when *path* is a file, transparently for local/remote nodes."""
    if cmake_executor is not None:
        return cmake_executor.run(f"test -f {path}", timeout=30.0).ok
    return os.path.isfile(path)


def _run_build_step(cmd: str, *, cmake_executor, timeout: float, label: str, log_path: str) -> None:
    """Run a single build step, streaming output live and to *log_path*.

    rocHPL's ``install.sh`` (cmake configure + compile + MPI wrapper generation)
    runs for several minutes, so a buffered ``subprocess.run(capture_output=True)``
    (which shows nothing until it exits) is unusable here.  Remote steps stream
    through the SSH executor's own ``stream=True`` path; local steps use the
    framework's shared streaming Popen runner (``_blocking_stream_run``) which
    forwards stdout+stderr to the console in real time *and* appends them to
    *log_path*.

    Live console output still requires ``pytest -s`` (pytest captures fd output by
    default); the *log_path* file is written either way -- ``tail -f`` it to watch
    a run started without ``-s``.
    """
    logger.info("rocHPL %s -> streaming to %s", label, log_path)
    if cmake_executor is not None:
        result = cmake_executor.run(cmd, timeout=timeout, stream=True)
        if not result.ok:
            raise RuntimeError(
                f"rocHPL {label} failed on remote (exit={result.exit_code}):\n"
                f"stdout: {result.stdout[-4000:]}\nstderr: {result.stderr[-2000:]}"
            )
        return
    result = _blocking_stream_run(
        command=cmd,
        env=os.environ.copy(),
        cwd=None,
        timeout=timeout,
        stream_stdout=True,
        stream_stderr=True,
        log_path=log_path,
    )
    if not result.ok:
        raise RuntimeError(
            f"rocHPL {label} failed locally (exit={result.exit_code}). Full log: {log_path}\n"
            f"stdout tail: {result.stdout[-4000:]}\nstderr tail: {result.stderr[-2000:]}"
        )


def _patch_rochpl_cmake_arch(rochpl_dir, gpu_arch: str, rocm_path: str, cmake_executor) -> None:
    """Patch rocHPL's CMakeLists.txt after clone to fix ROCm 10.x build issues.

    Two fixes applied:
    1. DEFAULT_AMDGPU_TARGETS fallback: ROCMCheckTargetIds sets this via
       rocm_agent_enumerator. When no GPU is visible at configure time it is empty
       and cmake fails with "HIP_ARCHITECTURES is empty for target rochpl".
    2. CMAKE_CXX_LINK_EXECUTABLE override: ROCm 10.x changed how the HIP linker is
       selected. The final link step uses plain c++ (GCC) which does not understand
       --hip-link / --offload-arch flags. Pointing CMAKE_CXX_LINK_EXECUTABLE at
       hipcc makes cmake use it for the CXX link step without changing target
       properties (which causes numerical errors when LINKER_LANGUAGE HIP is set).

    install.sh has no --gpu-arch flag and wipes build/ before cmake runs, so
    patching the source CMakeLists.txt is the only reliable injection point.
    The patch is idempotent: guarded by a marker comment.
    """
    cmake_file = f"{rochpl_dir}/CMakeLists.txt"
    marker = "# rocm-tests gpu-arch override"
    hipcc = f"{rocm_path}/bin/hipcc"
    # CMAKE_CXX_LINK_EXECUTABLE cmake placeholder string — split for line length.
    link_flags = "<FLAGS> <CMAKE_CXX_LINK_FLAGS> <LINK_FLAGS> <OBJECTS> -o <TARGET> <LINK_LIBRARIES>"
    override = (
        f"\n{marker}\n"
        f"if(NOT DEFAULT_AMDGPU_TARGETS)\n"
        f'  set(DEFAULT_AMDGPU_TARGETS "{gpu_arch}")\n'
        f"endif()\n"
        f'set(CMAKE_CXX_LINK_EXECUTABLE "{hipcc} {link_flags}")\n'
    )
    if cmake_executor is None:
        with open(cmake_file) as fh:
            content = fh.read()
        if marker not in content:
            content = content.replace(
                "set_target_properties(rochpl PROPERTIES HIP_ARCHITECTURES",
                override + "set_target_properties(rochpl PROPERTIES HIP_ARCHITECTURES",
            )
            with open(cmake_file, "w") as fh:
                fh.write(content)
            logger.info("rocHPL: patched CMakeLists.txt DEFAULT_AMDGPU_TARGETS=%s, linker=%s", gpu_arch, hipcc)
    else:
        probe = cmake_executor.run(f"grep -q '{marker}' {cmake_file}", timeout=15.0)
        if not probe.ok:
            escaped_link = link_flags.replace("<", "\\<").replace(">", "\\>")
            sed_cmd = (
                f"sed -i 's|set_target_properties(rochpl PROPERTIES HIP_ARCHITECTURES"
                f"|{marker}\\n"
                f"if(NOT DEFAULT_AMDGPU_TARGETS)\\n"
                f'  set(DEFAULT_AMDGPU_TARGETS \\"{gpu_arch}\\")\\n'
                f"endif()\\n"
                f'set(CMAKE_CXX_LINK_EXECUTABLE \\"{hipcc} {escaped_link}\\")\\n'
                f"set_target_properties(rochpl PROPERTIES HIP_ARCHITECTURES|' {cmake_file}"
            )
            cmake_executor.run(sed_cmd, timeout=15.0)
            logger.info(
                "rocHPL: patched CMakeLists.txt (remote) with DEFAULT_AMDGPU_TARGETS=%s, linker=%s", gpu_arch, hipcc
            )


@pytest.fixture(scope="session")
def rochpl_mpi_runtime(external_build):
    """Return an ``MpiRuntime`` (launcher + build/run env) for the rocHPL suite."""
    version = (
        os.environ.get("ROCM_TEST_ROCHPL_OPENMPI_VERSION") or os.environ.get("OPENMPI_VERSION") or _OPENMPI_VERSION
    )
    return ensure_mpi_runtime(external_build, executor=None, version=version)


@pytest.fixture(scope="session")
def rochpl_build(
    rock_dir: str,
    gpu_arch: str | None,
    compiler_build_dir: str,
    framework_config,
    external_build,
    cmake_executor,
    rochpl_mpi_runtime,
) -> str:
    """Clone, build (``install.sh``), and return the rocHPL ``build`` directory.

    ROCm paths come from ``rock_dir`` and the MPI toolchain is injected into the
    build environment so rocHPL's cmake ``FindMPI`` and the generated
    ``mpirun_rochpl`` wrapper resolve the same launcher used at run time.

    The clone/build tree is namespaced by GPU arch (and ref) only -- P/Q/N/NB are
    runtime arguments to ``mpirun_rochpl``, so one build serves every variant of
    the parametrized run matrix; switching ``--gpu-arch`` forces a clean rebuild
    (rocHPL builds in-tree under ``build/`` and cannot relocate that directory).

    Because the test is parametrized over GPU counts, several xdist workers may
    request this session-scoped build concurrently for the same arch. A
    cross-process ``filelock`` serializes them: the first worker builds; the rest
    block, then reuse the launcher via the sentinel check.
    """
    rocm_path = os.path.realpath(rock_dir) if cmake_executor is None else rock_dir
    build_timeout = float(framework_config.therock.build_timeout_secs)

    ref_label = _safe_ref_name(_ROCHPL_REF)
    arch_label = gpu_arch or "auto"
    dest = pathlib.Path(compiler_build_dir) / "rochpl" / f"rochpl-{ref_label}-{arch_label}"

    # Serialize concurrent xdist workers building the same arch tree. The lock is
    # local (coordinates the workers that launch the build); remote builds still
    # run once because the sentinel check inside the lock short-circuits reuse.
    lock_path = str(dest.parent / f".build-{ref_label}-{arch_label}.lock")
    os.makedirs(dest.parent, exist_ok=True)
    from filelock import FileLock  # pylint: disable=import-outside-toplevel

    with FileLock(lock_path, timeout=build_timeout):
        # --- clone (arch namespaced; install.sh builds in-tree) --------------
        rochpl_dir = external_build.clone_repo(url=_ROCHPL_URL, dest=dest, ref=_ROCHPL_REF, timeout=build_timeout)
        external_build.assert_license_present(rochpl_dir)

        build_dir = f"{rochpl_dir}/build"

        # --- MPI + ROCm build environment (never via os.environ) -------------
        mpi_home = rochpl_mpi_runtime.env.get("MPI_HOME", "")
        # rocHPL's install.sh reads ROCM_PATH/MPI_HOME and prepends mpi bin + rocm bin
        # to PATH so cmake FindMPI resolves correctly. build_hpc_env_prefix covers this.
        mpi_home = rochpl_mpi_runtime.env.get("MPI_HOME", "")
        env_prefix = build_hpc_env_prefix(rocm_path, rochpl_mpi_runtime)

        # --- idempotency: skip rebuild when the launcher already exists -------
        if _path_exists(f"{build_dir}/{_BUILD_SENTINEL}", cmake_executor):
            logger.info("rocHPL: existing build at %s -- skipping install.sh", build_dir)
            return build_dir

        log_dir = os.path.join(framework_config.framework.artifact_dir, "rochpl")
        os.makedirs(log_dir, exist_ok=True)

        # Remove any stale build tree so CMake starts with a clean slate.
        # A leftover CMakeCache.txt from a previous ROCm version causes cmake
        # generate to fail with "HIP_ARCHITECTURES is empty".
        if cmake_executor is None and os.path.isdir(build_dir):
            logger.info("rocHPL: removing stale build dir %s before rebuild", build_dir)
            shutil.rmtree(build_dir)
        elif cmake_executor is not None:
            cmake_executor.run(f"rm -rf {build_dir}", timeout=30.0)

        # Patch CMakeLists.txt to inject the GPU arch when DEFAULT_AMDGPU_TARGETS
        # would otherwise be empty (rocm_agent_enumerator finds no GPU at configure
        # time). install.sh has no --gpu-arch flag and wipes build/ before cmake runs,
        # so the only reliable injection point is the source CMakeLists.txt itself.
        if gpu_arch:
            _patch_rochpl_cmake_arch(rochpl_dir, gpu_arch, rocm_path, cmake_executor)

        # install.sh runs cmake configure + build under the hood. --with-rocm and
        # --with-mpi point it at this session's ROCm and MPI toolchains. Parallelism
        # is not user-configurable: install.sh hardcodes `make -j$(nproc)` internally
        # (it rejects any -j/--jobs flag via getopt). Runs as the invoking user in a
        # user-writable clone (no sudo -- the original build wrapper's sudo/chown/
        # password steps are dropped).
        mpi_arg = f" --with-mpi={mpi_home}" if mpi_home else ""
        # env_prefix already starts with "env "; strip it for embedding in the cd+env shell.
        env_vars = env_prefix[len("env ") :] if env_prefix.startswith("env ") else env_prefix
        install_cmd = f"cd {rochpl_dir} && env {env_vars} ./install.sh --with-rocm={rocm_path}{mpi_arg}"

        logger.info("rocHPL: building via install.sh (arch=%s, mpi_home=%s)", arch_label, mpi_home or "<unset>")
        _run_build_step(
            install_cmd,
            cmake_executor=cmake_executor,
            timeout=build_timeout,
            label="install.sh",
            log_path=os.path.join(log_dir, "build-install.log"),
        )

        if not _path_exists(f"{build_dir}/{_BUILD_SENTINEL}", cmake_executor):
            raise RuntimeError(
                f"rocHPL: install.sh completed but {build_dir}/{_BUILD_SENTINEL} is missing -- "
                "the build layout may have changed upstream."
            )
        return build_dir
