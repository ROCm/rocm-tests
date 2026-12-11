# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""MPI runtime helpers shared by HPC test suites.

Provides distro-aware OpenSSH client installation, MPI runtime detection and
auto-provisioning, HPC environment-prefix construction, and an MPI launch
assertion. Shared across any suite that drives benchmarks via ``mpirun``
(rocHPL, RCCL-tests MPI mode, etc.).
"""

from __future__ import annotations

import logging
import os

from framework.executors.cpu_executor import CpuExecutor
from tests.common.os_packages import install_packages

logger = logging.getLogger(__name__)


def ensure_ssh_client(executor=None) -> None:
    """Install ``openssh-client`` when ``ssh`` is absent on the execution host.

    MPI's default ``rsh`` launcher requires ``ssh`` on the path. Delegates to
    ``install_packages`` from ``tests.common.os_packages`` so OS package
    provisioning stays centralised and consistent across distros and executor
    types (local, SSH remote, container).

    Args:
        executor: Remote executor; ``None`` means local (a ``CpuExecutor`` is
                  created internally for the shared install path).
    """
    pkg_executor = executor if executor is not None else CpuExecutor()
    probe = pkg_executor.run("command -v ssh", timeout=15.0)
    if probe.ok and probe.stdout.strip():
        return
    logger.info("Installing OpenSSH client for MPI")
    install_packages(pkg_executor, ["openssh-client"])


def ensure_mpi_runtime(external_build, executor=None, version: str = "4.1.4"):
    """Detect an existing MPI runtime; provision OpenMPI when none is found.

    Discovery probes for a system ``mpirun`` and known OpenMPI prefix locations.
    When no runtime is found, provisions a private OpenMPI at *version* under the
    framework build directory so the test never depends on global package state.

    Args:
        external_build: Framework external-build helper.
        executor:       Remote executor; ``None`` means local.
        version:        OpenMPI version to provision when absent (default ``"4.1.4"``).

    Returns:
        An ``MpiRuntime`` dataclass with ``.launcher`` and ``.env`` attributes.
    """
    ensure_ssh_client(executor)
    runtime = external_build.detect_mpi_runtime()
    if runtime is not None:
        logger.info("MPI: using discovered runtime at %s", runtime.launcher)
        return runtime

    logger.info("MPI: no runtime found; provisioning OpenMPI %s", version)
    return external_build.provision_openmpi_runtime(version=version)


def build_hpc_env_prefix(rock_dir: str, mpi_runtime, ld_library_path: str = "") -> str:
    """Construct the ``env VAR=...`` shell prefix for HPC benchmark invocations.

    Injects ``ROCM_PATH``, ``LD_LIBRARY_PATH`` (combining MPI and ROCm libraries),
    ``MPI_HOME``, and ``PATH`` (MPI bin dir prepended) so that HPC binaries
    resolve both the ROCm runtime and MPI launcher at invocation time without
    modifying ``os.environ``.

    Args:
        rock_dir:          ROCm install root.
        mpi_runtime:       ``MpiRuntime`` returned by :func:`ensure_mpi_runtime`.
        ld_library_path:   Existing ``LD_LIBRARY_PATH`` value to extend (may be empty).

    Returns:
        Shell ``env VAR=value ...`` prefix string (no trailing space).
    """
    mpi_home = mpi_runtime.env.get("MPI_HOME", "")
    mpi_bin = os.path.dirname(mpi_runtime.launcher)
    mpi_lib = mpi_runtime.env.get("LD_LIBRARY_PATH", "")

    lib_parts = [p for p in (mpi_lib, f"{rock_dir}/lib", ld_library_path) if p]
    combined_ld = ":".join(lib_parts)

    parts = [
        f"ROCM_PATH={rock_dir}",
        f"PATH={mpi_bin}:{rock_dir}/bin:$PATH",
        f"LD_LIBRARY_PATH={combined_ld}:$LD_LIBRARY_PATH",
    ]
    if mpi_home:
        parts.insert(0, f"MPI_HOME={mpi_home}")

    return "env " + " ".join(parts)


def assert_mpi_launch_ok(result, label: str) -> None:
    """Assert that an ``mpirun`` invocation exited cleanly.

    Checks for a zero exit code and the absence of known MPI initialisation
    failure signatures (``MPI_Init``, rank-0 abort, and similar). A non-zero
    exit alone is insufficient: some MPI implementations emit the abort message
    before killing ranks, so the process may technically exit 1 or 139 without
    a meaningful MPI error in the output.

    Args:
        result: Execution result with ``.ok``, ``.stdout``, ``.stderr``, ``.exit_code``.
        label:  Human-readable test label for the failure message.

    Raises:
        AssertionError: When the launch is determined to have failed.
    """
    combined = f"{result.stdout or ''}\n{result.stderr or ''}"
    mpi_fatal_markers = (
        "MPI_Init",
        "MPI_INIT",
        "Fatal error in MPI",
        "rank 0 in job",
        "aborting MPI_COMM_WORLD",
        "An error occurred in MPI_Init",
    )
    mpi_errors = [m for m in mpi_fatal_markers if m in combined]
    assert result.ok, (
        f"{label} MPI launch failed (exit={result.exit_code}).\n"
        f"stdout: {result.stdout[-2000:]}\nstderr: {result.stderr[-1000:]}"
    )
    assert not mpi_errors, (
        f"{label} MPI launch reported fatal MPI errors: {mpi_errors}\n"
        f"stdout: {result.stdout[-2000:]}\nstderr: {result.stderr[-1000:]}"
    )
