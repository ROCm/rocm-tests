# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""conftest.py -- Runs the hipFile suites under tests/e2e/hipFile/ from the repo-root configuration.

The shared harness in ``common/hftest`` provides its ``--hf-*`` options, fixtures and report hooks
as the pytest plugin ``hftest.plugin``. A suite's ``run.sh`` loads that plugin with ``-p`` next to
the suite's own ``run.ini``, and this file is then outside the run. Under the repo-root
configuration this file provides the same options, fixtures and hooks, scoped to the hipFile tests,
and writes the hipFile report under ``output/hipfile/``. On a host where the harness cannot load
(no ROCm, no libhipfile), only its markers are declared here and the suites skip with the import
error.

The hipFile system test (``test_hipfile_system_tests.py``) also uses the build and environment fixtures
below (``hipfile_install_prefix``, ``hipfile_system_test_binary``, ``hipfile_env``, ``hipfile_workdir``).
hipFile is built from ROCm/rocm-systems (``projects/hipfile``) into a private install prefix; the suite is
skipped when no writable NVMe ext4 directory is found (``ROCM_TEST_HIPFILE_NVME_PATH`` overrides
auto-detection) or when the kernel UAPI headers lack ``STATX_DIOALIGN`` (Linux 6.1+).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import logging
import os
import pathlib
import shlex
import subprocess
import sys
import time

import pytest

from framework.builder.binary_builder import find_rocm_clangpp
from framework.executors.local_executor import run_cmd_get_stdout_stderr
from tests.e2e.hipFile._constants import (
    BINARY_NAME,
    HIPFILE_MONOREPO_URL,
    HIPFILE_REF,
    HIPFILE_SUBPATH,
    NVME_PATH_ENV,
    SRC_DIR,
)

logger = logging.getLogger(__name__)

_COMMON = os.path.join(os.path.dirname(os.path.realpath(__file__)), "common")
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)

try:
    from hftest import plugin as _hf
except (ImportError, OSError, RuntimeError, AttributeError):
    _hf = None

if _hf is not None:
    from hftest.plugin import (  # noqa: F401
        _requirements,
        cfg,
        env_info,
        fastpath,
        gpus,
        health_watch,
        pytest_addoption,
        pytest_report_header,
        pytest_runtest_call,
        pytest_runtest_makereport,
        pytest_sessionfinish,
        rec,
        scratch,
    )

    def pytest_configure(config: pytest.Config) -> None:
        """Default the hipFile report to output/hipfile/<timestamp>, then configure the harness."""
        if not config.getoption("--hf-results"):
            config.option.hf_results = os.path.join(
                str(config.rootpath), "output", "hipfile", time.strftime("%Y%m%d-%H%M%S")
            )
        _hf.pytest_configure(config)

else:

    def pytest_configure(config: pytest.Config) -> None:
        """Declare the harness markers, which the test modules use even when the harness is absent."""
        for marker in (
            "scenario(id)",
            "p1",
            "p2",
            "p3",
            "needs_fastpath",
            "needs_root",
            "destructive",
            "multi_gpu(n)",
            "external",
            "emulated",
            "slow",
        ):
            config.addinivalue_line("markers", f"{marker}: hipFile harness marker (harness not loaded)")


_SUBDIR = "hipfile"
_STATX_HEADER = "/usr/include/linux/stat.h"


@dataclass(frozen=True)
class HipfileEnv:
    """Resolved paths for one hipFile system-test run."""

    binary: str
    ld_library_path: str
    nvme_path: str


def _node_path(cmake_executor, compiler_build_dir: str, *parts: str) -> str:
    """Return a path under the build workspace on the node that builds."""
    path = pathlib.Path(compiler_build_dir).joinpath(*parts)
    if cmake_executor is not None:
        return str(cmake_executor.workspace_path_for(path))
    return str(path.resolve())


def _run_on_node(executor, cmd: str, timeout: float = 60.0) -> tuple[bool, str]:
    """Run a shell command on a node; return ``(exited_0, stdout)``.

    Goes through ``executor`` (``cmake_executor`` for the build node, ``target_executor`` for the
    execution node) when one is given, else through the framework's local runner, so baremetal and
    remote nodes share one path. A probe that hangs (for example ``findmnt`` on a stalled mount) is
    reported as a failed probe instead of raising.
    """
    try:
        if executor is not None:
            result = executor.run(cmd, timeout=timeout)
            return result.ok, result.stdout
        exit_code, out, _ = run_cmd_get_stdout_stderr("bash", "-c", cmd, quiet=True, timeout=timeout)
        return exit_code == 0, out
    except (subprocess.TimeoutExpired, TimeoutError):
        logger.warning("node probe timed out after %ss: %s", timeout, cmd[:200])
        return False, ""


def _sh(cmake_executor, cmd: str, timeout: float = 60.0) -> bool:
    """Run a shell command on the build node; return True when it exits 0."""
    return _run_on_node(cmake_executor, cmd, timeout)[0]


# First directory on an ext4 NVMe mount that the current user can write to: an existing
# "<mount>/<user>" directory, else the mount root. The root filesystem and boot/snap mounts
# are excluded, as are non-ordered data modes.
_DETECT_NVME_CMD = (
    "u=$(id -un); "
    "findmnt -rn -t ext4 -o SOURCE,TARGET,OPTIONS | "
    r"awk '$1 ~ /^\/dev\/nvme/ && $2 !~ /^\/$/ && $2 !~ /^\/(boot|snap)/ && $3 ~ /(^|,)rw(,|$)/ "
    r"&& $3 !~ /data=(journal|writeback)/ {print $2}' | "
    # Per mount, prefer a writable "<mount>/<user>" directory (shared NVMe mounts are often
    # owned by one user), then fall back to the mount root when it is writable.
    "while read -r m; do "
    'for d in "$m/$u" "$m"; do [ -d "$d" ] && [ -w "$d" ] && { echo "$d"; exit 0; }; done; '
    "done"
)

# True when any KFD node advertises the AIS capability bit (0x40).
_AIS_CAPABLE_CMD = (
    "for f in /sys/class/kfd/kfd/topology/nodes/*/properties; do "
    'c=$(awk \'$1=="capability"{print $2}\' "$f" 2>/dev/null); '
    '[ -n "$c" ] && [ $(( c & 64 )) -ne 0 ] && exit 0; done; exit 1'
)


def _detect_nvme_mount(executor) -> str:
    """Return the first writable NVMe ext4 directory (``<mount>/<user>`` or the mount root) on the node, or ''."""
    ok, out = _run_on_node(executor, f"bash -c {shlex.quote(_DETECT_NVME_CMD)}", timeout=30.0)
    return out.strip().replace(r" ", " ") if ok else ""


@pytest.fixture
def hipfile_nvme_path(target_executor) -> str:
    """Return the NVMe ext4 directory on the execution node (env override, else auto-detected); skip if none."""
    path = os.environ.get(NVME_PATH_ENV, "").strip() or _detect_nvme_mount(target_executor)
    if not path:
        pytest.skip(
            f"No writable NVMe ext4 mount found on the execution node - mount one, create a writable "
            f"<mount>/$USER directory on it, or set {NVME_PATH_ENV} for the hipFile system tests"
        )
    return path


@pytest.fixture(scope="session")
def hipfile_install_prefix(
    rock_dir: str,
    compiler_build_dir: str,
    framework_config,
    external_build,
    cmake_executor,
    cmake_build_dir,
) -> str:
    """Build hipFile from source into a private prefix; return the prefix path."""
    rocm_path = os.path.realpath(rock_dir)
    clangpp = find_rocm_clangpp(rocm_path)
    if clangpp is None:
        pytest.fail(f"ROCm clang++ not found under {rocm_path} — required to build hipFile")
    clangpp_str = str(clangpp)
    clang_str = clangpp_str[:-2] if clangpp_str.endswith("++") else clangpp_str

    prefix = _node_path(cmake_executor, compiler_build_dir, _SUBDIR, "install")
    statx_hdr = _node_path(cmake_executor, compiler_build_dir, _SUBDIR, "statx-hdr")

    # hipFile reads direct-I/O alignment through statx(STATX_DIOALIGN), which needs
    # Linux 6.1+ UAPI headers. Fall back to the running kernel's headers when the
    # system ones are older, and only accept the copy when it defines STATX_DIOALIGN
    # too: headers of an older running kernel would otherwise fail the builds instead of skipping.
    q_hdr = shlex.quote(statx_hdr)
    stage_cmd = (
        f"grep -q STATX_DIOALIGN {_STATX_HEADER} || "
        f"{{ mkdir -p {q_hdr}/linux && "
        f"cp /usr/src/linux-headers-$(uname -r)/include/uapi/linux/stat.h {q_hdr}/linux/stat.h && "
        f"grep -q STATX_DIOALIGN {q_hdr}/linux/stat.h; }}"
    )
    if not _sh(cmake_executor, stage_cmd):
        pytest.skip("Kernel UAPI headers with STATX_DIOALIGN (Linux 6.1+) are not available on the build node")

    src = external_build.clone_repo(
        url=HIPFILE_MONOREPO_URL,
        dest=pathlib.Path(compiler_build_dir) / _SUBDIR / "rocm-systems",
        ref=HIPFILE_REF,
        timeout=float(framework_config.therock.build_timeout_secs),
        sparse_subtree=HIPFILE_SUBPATH,
    )
    external_build.assert_license_present(src)

    cmake_build_dir(
        src=str(src),
        subdir=f"{_SUBDIR}/hipfile-build",
        gpu_arch_var="CMAKE_HIP_ARCHITECTURES",
        compiler_mode="cxx_hip",
        target="install",
        label="hipfile",
        extra_cmake_args=[
            f"-DROCM_PATH={rocm_path}",  # upstream hipFile CMake must resolve the same ROCm as clang++
            f"-DCMAKE_C_COMPILER={clang_str}",
            "-DCMAKE_HIP_PLATFORM=amd",
            f"-DCMAKE_CXX_FLAGS=-isystem {statx_hdr}",
            "-DBUILD_TESTING=OFF",
            f"-DCMAKE_INSTALL_PREFIX={prefix}",
        ],
    )
    return prefix


@pytest.fixture(scope="session")
def hipfile_system_test_binary(
    hipfile_install_prefix: str,
    compiler_build_dir: str,
    cmake_executor,
    cmake_build_dir,
    built_binary,
) -> str:
    """Build the hipFile system test against the private hipFile; return the binary path."""
    statx_hdr = _node_path(cmake_executor, compiler_build_dir, _SUBDIR, "statx-hdr")
    build_dir = cmake_build_dir(
        src=SRC_DIR,
        subdir=f"{_SUBDIR}/system_test",
        compiler_mode="auto",
        label="hipfile_system_test",
        sync_dirs=[SRC_DIR],
        artifact=BINARY_NAME,
        extra_cmake_args=[
            f"-DHIPFILE_PREFIX={hipfile_install_prefix}",
            f"-DCMAKE_CXX_FLAGS=-isystem {statx_hdr}",
        ],
    )
    return built_binary(os.path.join(build_dir, BINARY_NAME), BINARY_NAME)


@pytest.fixture
def hipfile_env(
    request: pytest.FixtureRequest,
    target_executor,
    ld_path: dict,
    hipfile_nvme_path: str,
) -> HipfileEnv:
    """Resolve the run environment; skip when KFD AIS is absent and fail when the NVMe mount is missing on the node.

    The build fixtures are requested only after those prerequisite checks, so a node without AIS or a usable
    NVMe mount skips before hipFile is cloned and built.
    """
    ais = target_executor.run(f"bash -c {shlex.quote(_AIS_CAPABLE_CMD)}", timeout=30.0)
    if not ais.ok:
        pytest.skip(
            "KFD AIS not initialized on the execution node (capability & 0x40) - run `sudo ais-check`; "
            "skipping hipFile suite"
        )
    check = target_executor.run(f"test -d {shlex.quote(hipfile_nvme_path)}", timeout=30.0)
    if not check.ok:
        pytest.fail(f"NVMe mount {hipfile_nvme_path} is not a directory on the target node")
    hipfile_install_prefix: str = request.getfixturevalue("hipfile_install_prefix")
    hipfile_system_test_binary: str = request.getfixturevalue("hipfile_system_test_binary")
    # The build runs once, on the build node (the first --remote-node host). On a fleet without a
    # shared filesystem the acquired node can be a different host and would not have the artifacts.
    staged = target_executor.run(
        f"test -x {shlex.quote(hipfile_system_test_binary)} && test -d {shlex.quote(hipfile_install_prefix)}",
        timeout=30.0,
    )
    if not staged.ok:
        pytest.fail(
            f"hipFile build artifacts are not visible on the execution node: {hipfile_system_test_binary}, "
            f"{hipfile_install_prefix}. They are built on the build node (the first --remote-node host, or the "
            "local host); run the hipFile suite where the execution node shares that build directory."
        )
    ld = ":".join(
        [
            f"{hipfile_install_prefix}/lib",
            f"{hipfile_install_prefix}/lib64",
            ld_path["LD_LIBRARY_PATH"],
        ]
    )
    return HipfileEnv(binary=hipfile_system_test_binary, ld_library_path=ld, nvme_path=hipfile_nvme_path)


@pytest.fixture
def hipfile_workdir(target_executor, hipfile_env: HipfileEnv) -> Iterator[str]:
    """Yield a unique directory on the NVMe mount for one invocation; remove only that directory afterwards.

    The binary writes fixed file names (and unlinks them when it finishes) under the directory it is given,
    so concurrent invocations, or files already in the mount, must never share it.
    """
    prefix = f"{hipfile_env.nvme_path.rstrip('/')}/hipfile_system_test."
    made = target_executor.run(f"mktemp -d {shlex.quote(prefix)}XXXXXX", timeout=30.0)
    workdir = (made.stdout or "").strip()
    if not made.ok or not workdir.startswith(prefix):
        pytest.fail(f"could not create a unique test directory under {hipfile_env.nvme_path} (exit={made.exit_code})")
    try:
        yield workdir
    finally:
        target_executor.run(f"rm -rf {shlex.quote(workdir)}", timeout=120.0)
