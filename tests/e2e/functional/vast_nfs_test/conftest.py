# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
conftest.py -- Build and NFS mount fixtures for tests/e2e/functional/vast_nfs_test/.

``gpu_nfs_run`` runs ``src/gpu_nfs_test.cpp`` (built once per session with hipcc) on a node. The build is requested
on first use, after the prerequisite checks, so a node without the VAST NFS client skips before anything is compiled.

``vast_nfs_dir`` yields an NFS directory on the execution node that is served by the VAST NFS client:
``ROCM_TEST_VAST_NFS_DIR`` when set, else a loopback export of a scratch directory mounted over NFSv3/TCP. The
loopback mount needs passwordless sudo and a running NFS server on the node; the export and the mount are removed
after the test. ``nfs_workdir`` gives each test its own subdirectory, deleted afterwards.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
import contextlib
import os
import shlex

import pytest

from tests.e2e.functional.vast_nfs_test._constants import (
    BINARY_NAME,
    BUILD_SUBDIR,
    DEFAULT_SIZE_MB,
    LOOPBACK_EXPORT_OPTS,
    LOOPBACK_MOUNT_OPTS,
    NFS_DIR_ENV,
    SIZE_MB_ENV,
    SRC,
)
from tests.e2e.functional.vast_nfs_test._node_checks import NodeFacts, nfs_mount_problem, probe_node

_EXPORT_PREFIX = "/var/tmp/vast_nfs_export."
_MOUNT_PREFIX = "/tmp/vast_nfs_mnt."
_NFS_SERVER_ACTIVE = "systemctl is-active --quiet nfs-server || systemctl is-active --quiet nfs-kernel-server"


@pytest.fixture(scope="session")
def gpu_nfs_binary(compile_binary) -> str:
    """Build gpu_nfs_test with hipcc (``--offload-arch`` from ``--gpu-arch``, else auto-detected)."""
    return compile_binary(src=SRC, output_name=BINARY_NAME, subdir=BUILD_SUBDIR, extra_flags=["-Wall", "-pthread"])


@pytest.fixture(scope="session")
def nfs_size_mb() -> int:
    """MiB moved per GPU (and per file) by gpu_nfs_test, from ``ROCM_TEST_VAST_NFS_SIZE_MB``."""
    value = os.environ.get(SIZE_MB_ENV, "").strip() or str(DEFAULT_SIZE_MB)
    if not value.isdigit() or int(value) == 0:
        pytest.fail(f"{SIZE_MB_ENV} must be a positive number of MiB, got {value!r}")
    return int(value)


@pytest.fixture
def gpu_nfs_run(request: pytest.FixtureRequest, ld_path: dict, nfs_size_mb: int) -> Callable:
    """Return ``run(executor, mode, directory, tag, files=None, binary=None)`` for gpu_nfs_test.

    *binary* overrides the built binary path (the multi-node test stages a copy on the shared mount).
    """

    def _run(executor, mode: str, directory: str, tag: str, files: int | None = None, binary: str | None = None):
        path = binary or request.getfixturevalue("gpu_nfs_binary")
        cmd = (
            f"env LD_LIBRARY_PATH={shlex.quote(ld_path['LD_LIBRARY_PATH'])} {shlex.quote(path)} {mode} "
            f"{shlex.quote(directory)} --tag {shlex.quote(tag)} --size-mb {nfs_size_mb}"
        )
        if files is not None:
            cmd += f" --files {files}"
        return executor.run(cmd, timeout=1800.0)

    return _run


@pytest.fixture
def vast_node(target_executor) -> NodeFacts:
    """Return the execution node's module facts; skip when the VAST NFS client is not installed there."""
    facts = probe_node(target_executor)
    if not facts.vast_installed:
        pytest.skip("VAST NFS client (vastnfs-dkms) is not installed on the execution node")
    return facts


@contextlib.contextmanager
def _loopback_nfs_dir(executor) -> Iterator[str]:
    """Export a scratch directory to 127.0.0.1, mount it over NFS, yield the mount point, then undo both."""
    if not executor.run("sudo -n true", timeout=30.0).ok:
        pytest.skip(f"the loopback NFS mount needs passwordless sudo on the execution node; or set {NFS_DIR_ENV}")
    if not executor.run(f"bash -c {shlex.quote(_NFS_SERVER_ACTIVE)}", timeout=30.0).ok:
        pytest.skip(f"no NFS server is running on the execution node for the loopback mount; or set {NFS_DIR_ENV}")

    made = executor.run(f"mktemp -d {_EXPORT_PREFIX}XXXXXX && mktemp -d {_MOUNT_PREFIX}XXXXXX", timeout=30.0)
    paths = made.stdout.split()
    if (
        not made.ok
        or len(paths) != 2
        or not (paths[0].startswith(_EXPORT_PREFIX) and paths[1].startswith(_MOUNT_PREFIX))
    ):
        pytest.fail(f"could not create the loopback export and mount directories (exit={made.exit_code})")
    export_dir, mount_dir = paths
    client = shlex.quote(f"127.0.0.1:{export_dir}")
    mnt = shlex.quote(mount_dir)
    try:
        for step in (
            f"sudo -n exportfs -o {LOOPBACK_EXPORT_OPTS} {client}",
            f"sudo -n mount -t nfs -o {LOOPBACK_MOUNT_OPTS} {client} {mnt}",
        ):
            result = executor.run(step, timeout=120.0)
            assert result.ok, f"loopback NFS setup failed: {step}\n{result.stdout[-1000:]}\n{result.stderr[-1000:]}"
        yield mount_dir
    finally:
        executor.run(f"sudo -n umount {mnt} || sudo -n umount -l {mnt}", timeout=120.0)
        executor.run(f"sudo -n exportfs -u {client}", timeout=60.0)
        executor.run(f"rm -rf {shlex.quote(export_dir)}; rmdir {mnt}", timeout=300.0)


@pytest.fixture
def vast_nfs_dir(target_executor, vast_node: NodeFacts) -> Iterator[str]:
    """Yield an NFS directory on the execution node that is served by the VAST NFS client."""
    configured = os.environ.get(NFS_DIR_ENV, "").strip()
    with contextlib.nullcontext(configured) if configured else _loopback_nfs_dir(target_executor) as directory:
        problem, info = nfs_mount_problem(target_executor, directory)
        assert problem is None, f"{problem}\nmount: {info}\n{vast_node.report()}"
        yield directory


@pytest.fixture
def nfs_workdir(target_executor, vast_nfs_dir: str) -> Iterator[str]:
    """Yield a new directory under ``vast_nfs_dir`` for one test; remove only that directory afterwards."""
    prefix = f"{vast_nfs_dir.rstrip('/')}/vast_nfs_test."
    made = target_executor.run(f"mktemp -d {shlex.quote(prefix)}XXXXXX", timeout=60.0)
    workdir = made.stdout.strip()
    if not made.ok or not workdir.startswith(prefix):
        pytest.fail(f"could not create a test directory under {vast_nfs_dir} (exit={made.exit_code}): {made.stderr}")
    try:
        yield workdir
    finally:
        target_executor.run(f"rm -rf {shlex.quote(workdir)}", timeout=300.0)
