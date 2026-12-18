# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_vast_nfs_amdgpu.py -- VAST NFS client and amdgpu interoperability.

The VAST NFS client (vastnfs-dkms) replaces the sunrpc, nfs and rpcrdma kernel modules. amdgpu 31.40.1 - 31.70.0
imports ``rpc_clnt_iterate_for_each_xprt`` from sunrpc at link time and fails to load next to the VAST build
("disagrees about version of symbol"), which leaves the node with no GPU. amdgpu 31.70.1 and later resolve the
symbol at run time with ``symbol_get()`` and have no sunrpc dependency.

Validates:
    1. amdgpu loads next to the VAST NFS sunrpc/nfs modules and binds every AMD GPU. The amdgpu module on disk is
       checked against the installed sunrpc (amdgpu version, ``modinfo -F depends``, and the CRC of
       ``rpc_clnt_iterate_for_each_xprt`` on both sides) and the prediction is compared with the GPUs actually bound,
       so an affected driver fails with that diagnosis and the fix instead of a bare "no GPU".
    2. Optional: an amdgpu.ko named by ROCM_TEST_VAST_NFS_AMDGPU_KO loads next to the installed VAST sunrpc
       (checked before the driver is installed).
    3. Single node: POSIX file operations and a GPU -> NFS -> GPU round trip on every GPU, through an NFS mount
       served by the VAST client (ROCM_TEST_VAST_NFS_DIR, or a loopback export of a scratch directory).
    4. Multi-node: every node mounts the same export at ROCM_TEST_VAST_NFS_DIR. All nodes run the round trip
       concurrently, then each node verifies on its GPUs the files that the previous node's GPUs wrote.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/functional/vast_nfs_test/:
    hw.gpu, layer.driver, ci.nightly, e2e.stack, os.linux

Explicit markers:
    runtime.fast / runtime.medium on every test.
    hw.cpu_only on the driver checks: they inspect the host where pytest runs without acquiring a GPU, so they still
    run, and report the incompatibility, when amdgpu could not load and no GPU is visible.
    hw.multi_gpu + gpu_count("all") on the data-path tests, which use every GPU of a node.
    e2e.multinode + ci.weekly on the multi-node test.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import logging
import os
import re
import shlex

import pytest

from tests.e2e.functional.vast_nfs_test._constants import AMDGPU_KO_ENV, BINARY_NAME, FIX_HINT, NFS_DIR_ENV
from tests.e2e.functional.vast_nfs_test._node_checks import (
    has_sunrpc_fix,
    nfs_mount_problem,
    predict_load,
    probe_node,
)

logger = logging.getLogger(__name__)

_RESULT_RE = re.compile(r"^RESULT: (PASS|FAIL) (\d+)/(\d+) files passed$", re.MULTILINE)

# Written through the NFS client, renamed, read back with O_DIRECT (from the server, not the client page cache).
_POSIX_CHECK = r"""
set -eo pipefail
d=$1/posix
mkdir "$d"
want=$(head -c 64M /dev/urandom | tee "$d/data.tmp" | md5sum | cut -d' ' -f1)
sync "$d/data.tmp"
mv "$d/data.tmp" "$d/data"
got=$(dd if="$d/data" iflag=direct bs=1M status=none | md5sum | cut -d' ' -f1)
[ "$want" = "$got" ] || { echo "checksum mismatch: wrote $want, read back $got"; exit 1; }
rm "$d/data"
rmdir "$d"
echo "POSIX OK"
"""


def _assert_files_passed(result, what: str, expected_files: int | None = None) -> int:
    """Assert that a gpu_nfs_test run passed every file; return the number of files it handled."""
    out = result.stdout
    match = _RESULT_RE.search(out)
    assert match is not None, (
        f"{what}: gpu_nfs_test printed no RESULT line (exit={result.exit_code}):\n"
        f"stdout: {out[-3000:]}\nstderr: {result.stderr[-1000:]}"
    )
    passed, total = int(match.group(2)), int(match.group(3))
    failures = "\n".join(line for line in out.splitlines() if line.startswith("file ") and " FAIL " in line)
    diag = f"{what}: {passed}/{total} files passed (exit={result.exit_code}):\n{failures or out[-3000:]}"
    assert result.ok, diag
    assert match.group(1) == "PASS", diag
    assert passed == total, diag
    if expected_files is not None:
        assert total == expected_files, f"{what}: handled {total} files, expected {expected_files}:\n{out[-2000:]}"
    return total


@pytest.mark.hw.cpu_only
@pytest.mark.runtime.fast
def test_amdgpu_loads_with_vast_nfs(cpu_executor):
    """amdgpu loads next to the VAST NFS sunrpc and binds every AMD GPU of this host."""
    facts = probe_node(cpu_executor)
    if facts.count("pci_gpus") == 0:
        pytest.skip("no AMD GPU PCI device on this host")
    if not facts.vast_installed:
        pytest.skip("VAST NFS client (vastnfs-dkms) is not installed on this host")
    report = facts.report()
    logger.info("VAST NFS / amdgpu state:\n%s", report)

    assert facts.sunrpc_kind != "stock", f"VAST NFS is installed, but sunrpc resolves to the stock module:\n{report}"
    assert facts.get("sunrpc_loaded_srcversion") in (
        "",
        facts.get("sunrpc_file_srcversion"),
    ), f"the loaded sunrpc is not the VAST build on disk; reboot or reload the NFS modules:\n{report}"
    if has_sunrpc_fix(facts) and facts.imports_sunrpc_symbol:
        pytest.fail(
            f"amdgpu {facts.amdgpu_version_text} is 31.70.1 or newer but still depends on sunrpc; "
            f"the symbol_get() fix has regressed:\n{report}"
        )

    prediction = predict_load(facts)
    if prediction.will_load is False:
        if facts.all_gpus_bound:
            pytest.fail(
                f"Latent amdgpu/VAST NFS incompatibility: amdgpu is loaded now, but the installed amdgpu "
                f"{facts.amdgpu_version_text} will fail to load at the next boot: {prediction.reason}. "
                f"Fix: {FIX_HINT}.\n{report}"
            )
        pytest.fail(
            f"Known amdgpu/VAST NFS incompatibility: amdgpu {facts.amdgpu_version_text} cannot load with "
            f"VAST NFS {facts.get('vast_pkg')}, so no GPU is visible: {prediction.reason}. Fix: {FIX_HINT}.\n{report}"
        )
    assert facts.all_gpus_bound, (
        f"amdgpu should load ({prediction.reason}) but is bound to {facts.count('amdgpu_bound_gpus')}/"
        f"{facts.count('pci_gpus')} GPUs. If the driver was installed after the last boot, reboot:\n{report}"
    )
    assert facts.count("kfd_gpu_nodes") > 0, f"amdgpu is bound, but KFD exposes no GPU node:\n{report}"


@pytest.mark.hw.cpu_only
@pytest.mark.runtime.fast
def test_candidate_amdgpu_loads_with_vast_nfs(cpu_executor):
    """The amdgpu.ko named by ROCM_TEST_VAST_NFS_AMDGPU_KO can load next to the installed VAST NFS sunrpc."""
    candidate = os.environ.get(AMDGPU_KO_ENV, "").strip()
    if not candidate:
        pytest.skip(f"set {AMDGPU_KO_ENV} to an amdgpu.ko to check it against the installed VAST NFS sunrpc")
    facts = probe_node(cpu_executor, amdgpu_ko=candidate)
    if not facts.vast_installed:
        pytest.skip("VAST NFS client (vastnfs-dkms) is not installed on this host")
    report = facts.report()
    assert facts.get("amdgpu_depends") or facts.get(
        "amdgpu_file_version"
    ), f"cannot read module information from {candidate}:\n{report}"
    prediction = predict_load(facts)
    assert prediction.will_load is True, (
        f"{candidate} (amdgpu {facts.amdgpu_version_text}) will not load next to VAST NFS "
        f"{facts.get('vast_pkg')}: {prediction.reason}. Fix: {FIX_HINT}.\n{report}"
    )


@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count("all")
@pytest.mark.runtime.fast
def test_vast_nfs_gpu_round_trip(target_executor, nfs_workdir: str, gpu_nfs_run: Callable):
    """POSIX file operations and a GPU -> NFS -> GPU round trip on every GPU, through the VAST NFS client."""
    posix = target_executor.run(f"bash -c {shlex.quote(_POSIX_CHECK)} posix {shlex.quote(nfs_workdir)}", timeout=600.0)
    diag = (
        f"POSIX file operations on {nfs_workdir} failed (exit={posix.exit_code}):\n"
        f"{posix.stdout[-2000:]}\n{posix.stderr[-2000:]}"
    )
    assert posix.ok, diag
    assert "POSIX OK" in posix.stdout, diag
    result = gpu_nfs_run(target_executor, "roundtrip", nfs_workdir, tag="roundtrip")
    _assert_files_passed(result, "GPU round trip", expected_files=target_executor.visible_gpu_count)


def _on_every_node(nodes: list, fn: Callable) -> list:
    """Run ``fn(index, executor)`` for every node concurrently; return the results in node order."""
    with ThreadPoolExecutor(max_workers=len(nodes)) as pool:
        return list(pool.map(fn, range(len(nodes)), nodes))


def _binary_on_every_node(nodes: list, names: list[str], binary: str, workdir: str) -> str:
    """Return a gpu_nfs_test path that every node can run, staging a copy on the shared mount when needed."""
    present = [node.run(f"test -x {shlex.quote(binary)}", timeout=30.0).ok for node in nodes]
    if all(present):
        return binary
    if not any(present):
        pytest.fail(f"{binary} is not visible on any node ({', '.join(names)}); it is built on the build node")
    staged = f"{workdir}/{BINARY_NAME}"
    copied = nodes[present.index(True)].run(f"cp {shlex.quote(binary)} {shlex.quote(staged)}", timeout=120.0)
    assert copied.ok, f"could not stage {binary} on the shared mount: {copied.stderr}"
    return staged


@pytest.mark.e2e.multinode
@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count("all")
@pytest.mark.ci.weekly
@pytest.mark.runtime.medium
def test_vast_nfs_cross_node_gpu_data(target_executor, request: pytest.FixtureRequest, gpu_nfs_run: Callable):
    """GPU data written through the VAST NFS client on one node is read back intact on another node's GPUs."""
    shared = os.environ.get(NFS_DIR_ENV, "").strip()
    if not shared:
        pytest.skip(f"set {NFS_DIR_ENV} to a VAST NFS export mounted at the same path on every node")
    nodes = list(target_executor)
    names = [node.run("hostname -s", timeout=30.0).stdout.strip() or f"node{i}" for i, node in enumerate(nodes)]

    for name, node in zip(names, nodes, strict=True):
        facts = probe_node(node)
        report = facts.report()
        assert facts.vast_installed, f"{name}: the VAST NFS client is not installed:\n{report}"
        prediction = predict_load(facts)
        assert (
            prediction.will_load is not False
        ), f"{name}: amdgpu cannot load next to the VAST sunrpc: {prediction.reason}. Fix: {FIX_HINT}.\n{report}"
        assert facts.all_gpus_bound, f"{name}: amdgpu is not bound to every GPU:\n{report}"
        problem, info = nfs_mount_problem(node, shared)
        assert problem is None, f"{name}: {problem}\nmount: {info}"

    prefix = f"{shared.rstrip('/')}/vast_nfs_test."
    made = nodes[0].run(f"mktemp -d {shlex.quote(prefix)}XXXXXX", timeout=60.0)
    workdir = made.stdout.strip()
    if not made.ok or not workdir.startswith(prefix):
        pytest.fail(f"{names[0]}: could not create a test directory under {shared}: {made.stderr}")
    try:
        for name, node in zip(names, nodes, strict=True):
            assert node.run(f"test -d {shlex.quote(workdir)}", timeout=60.0).ok, f"{name} does not see {workdir}"
        binary = _binary_on_every_node(nodes, names, request.getfixturevalue("gpu_nfs_binary"), workdir)

        # Every node at once: write, read back and verify on each GPU.
        results = _on_every_node(nodes, lambda i, node: gpu_nfs_run(node, "roundtrip", workdir, f"rt{i}", None, binary))
        for name, result in zip(names, results, strict=True):
            _assert_files_passed(result, f"{name}: concurrent round trip")

        # Every node writes one file per GPU, then the next node verifies those files on its own GPUs.
        writes = _on_every_node(nodes, lambda i, node: gpu_nfs_run(node, "write", workdir, f"node{i}", None, binary))
        files = [_assert_files_passed(result, f"{name}: write") for name, result in zip(names, writes, strict=True)]
        prev = [(i - 1) % len(nodes) for i in range(len(nodes))]
        verifies = _on_every_node(
            nodes, lambda i, node: gpu_nfs_run(node, "verify", workdir, f"node{prev[i]}", files[prev[i]], binary)
        )
        for i, result in enumerate(verifies):
            _assert_files_passed(
                result, f"{names[i]}: verify data written by {names[prev[i]]}", expected_files=files[prev[i]]
            )
    finally:
        nodes[0].run(f"rm -rf {shlex.quote(workdir)}", timeout=600.0)
