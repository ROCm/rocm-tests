# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_hipmempool_device_affinity.py -- hipMemPool import device-affinity test suite.

Validation suite for hipMemPoolImportFromShareableHandle device-selection behavior.
``hipMemPoolImportFromShareableHandle`` previously hardcoded the importing
pool to device 0 instead of the caller's active HIP device, so a thread or
process that called ``hipSetDevice(N)`` (N != 0) before importing a
shareable mempool handle still silently got a pool bound to device 0. The
import call itself reported success, so this was a silent wrong-device
residency issue rather than a hard failure.

Validates:
    1. TC-1: ``hipSetDevice(N)`` then export/import binds the imported pool
       to device N, not device 0.
    2. TC-2: Cross-process IPC import binds to the consumer's active device,
       not device 0 and not the producer's device.
    3. TC-3: Import-then-allocate functional check -- an allocation from an
       imported pool is kernel-write/readback correct.
    4. TC-4: Full device sweep -- every visible device index resolves to
       itself as the active device during import.
    5. TC-5: Single-GPU sanity -- the device-0 import/allocate functional
       path passes without requiring multi-GPU hardware.
    6. TC-6: Concurrent producer/consumer pairs report correct per-process
       residency with no cross-interference.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/hip_runtime/:
    hw.gpu, layer.runtime, ci.nightly, e2e.stack, os.linux

Explicit markers:
    hw.multi_gpu + gpu_count(2) overrides hw.gpu for TC-1, TC-2, TC-3, TC-4, TC-6.
    runtime.fast: TC-1, TC-3, TC-5.
    runtime.medium: TC-2, TC-4, TC-6.

Binaries compiled via CMake from
``tests/e2e/hip_runtime/hipmempool_device_affinity/src``.
"""

from __future__ import annotations

import re
import shlex
import time

import pytest

# Device index exercised as the "non-zero" case throughout this suite; the
# framework caps visible devices to gpu_count(2), so index 1 is always the
# last visible device for these tests.
_NONZERO_DEVICE = 1
_HANDSHAKE_TIMEOUT_SEC = 30
_STOP_GRACE_SEC = 20.0
_POLL_INTERVAL_SEC = 0.5

# Number of concurrent producer/consumer pairs exercised by TC-6. The suite
# requires only 2 visible GPUs (gpu_count(2)), so "one pair per non-zero
# device" degenerates to a single device pair; running several concurrent
# pairs against that same device/consumer pairing still exercises the
# "simultaneous imports, no cross-interference" guarantee the original test
# case targets.
_CONCURRENT_PAIR_COUNT = 3


def _residency_ok_re(device: int) -> re.Pattern[str]:
    return re.compile(rf"^RESIDENCY-OK device={device}$", re.MULTILINE)


def _functional_ok_re(device: int) -> re.Pattern[str]:
    return re.compile(rf"^FUNCTIONAL-OK device={device}$", re.MULTILINE)


def _base_dir(run_ctx, request) -> str:
    """Node-local scratch dir, unique per test invocation (param id included)."""
    tag = re.sub(r"[^A-Za-z0-9_.-]", "_", request.node.name)
    return f"/tmp/hipmempool_ipc_{run_ctx.run_id}_{tag}"  # nosec B108 - node-local scratch


def _wait_until_done(procs: list, deadline_sec: float) -> None:
    """Poll until every background process has exited or the deadline passes."""
    deadline = time.monotonic() + deadline_sec
    while time.monotonic() < deadline:
        if all(not proc.is_alive for proc in procs):
            return
        time.sleep(_POLL_INTERVAL_SEC)


def _producer_consumer_commands(ld: str, binary: str, coord_dir: str) -> tuple[str, str]:
    """Build the producer (device 0) / consumer (``_NONZERO_DEVICE``) command pair for one coord-dir."""
    quoted_prefix = f"env LD_LIBRARY_PATH={shlex.quote(ld)} {shlex.quote(binary)}"
    quoted_coord = shlex.quote(coord_dir)
    producer_cmd = (
        f"{quoted_prefix} --role producer --device 0 --coord-dir {quoted_coord} --timeout {_HANDSHAKE_TIMEOUT_SEC}"
    )
    consumer_cmd = (
        f"{quoted_prefix} --role consumer --device {_NONZERO_DEVICE} --coord-dir {quoted_coord}"
        f" --timeout {_HANDSHAKE_TIMEOUT_SEC}"
    )
    return producer_cmd, consumer_cmd


def _launch_pair(target_executor, ld: str, binary: str, coord_dir: str, label: str) -> tuple:
    """Create *coord_dir* and launch one producer/consumer pair labeled *label*; return their handles."""
    mkdir_result = target_executor.run(f"mkdir -p {shlex.quote(coord_dir)}")
    assert mkdir_result.ok, f"could not create coordination dir {coord_dir}: {mkdir_result.stderr[:400]}"

    producer_cmd, consumer_cmd = _producer_consumer_commands(ld, binary, coord_dir)
    return (
        target_executor.start_background(
            producer_cmd, timeout=_STOP_GRACE_SEC, console_label=f"mempool_ipc/{label}/producer"
        ),
        target_executor.start_background(
            consumer_cmd, timeout=_STOP_GRACE_SEC, console_label=f"mempool_ipc/{label}/consumer"
        ),
    )


@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count(2)
@pytest.mark.runtime.fast
def test_tc1_nonzero_device_import_residency(
    target_executor,
    ld_path: dict,
    mempool_import_residency_binary: str,
):
    """Importing on a non-zero active device must bind the pool to that device, not device 0."""
    ld = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    binary = shlex.quote(mempool_import_residency_binary)
    result = target_executor.run(f"env LD_LIBRARY_PATH={ld} {binary} --device {_NONZERO_DEVICE}")

    assert (
        result.ok
    ), f"TC-1 failed (exit={result.exit_code}):\nstdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    assert _residency_ok_re(_NONZERO_DEVICE).search(
        result.stdout
    ), f"TC-1 did not report residency on device {_NONZERO_DEVICE}:\n{result.stdout[:1500]}"
    assert "PASS: all tested device" in result.stdout, f"TC-1 did not report an overall PASS:\n{result.stdout[:1500]}"


@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count(2)
@pytest.mark.runtime.medium
def test_tc2_cross_process_ipc_import_residency(
    target_executor,
    ld_path: dict,
    mempool_ipc_producer_consumer_binary: str,
    run_ctx,
    request,
):
    """A consumer process importing on a non-zero device must not resolve to device 0 or the producer's device."""
    coord_dir = _base_dir(run_ctx, request)

    setup = target_executor.run(f"mkdir -p {shlex.quote(coord_dir)}")
    assert setup.ok, f"could not create coordination dir {coord_dir}: {setup.stderr[:400]}"

    producer_cmd, consumer_cmd = _producer_consumer_commands(
        ld_path["LD_LIBRARY_PATH"], mempool_ipc_producer_consumer_binary, coord_dir
    )
    producer_proc = target_executor.start_background(
        producer_cmd, timeout=_STOP_GRACE_SEC, console_label="mempool_ipc/producer"
    )
    consumer_proc = target_executor.start_background(
        consumer_cmd, timeout=_STOP_GRACE_SEC, console_label="mempool_ipc/consumer"
    )
    try:
        _wait_until_done([producer_proc, consumer_proc], _HANDSHAKE_TIMEOUT_SEC + 15.0)
        producer_result = producer_proc.stop(timeout=_STOP_GRACE_SEC)
        consumer_result = consumer_proc.stop(timeout=_STOP_GRACE_SEC)
    finally:
        target_executor.run(f"rm -rf {shlex.quote(coord_dir)}")

    assert producer_result.ok, (
        f"TC-2 producer failed (exit={producer_result.exit_code}):\n"
        f"stdout: {producer_result.stdout[:1500]}\nstderr: {producer_result.stderr[:500]}"
    )
    assert consumer_result.ok, (
        f"TC-2 consumer failed (exit={consumer_result.exit_code}):\n"
        f"stdout: {consumer_result.stdout[:1500]}\nstderr: {consumer_result.stderr[:500]}"
    )
    expected = f"PASS: imported pool resident on device {_NONZERO_DEVICE} (not device 0)"
    assert (
        expected in consumer_result.stdout
    ), f"TC-2 consumer did not confirm residency on device {_NONZERO_DEVICE}:\n{consumer_result.stdout[:1500]}"


@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count(2)
@pytest.mark.runtime.fast
def test_tc3_import_then_allocate_functional_check(
    target_executor,
    ld_path: dict,
    mempool_import_residency_binary: str,
):
    """An allocation from a pool imported on a non-zero device must be kernel-write/readback correct."""
    ld = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    binary = shlex.quote(mempool_import_residency_binary)
    result = target_executor.run(f"env LD_LIBRARY_PATH={ld} {binary} --device {_NONZERO_DEVICE}")

    assert (
        result.ok
    ), f"TC-3 failed (exit={result.exit_code}):\nstdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    assert _functional_ok_re(_NONZERO_DEVICE).search(
        result.stdout
    ), f"TC-3 did not report a functional pass on device {_NONZERO_DEVICE}:\n{result.stdout[:1500]}"


@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count(2)
@pytest.mark.runtime.medium
def test_tc4_full_device_sweep(
    target_executor,
    ld_path: dict,
    mempool_import_residency_binary: str,
):
    """Every visible device index must resolve to itself as the active device during import."""
    ld = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    binary = shlex.quote(mempool_import_residency_binary)
    result = target_executor.run(f"env LD_LIBRARY_PATH={ld} {binary} --sweep")

    assert (
        result.ok
    ), f"TC-4 failed (exit={result.exit_code}):\nstdout: {result.stdout[:3000]}\nstderr: {result.stderr[:500]}"
    for device in (0, _NONZERO_DEVICE):
        assert _residency_ok_re(device).search(
            result.stdout
        ), f"TC-4 sweep did not report residency on device {device}:\n{result.stdout[:3000]}"
        assert _functional_ok_re(device).search(
            result.stdout
        ), f"TC-4 sweep did not report a functional pass on device {device}:\n{result.stdout[:3000]}"
    assert "PASS: all tested device" in result.stdout, f"TC-4 did not report an overall PASS:\n{result.stdout[:3000]}"


@pytest.mark.hw.gpu
@pytest.mark.runtime.fast
def test_tc5_single_gpu_sanity(
    target_executor,
    ld_path: dict,
    mempool_import_residency_binary: str,
):
    """Device-0 import/allocate functional path must pass on single-GPU hosts.

    Multi-GPU-dependent cases (TC-1, TC-2, TC-3, TC-4, TC-6) are gated by
    ``gpu_count(2)``, which the framework auto-skips on nodes with fewer than
    2 GPUs; no manual skip logic is needed here.
    """
    ld = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    binary = shlex.quote(mempool_import_residency_binary)
    result = target_executor.run(f"env LD_LIBRARY_PATH={ld} {binary} --device 0")

    assert (
        result.ok
    ), f"TC-5 failed (exit={result.exit_code}):\nstdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    assert _residency_ok_re(0).search(
        result.stdout
    ), f"TC-5 did not report residency on device 0:\n{result.stdout[:1500]}"
    assert _functional_ok_re(0).search(
        result.stdout
    ), f"TC-5 did not report a functional pass on device 0:\n{result.stdout[:1500]}"


@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count(2)
@pytest.mark.runtime.medium
def test_tc6_concurrent_multiprocess_multidevice_stress(
    target_executor,
    ld_path: dict,
    mempool_ipc_producer_consumer_binary: str,
    run_ctx,
    request,
):
    """Several concurrent producer/consumer pairs must each report correct residency with no interference."""
    base_dir = _base_dir(run_ctx, request)

    setup = target_executor.run(f"mkdir -p {shlex.quote(base_dir)}")
    assert setup.ok, f"could not create base scratch dir {base_dir}: {setup.stderr[:400]}"

    procs: dict[str, tuple] = {}
    try:
        for pair_idx in range(_CONCURRENT_PAIR_COUNT):
            label = f"pair{pair_idx}"
            procs[label] = _launch_pair(
                target_executor,
                ld_path["LD_LIBRARY_PATH"],
                mempool_ipc_producer_consumer_binary,
                f"{base_dir}/{label}",
                label,
            )

        all_procs = [p for pair in procs.values() for p in pair]
        _wait_until_done(all_procs, _HANDSHAKE_TIMEOUT_SEC + 15.0)

        results = {
            label: (producer_proc.stop(timeout=_STOP_GRACE_SEC), consumer_proc.stop(timeout=_STOP_GRACE_SEC))
            for label, (producer_proc, consumer_proc) in procs.items()
        }
    finally:
        target_executor.run(f"rm -rf {shlex.quote(base_dir)}")

    expected = f"PASS: imported pool resident on device {_NONZERO_DEVICE} (not device 0)"
    for label, (producer_result, consumer_result) in results.items():
        assert producer_result.ok, (
            f"TC-6 {label} producer failed (exit={producer_result.exit_code}):\n"
            f"stdout: {producer_result.stdout[:1500]}\nstderr: {producer_result.stderr[:500]}"
        )
        assert consumer_result.ok, (
            f"TC-6 {label} consumer failed (exit={consumer_result.exit_code}):\n"
            f"stdout: {consumer_result.stdout[:1500]}\nstderr: {consumer_result.stderr[:500]}"
        )
        assert expected in consumer_result.stdout, (
            f"TC-6 {label} consumer did not confirm residency on device {_NONZERO_DEVICE}:\n"
            f"{consumer_result.stdout[:1500]}"
        )
