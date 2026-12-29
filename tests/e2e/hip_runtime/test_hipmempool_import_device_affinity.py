# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_hipmempool_import_device_affinity.py — hipMemPoolImportFromShareableHandle
device-affinity coverage.

Validates that an imported mempool binds to the caller's active HIP device,
not a hardcoded device 0. Linux-only (AF_UNIX SCM_RIGHTS, prctl).

Validates:
    1. Non-zero device residency (last visible device + device-0 control).
    2. Cross-process IPC producer/consumer with UNIX fd pass.
    3. Functional alloc+kernel on imported last visible device (FUNCTIONAL-OK).
    4. Full visible-device sweep (--sweep).
    5. Single-GPU sanity / multi-GPU skip gating.
    6. Concurrent producer/consumer pairs for each non-zero device
       (functional-only under concurrency; residency covered by TC-2).

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/hip_runtime/:
    hw.gpu, layer.runtime, ci.nightly, e2e.stack, os.linux

Explicit markers:
    hw.multi_gpu + gpu_count(2) on multi-GPU cases; runtime.fast on all.
"""

from __future__ import annotations

import os
import re
import shlex

import pytest

_TC_TIMEOUT = 60.0
_IPC_TIMEOUT = 30
# Wall budget for concurrent producer/consumer pairs (per-pair TC timeout + buffer).
_IPC_PAIR_TIMEOUT = _TC_TIMEOUT + 30.0
_IPC_STRESS_TIMEOUT = 180.0
# AF_UNIX sun_path is typically 108 bytes; keep IPC coord dirs under /tmp.
_IPC_COORD_ROOT = "/tmp/hipmempool_ipc"

_RESIDENCY_OK_RE = re.compile(r"^RESIDENCY-OK device=(\d+)$", re.MULTILINE)
_FUNCTIONAL_OK_RE = re.compile(r"^FUNCTIONAL-OK device=(\d+)$", re.MULTILINE)
_PRODUCER_RC_RE = re.compile(r"^PRODUCER_RC=(\d+)$", re.MULTILINE)
_CONSUMER_RC_RE = re.compile(r"^CONSUMER_RC=(\d+)$", re.MULTILINE)
_PAIR_OK_RE = re.compile(r"^PAIR_OK device=(\d+)$", re.MULTILINE)
_PAIR_FAIL_RE = re.compile(r"^PAIR_FAIL device=(\d+)", re.MULTILINE)


def _require_multi_gpu(target_executor) -> int:
    """Return visible GPU count after ``gpu_count(2)`` allocation.

    Fewer than two visible devices here is an infrastructure failure (allocator
    claimed multi-GPU), not a capability skip — fail so CI surfaces the broken
    setup instead of silently suppressing the run.
    """
    avail = int(target_executor.visible_gpu_count)
    if avail < 2:
        pytest.fail(f"need >=2 GPUs after gpu_count(2) allocation, found {avail}")
    return avail


def _rock_ld(ld_path: dict) -> str:
    """Use only the rock_dir lib entry to avoid mixed ROCm installs on the SUT."""
    raw = ld_path["LD_LIBRARY_PATH"]
    return raw.split(os.pathsep)[0] if raw else raw


def _run_residency(
    target_executor,
    ld_path: dict,
    binary: str,
    *args: str,
) -> object:
    """Run mempool_import_residency with quoted paths and a TC wall timeout."""
    ld = shlex.quote(_rock_ld(ld_path))
    bin_q = shlex.quote(binary)
    arg_str = " ".join(shlex.quote(a) for a in args)
    return target_executor.run(
        f"env LD_LIBRARY_PATH={ld} {bin_q} {arg_str}".rstrip(),
        timeout=_TC_TIMEOUT,
    )


def _assert_residency_ok(result, device: int) -> None:
    """Assert exit 0 and an exact RESIDENCY-OK device=N line."""
    assert result.ok, (
        f"mempool_import_residency failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    matched = {int(m.group(1)) for m in _RESIDENCY_OK_RE.finditer(result.stdout)}
    assert device in matched, f"missing RESIDENCY-OK device={device}:\n{result.stdout[:2000]}"


def _assert_functional_ok(result, device: int) -> None:
    """Assert an exact FUNCTIONAL-OK device=N line (caller already checked result.ok)."""
    matched = {int(m.group(1)) for m in _FUNCTIONAL_OK_RE.finditer(result.stdout)}
    assert device in matched, f"missing FUNCTIONAL-OK device={device}:\n{result.stdout[:2000]}"


def _run_ipc_pair(
    target_executor,
    ld_path: dict,
    binary: str,
    consumer_device: int,
    coord_parent: str,
) -> object:
    """Run one producer/consumer pair; emit PRODUCER_RC / CONSUMER_RC lines."""
    ld = shlex.quote(_rock_ld(ld_path))
    bin_q = shlex.quote(binary)
    parent_q = shlex.quote(coord_parent)
    ipc_to = _IPC_TIMEOUT
    cons_dev = int(consumer_device)
    script = f"""
set -u
mkdir -p {parent_q}
COORD=$(mktemp -d {parent_q}/coord_XXXXXX)
cleanup() {{ rm -rf "$COORD"; }}
trap cleanup EXIT
env LD_LIBRARY_PATH={ld} {bin_q} --role producer --device 0 \\
  --coord-dir "$COORD" --timeout {ipc_to} &
PID_P=$!
env LD_LIBRARY_PATH={ld} {bin_q} --role consumer --device {cons_dev} \\
  --coord-dir "$COORD" --timeout {ipc_to} &
PID_C=$!
wait "$PID_P"; RC_P=$?
wait "$PID_C"; RC_C=$?
echo "PRODUCER_RC=$RC_P"
echo "CONSUMER_RC=$RC_C"
test "$RC_P" -eq 0 -a "$RC_C" -eq 0
"""
    return target_executor.run(f"bash -c {shlex.quote(script)}", timeout=_IPC_PAIR_TIMEOUT)


@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count(2)
@pytest.mark.runtime.fast
def test_tc1_nonzero_device_import_residency(
    target_executor,
    ld_path: dict,
    mempool_import_residency_binary: str,
):
    """Export/import on the last visible device and device 0; residency must match."""
    avail = _require_multi_gpu(target_executor)
    nonzero = avail - 1

    result_nz = _run_residency(target_executor, ld_path, mempool_import_residency_binary, "--device", str(nonzero))
    if result_nz.exit_code == 2:
        pytest.fail(
            f"device {nonzero} not visible after gpu_count(2) allocation:\n"
            f"stdout: {result_nz.stdout[:2000]}\nstderr: {result_nz.stderr[:500]}"
        )
    _assert_residency_ok(result_nz, nonzero)

    result0 = _run_residency(target_executor, ld_path, mempool_import_residency_binary, "--device", "0")
    _assert_residency_ok(result0, 0)


@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count(2)
@pytest.mark.runtime.fast
def test_tc2_cross_process_ipc_import_residency(
    target_executor,
    ld_path: dict,
    mempool_ipc_producer_consumer_binary: str,
):
    """Producer on device 0; consumer on the last visible device in a separate process."""
    avail = _require_multi_gpu(target_executor)
    consumer_device = avail - 1

    result = _run_ipc_pair(
        target_executor,
        ld_path,
        mempool_ipc_producer_consumer_binary,
        consumer_device,
        _IPC_COORD_ROOT,
    )
    prod = _PRODUCER_RC_RE.search(result.stdout)
    cons = _CONSUMER_RC_RE.search(result.stdout)
    assert prod is not None, f"missing PRODUCER_RC line:\n{result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    assert cons is not None, f"missing CONSUMER_RC line:\n{result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    assert result.ok, (
        f"IPC pair shell failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    assert int(prod.group(1)) == 0, f"producer rc={prod.group(1)}:\n{result.stdout[:2000]}"
    assert int(cons.group(1)) == 0, f"consumer rc={cons.group(1)}:\n{result.stdout[:2000]}"


@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count(2)
@pytest.mark.runtime.fast
def test_tc3_import_then_allocate_functional_check(
    target_executor,
    ld_path: dict,
    mempool_import_residency_binary: str,
):
    """Import on the last visible device then alloc+kernel must report FUNCTIONAL-OK."""
    avail = _require_multi_gpu(target_executor)
    nonzero = avail - 1

    result = _run_residency(target_executor, ld_path, mempool_import_residency_binary, "--device", str(nonzero))
    if result.exit_code == 2:
        pytest.fail(
            f"device {nonzero} not visible after gpu_count(2) allocation:\n"
            f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
        )
    assert result.ok, (
        f"mempool_import_residency failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    _assert_functional_ok(result, nonzero)


@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count(2)
@pytest.mark.runtime.fast
def test_tc4_full_device_sweep_regression_guard(
    target_executor,
    ld_path: dict,
    mempool_import_residency_binary: str,
):
    """Sweep every visible device as the active import device."""
    avail = _require_multi_gpu(target_executor)

    result = _run_residency(target_executor, ld_path, mempool_import_residency_binary, "--sweep")
    assert result.ok, (
        f"device sweep failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:3000]}\nstderr: {result.stderr[:500]}"
    )
    residency = {int(m.group(1)) for m in _RESIDENCY_OK_RE.finditer(result.stdout)}
    functional = {int(m.group(1)) for m in _FUNCTIONAL_OK_RE.finditer(result.stdout)}
    expected = set(range(avail))
    assert residency == expected, (
        f"sweep residency devices {sorted(residency)} != {sorted(expected)}:\n" f"{result.stdout[:3000]}"
    )
    assert functional == expected, (
        f"sweep functional devices {sorted(functional)} != {sorted(expected)}:\n" f"{result.stdout[:3000]}"
    )


@pytest.mark.runtime.fast
def test_tc5_single_gpu_sanity_and_skip_gating(
    target_executor,
    ld_path: dict,
    mempool_import_residency_binary: str,
):
    """On one GPU, device-0 import must pass; multi-GPU nodes skip (covered by TC1-TC4)."""
    avail = int(target_executor.visible_gpu_count)
    if avail >= 2:
        pytest.skip(f"multi-GPU node ({avail} devices); single-GPU sanity covered by TC1-TC4")

    result = _run_residency(target_executor, ld_path, mempool_import_residency_binary, "--device", "0")
    assert result.ok, (
        f"single-GPU device-0 check failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    _assert_residency_ok(result, 0)
    _assert_functional_ok(result, 0)


@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count(2)
@pytest.mark.runtime.fast
def test_tc6_concurrent_multiprocess_multidevice_stress(
    target_executor,
    ld_path: dict,
    mempool_ipc_producer_consumer_binary: str,
):
    """Launch one producer/consumer pair per non-zero visible device concurrently.

    Consumers use ``--no-residency-check`` so concurrent hipMemGetInfo deltas on
    shared device 0 cannot flake the stress case; TC-2 still validates residency.
    """
    avail = _require_multi_gpu(target_executor)

    ld = shlex.quote(_rock_ld(ld_path))
    bin_q = shlex.quote(mempool_ipc_producer_consumer_binary)
    parent_q = shlex.quote(_IPC_COORD_ROOT)

    ipc_to = _IPC_TIMEOUT
    launch_blocks = []
    for device in range(1, avail):
        launch_blocks.append(f"""
COORD=$(mktemp -d {parent_q}/coord_dev{device}_XXXXXX)
COORDS+=("$COORD")
env LD_LIBRARY_PATH={ld} {bin_q} --role producer --device 0 \\
  --coord-dir "$COORD" --timeout {ipc_to} &
PROD_PIDS+=($!)
env LD_LIBRARY_PATH={ld} {bin_q} --role consumer --device {device} \\
  --coord-dir "$COORD" --timeout {ipc_to} --no-residency-check &
CONS_PIDS+=($!)
DEVICES+=({device})
""")

    script = f"""
set -u
mkdir -p {parent_q}
PROD_PIDS=()
CONS_PIDS=()
DEVICES=()
COORDS=()
cleanup() {{
  for d in "${{COORDS[@]:-}}"; do
    rm -rf "$d"
  done
}}
trap cleanup EXIT
{"".join(launch_blocks)}
ALL_OK=1
for i in "${{!DEVICES[@]}}"; do
  wait "${{PROD_PIDS[$i]}}"; RC_P=$?
  wait "${{CONS_PIDS[$i]}}"; RC_C=$?
  DEV="${{DEVICES[$i]}}"
  if [[ "$RC_P" -eq 0 && "$RC_C" -eq 0 ]]; then
    echo "PAIR_OK device=$DEV"
  else
    echo "PAIR_FAIL device=$DEV producer_rc=$RC_P consumer_rc=$RC_C"
    ALL_OK=0
  fi
done
test "$ALL_OK" -eq 1
"""
    result = target_executor.run(f"bash -c {shlex.quote(script)}", timeout=_IPC_STRESS_TIMEOUT)
    assert result.ok, (
        f"concurrent IPC stress failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:3000]}\nstderr: {result.stderr[:500]}"
    )
    assert _PAIR_FAIL_RE.search(result.stdout) is None, f"one or more concurrent pairs failed:\n{result.stdout[:3000]}"
    ok_devices = {int(m.group(1)) for m in _PAIR_OK_RE.finditer(result.stdout)}
    expected = set(range(1, avail))
    assert ok_devices == expected, (
        f"PAIR_OK devices {sorted(ok_devices)} != {sorted(expected)}:\n" f"{result.stdout[:3000]}"
    )
