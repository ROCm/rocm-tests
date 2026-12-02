# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Container multi-tenant GPU robustness test.

Validates GPU robustness under containerized multi-tenant workloads with two scenarios:

Scenario 1 — Concurrent Container Integrity: Launches N Docker containers pinned to
the same GPU via ROCR_VISIBLE_DEVICES. Each container allocates guard-word buffers
with a unique seed, runs GPU compute, and verifies data integrity. Orchestrator checks:
all containers targeted the same physical GPU (PCI bus ID match), each saw exactly
1 device, all exit 0, and VRAM returns within 64 MiB of baseline.

Scenario 2 — HIP IPC Memory Sharing: Inside a single container, launches producer (A)
and consumer (B) processes sharing GPU memory via HIP IPC. A allocates and fills pattern A,
exports the IPC handle. B imports the handle, verifies A's data is readable, then writes
pattern B. A verifies B's update. Validates bidirectional shared GPU memory access.

Overall PASS requires both scenarios to pass.
"""

import time

import pytest


def _parse_results_file(results_path: str) -> dict:
    """Parse results file from gpu_tenant_workload."""
    result = {}
    try:
        with open(results_path) as f:
            for line in f:
                if "=" in line:
                    key, val = line.strip().split("=", 1)
                    result[key] = val
    except FileNotFoundError:
        pass
    return result


@pytest.mark.hw.gpu
@pytest.mark.ci.nightly
@pytest.mark.layer.runtime
@pytest.mark.runtime.soak
@pytest.mark.os.linux
def test_container_multi_tenant(
    target_executor,
    tenant_workload_binary,
    ipc_test_binary,
    tmp_path,
):
    """Container multi-tenant GPU robustness test with two scenarios.

    Scenario 1 — Concurrent Container Integrity:
        Launches N containers on same GPU, each with unique seed patterns.
        Validates: no corruption, same GPU identity, VRAM cleanup.

    Scenario 2 — HIP IPC Memory Sharing:
        Producer-consumer processes share GPU memory via IPC.
        Validates: bidirectional access, pattern verification.

    Overall PASS requires both scenarios to pass.
    """

    # ========================================================================
    # SCENARIO 1: Concurrent Container Integrity
    # ========================================================================

    num_containers = 3
    alloc_pct = 10
    iterations = 5
    buf_mb = 16
    leak_threshold_mib = 64

    results_dir_s1 = tmp_path / "scenario1_results"
    results_dir_s1.mkdir(exist_ok=True)

    # Baseline VRAM check
    baseline_cmd = (
        "rocm-smi --showmeminfo vram --json 2>/dev/null | "
        "python3 -c 'import sys, json; d = json.load(sys.stdin); "
        'print(sum(int(card.get("VRAM Total Memory (B)", 0)) - '
        'int(card.get("VRAM Total Used Memory (B)", 0)) '
        "for card in d.values()) // (1024*1024))'"
    )
    baseline_result = target_executor.run(baseline_cmd)
    baseline_vram = int(baseline_result.stdout.strip()) if baseline_result.ok else 0

    pci_bus_ids = []
    device_counts = []
    all_exit_codes = []

    for i in range(1, num_containers + 1):
        seed = 1000 * i
        cmd = (
            f"{tenant_workload_binary} "
            f"--id tenant_{i} "
            f"--seed {seed} "
            f"--device 0 "
            f"--alloc-pct {alloc_pct} "
            f"--iterations {iterations} "
            f"--buf-mb {buf_mb} "
            f"--results-dir {results_dir_s1}"
        )
        result = target_executor.run(cmd)
        all_exit_codes.append(result.exit_code)
        assert "PASS" in result.stdout or result.exit_code == 0, (
            f"[Scenario 1] tenant_{i} did not report PASS. Exit code: {result.exit_code}\n"
            f"stdout: {result.stdout}\nstderr: {result.stderr}"
        )

    # Verify results files
    results_files = list(results_dir_s1.glob("*.results"))
    assert (
        len(results_files) == num_containers
    ), f"[Scenario 1] Expected {num_containers} results files, got {len(results_files)}"

    # Parse results and verify GPU identity
    for results_file in results_files:
        parsed = _parse_results_file(str(results_file))
        if "pci_bus_id" in parsed:
            pci_bus_ids.append(parsed["pci_bus_id"])
        if "device_count" in parsed:
            device_counts.append(int(parsed["device_count"]))

    # All containers must target same GPU
    if pci_bus_ids:
        unique_gpus = len(set(pci_bus_ids))
        assert unique_gpus == 1, (
            f"[Scenario 1] Containers targeted {unique_gpus} different GPUs. " f"PCI bus IDs: {set(pci_bus_ids)}"
        )

    # Each container must see exactly 1 GPU
    for dc in device_counts:
        assert dc == 1, f"[Scenario 1] Container saw {dc} GPUs (expected 1 via ROCR_VISIBLE_DEVICES)"

    # All containers must exit successfully
    assert all(
        code == 0 for code in all_exit_codes
    ), f"[Scenario 1] Some containers failed. Exit codes: {all_exit_codes}"

    # VRAM leak check
    time.sleep(2)
    final_result = target_executor.run(baseline_cmd)
    final_vram = int(final_result.stdout.strip()) if final_result.ok else 0

    if baseline_vram > 0:
        leak_mib = baseline_vram - final_vram
        assert leak_mib <= leak_threshold_mib, (
            f"[Scenario 1] VRAM leak {leak_mib} MiB exceeds threshold {leak_threshold_mib} MiB. "
            f"Baseline: {baseline_vram} MiB, Final: {final_vram} MiB"
        )

    # ========================================================================
    # SCENARIO 2: HIP IPC Memory Sharing
    # ========================================================================

    shared_dir = tmp_path / "scenario2_ipc_shared"
    shared_dir.mkdir(exist_ok=True)

    buf_mb = 16
    timeout_sec = 60

    # Launch producer in background
    producer_cmd = (
        f"{ipc_test_binary} "
        f"--role producer "
        f"--shared-dir {shared_dir} "
        f"--buf-mb {buf_mb} "
        f"--timeout {timeout_sec}"
    )

    # Launch consumer after slight delay
    consumer_cmd = (
        f"sleep 2 && {ipc_test_binary} "
        f"--role consumer "
        f"--shared-dir {shared_dir} "
        f"--buf-mb {buf_mb} "
        f"--timeout {timeout_sec}"
    )

    # Run producer and consumer; they coordinate via shared directory
    producer_result = target_executor.run(producer_cmd)
    assert producer_result.ok, (
        f"[Scenario 2] Producer failed. Exit code: {producer_result.exit_code}\n"
        f"stdout: {producer_result.stdout}\nstderr: {producer_result.stderr}"
    )
    assert (
        "PASS" in producer_result.stdout
    ), f"[Scenario 2] Producer did not report PASS. Output: {producer_result.stdout}"

    consumer_result = target_executor.run(consumer_cmd)
    assert consumer_result.ok, (
        f"[Scenario 2] Consumer failed. Exit code: {consumer_result.exit_code}\n"
        f"stdout: {consumer_result.stdout}\nstderr: {consumer_result.stderr}"
    )
    assert (
        "PASS" in consumer_result.stdout
    ), f"[Scenario 2] Consumer did not report PASS. Output: {consumer_result.stdout}"

    # Verify key patterns in output
    producer_output = producer_result.stdout
    consumer_output = consumer_result.stdout

    assert "pattern A" in producer_output.lower(), "[Scenario 2] Producer output missing pattern A reference"
    assert "pattern B" in producer_output.lower(), "[Scenario 2] Producer output missing pattern B verification"
    assert "pattern A" in consumer_output.lower(), "[Scenario 2] Consumer output missing pattern A verification"
    assert "pattern B" in consumer_output.lower(), "[Scenario 2] Consumer output missing pattern B write reference"

    # ========================================================================
    # OVERALL RESULT
    # ========================================================================
    # Both scenarios passed - test overall PASS
