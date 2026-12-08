# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Container multi-tenant GPU robustness test.

Validates:
    1. N Docker containers sharing one GPU each exit 0 with no memory corruption
       (Scenario 1 — Concurrent Container Integrity).
    2. All containers report the same PCI bus ID and each sees exactly 1 GPU device.
    3. VRAM returns within 64 MiB of baseline after all containers exit.
    4. HIP IPC producer-consumer round-trip inside a single container exits 0
       (Scenario 2 — HIP IPC Memory Sharing).

Markers auto-injected by CATEGORY_PROFILES: none (tests/e2e/robustness has no profile).

Explicit markers:
    hw.gpu, ci.nightly, layer.runtime, runtime.soak, os.linux
"""

from pathlib import PurePosixPath
import re
import shlex

import pytest

_VRAM_FREE_RE = re.compile(r"^\d+$")

_NUM_CONTAINERS = 3
_ALLOC_PCT = 10
_ITERATIONS = 5
_BUF_MB = 16
_LEAK_THRESHOLD_MIB = 64
_IPC_BUF_MB = 16
_IPC_TIMEOUT = 60

_DOCKER_COMMON = (
    "--device=/dev/kfd "
    "--device=/dev/dri "
    "--group-add video "
    "--security-opt seccomp=unconfined "
    "--ipc=host "
    "-e ROCR_VISIBLE_DEVICES=0"
)


def _get_free_vram_mib(target_executor, amd_smi_binary: str | None) -> int | None:
    """Return free VRAM in MiB using amd-smi, or None if unavailable."""
    if not amd_smi_binary:
        return None
    smi_q = shlex.quote(amd_smi_binary)
    result = target_executor.run(
        f"{smi_q} metric --gpu 0 --mem-usage --json 2>/dev/null | "
        'python3 -c "'
        "import sys, json; d = json.load(sys.stdin); "
        "gpus = d.get('gpu_data', [d]) if isinstance(d, dict) else d; "
        "g = gpus[0]; mu = g.get('mem_usage'); "
        "print(int(mu['total_vram']['value']) - int(mu['used_vram']['value'])) if mu else print('')"
        '"',
        timeout=30,
    )
    if result.ok and result.stdout.strip() and _VRAM_FREE_RE.match(result.stdout.strip()):
        return int(result.stdout.strip())
    return None


def _get_host_bdf(target_executor, amd_smi_binary: str | None) -> str | None:
    """Return host PCI bus ID for GPU 0 using amd-smi, or None if unavailable."""
    if not amd_smi_binary:
        return None
    smi_q = shlex.quote(amd_smi_binary)
    result = target_executor.run(
        f"{smi_q} static --gpu 0 --bus 2>/dev/null | "
        "grep -ioP '[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\\.[0-9a-f]' | head -1",
        timeout=30,
    )
    if result.ok and result.stdout.strip():
        return result.stdout.strip()
    return None


def _launch_tenant_containers(target_executor, image_q: str, shared_dir: PurePosixPath) -> list[str]:
    """Launch all tenant containers detached; return list of container IDs."""
    container_ids: list[str] = []
    shared_dir_q = shlex.quote(str(shared_dir))
    for i in range(1, _NUM_CONTAINERS + 1):
        seed = 1000 * i
        run_cmd = (
            f"docker run -d {_DOCKER_COMMON} "
            f"-v {shared_dir_q}:/results "
            f"{image_q} "
            f"--id tenant_{i} "
            f"--seed {seed} "
            f"--device 0 "
            f"--alloc-pct {_ALLOC_PCT} "
            f"--iterations {_ITERATIONS} "
            f"--buf-mb {_BUF_MB} "
            f"--results-dir /results"
        )
        launch = target_executor.run(run_cmd, timeout=30)
        assert launch.ok, (
            f"[Scenario 1] docker run -d for tenant_{i} failed " f"(exit={launch.exit_code}):\n{launch.stderr[:500]}"
        )
        cid = launch.stdout.strip()
        assert cid, f"[Scenario 1] docker run -d returned empty container ID for tenant_{i}"
        container_ids.append(cid)
    return container_ids


def _wait_containers_and_check(target_executor, container_ids: list[str]) -> None:
    """Wait for all containers and assert they all exited 0."""
    exit_failures: list[str] = []
    for i, cid in enumerate(container_ids, start=1):
        cid_q = shlex.quote(cid)
        wait_result = target_executor.run(f"docker wait {cid_q}", timeout=600)
        exit_code_str = wait_result.stdout.strip() if wait_result.ok else "999"
        logs_result = target_executor.run(f"docker logs {cid_q} 2>&1", timeout=30)
        logs_snippet = (logs_result.stdout or "")[:1000]
        if exit_code_str != "0":
            exit_failures.append(f"tenant_{i} ({cid[:12]}): exit={exit_code_str}\nlogs: {logs_snippet}")
    assert not exit_failures, "[Scenario 1] One or more containers failed:\n" + "\n".join(exit_failures)


def _verify_results_files(target_executor, shared_dir: PurePosixPath, host_bdf: str | None) -> None:
    """Read results files from shared dir and assert GPU identity constraints."""
    pci_bus_ids: list[str] = []
    device_counts: list[tuple[int, str]] = []

    for i in range(1, _NUM_CONTAINERS + 1):
        results_path = shared_dir / f"tenant_{i}.results"
        cat_result = target_executor.run(f"cat {shlex.quote(str(results_path))}", timeout=15)
        if not cat_result.ok:
            pytest.fail(
                f"[Scenario 1] Could not read results file for tenant_{i}: "
                f"{results_path}\nstderr: {cat_result.stderr[:300]}"
            )
        for line in cat_result.stdout.splitlines():
            if line.startswith("pci_bus_id="):
                pci_bus_ids.append(line.split("=", 1)[1].strip())
            elif line.startswith("device_count="):
                try:
                    dc = int(line.split("=", 1)[1].strip())
                    device_counts.append((dc, f"tenant_{i}"))
                except ValueError:
                    pass

    assert (
        len(pci_bus_ids) == _NUM_CONTAINERS
    ), f"[Scenario 1] Expected {_NUM_CONTAINERS} pci_bus_id entries, got {len(pci_bus_ids)}"

    unique_bdfs = set(pci_bus_ids)
    assert len(unique_bdfs) == 1, f"[Scenario 1] Containers targeted {len(unique_bdfs)} different GPUs: {unique_bdfs}"
    container_bdf = pci_bus_ids[0]

    if host_bdf:
        assert (
            host_bdf.lower() == container_bdf.lower()
        ), f"[Scenario 1] Host BDF ({host_bdf}) != container BDF ({container_bdf})"

    for dc, tenant_id in device_counts:
        assert dc == 1, f"[Scenario 1] {tenant_id} saw {dc} GPUs (expected 1 via ROCR_VISIBLE_DEVICES)"


def _run_scenario_1(target_executor, image_q: str, amd_smi_binary: str | None) -> None:
    """Run Scenario 1: concurrent container integrity check."""
    baseline_vram = _get_free_vram_mib(target_executor, amd_smi_binary)
    host_bdf = _get_host_bdf(target_executor, amd_smi_binary)

    mktemp_result = target_executor.run("mktemp -d", timeout=15)
    assert mktemp_result.ok, (
        f"[Scenario 1] mktemp -d failed (exit={mktemp_result.exit_code}):\n" f"{mktemp_result.stderr[:500]}"
    )
    shared_dir_value = mktemp_result.stdout.strip()
    assert shared_dir_value, "[Scenario 1] mktemp -d returned an empty path"
    shared_dir = PurePosixPath(shared_dir_value)
    shared_dir_q = shlex.quote(str(shared_dir))
    container_ids: list[str] = []

    try:
        container_ids = _launch_tenant_containers(target_executor, image_q, shared_dir)
        _wait_containers_and_check(target_executor, container_ids)
        _verify_results_files(target_executor, shared_dir, host_bdf)

        if baseline_vram is not None:
            final_vram = _get_free_vram_mib(target_executor, amd_smi_binary)
            if final_vram is not None:
                leak_mib = baseline_vram - final_vram
                assert leak_mib <= _LEAK_THRESHOLD_MIB, (
                    f"[Scenario 1] VRAM leak {leak_mib} MiB exceeds threshold "
                    f"{_LEAK_THRESHOLD_MIB} MiB "
                    f"(baseline={baseline_vram} MiB, final={final_vram} MiB)"
                )
    finally:
        for cid in container_ids:
            target_executor.run(f"docker rm -f {shlex.quote(cid)}", timeout=30)
        target_executor.run(f"rm -rf {shared_dir_q}", timeout=30)


def _run_scenario_2(target_executor, image_q: str) -> None:
    """Run Scenario 2: HIP IPC memory sharing inside a single container."""
    ipc_shell_cmd = (
        "/usr/local/bin/hip_ipc_test --role producer --shared-dir /shared "
        f"--buf-mb {_IPC_BUF_MB} --timeout {_IPC_TIMEOUT} & "
        "PID_A=$!; "
        "sleep 2; "
        "/usr/local/bin/hip_ipc_test --role consumer --shared-dir /shared "
        f"--buf-mb {_IPC_BUF_MB} --timeout {_IPC_TIMEOUT}; "
        "EXIT_B=$?; "
        "wait $PID_A; "
        "EXIT_A=$?; "
        "if [ $EXIT_A -eq 0 ] && [ $EXIT_B -eq 0 ]; then exit 0; else exit 1; fi"
    )

    ipc_run_cmd = (
        f"docker run --rm {_DOCKER_COMMON} " f"--entrypoint bash " f"{image_q} -c {shlex.quote(ipc_shell_cmd)}"
    )

    ipc_result = target_executor.run(ipc_run_cmd, timeout=_IPC_TIMEOUT + 60)
    assert ipc_result.ok, (
        f"[Scenario 2] HIP IPC container failed (exit={ipc_result.exit_code}):\n"
        f"stdout: {ipc_result.stdout[:2000]}\nstderr: {ipc_result.stderr[:500]}"
    )

    combined_output = ipc_result.stdout + ipc_result.stderr
    assert "PASS" in combined_output, (
        f"[Scenario 2] Neither producer nor consumer reported PASS.\n"
        f"stdout: {ipc_result.stdout[:2000]}\nstderr: {ipc_result.stderr[:500]}"
    )


@pytest.mark.hw.gpu
@pytest.mark.ci.nightly
@pytest.mark.layer.runtime
@pytest.mark.runtime.soak
@pytest.mark.os.linux
def test_container_multi_tenant(
    target_executor,
    docker_image: str,
    amd_smi_binary,
):
    """Container multi-tenant GPU robustness test: concurrent integrity + HIP IPC sharing.

    Scenario 1 runs N containers in parallel on one GPU and validates data integrity,
    GPU identity, and VRAM cleanup. Scenario 2 validates HIP IPC memory sharing inside
    one container. Both scenarios must pass for the test to succeed.
    """
    image_q = shlex.quote(docker_image)
    _run_scenario_1(target_executor, image_q, amd_smi_binary)
    _run_scenario_2(target_executor, image_q)
