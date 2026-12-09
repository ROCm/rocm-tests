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

The hardware, CI, layer, scenario, and OS markers are injected by the robustness
category profile; runtime.soak is declared explicitly because duration is test-specific.
"""

import json
import logging
from pathlib import Path, PurePosixPath
import re
import shlex
import uuid

import pytest

from framework.executors import ContainerExecutor

logger = logging.getLogger(__name__)

_PCI_BUS_ID_RE = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]", re.IGNORECASE)
_HIP_GPU_INFO_SCRIPT = Path(__file__).resolve().parent / "src" / "hip_gpu_info.py"

_NUM_CONTAINERS = 3
_ALLOC_PCT = 10
_ITERATIONS = 5
_BUF_MB = 16
_LEAK_THRESHOLD_MIB = 64
_IPC_BUF_MB = 16
_IPC_TIMEOUT = 60

_EXTRA_CONTAINER_FLAGS = "--security-opt seccomp=unconfined"


def _container_flags(image: str) -> tuple[str, str]:
    """Return the runtime and standard GPU flags for nested tenant containers."""
    executor: ContainerExecutor = ContainerExecutor(
        image=image,
        gpu_indices=[0],
        ipc="host",
        extra_run_flags=_EXTRA_CONTAINER_FLAGS,
    )
    return executor.runtime, " ".join(executor._common_run_flags())


def _get_host_gpu_info(target_executor) -> tuple[str, str, int]:
    """Return target GPU visibility, its HIP-visible BDF, and free VRAM in MiB."""
    visibility_result = target_executor.run('printf "%s" "${ROCR_VISIBLE_DEVICES-unset}"', timeout=15)
    visible_devices = (visibility_result.stdout or "").strip()
    if not visibility_result.ok or not visible_devices or visible_devices == "unset":
        pytest.fail(
            "Could not read ROCR_VISIBLE_DEVICES from target_executor; "
            "cannot pin the nested containers to the allocated GPU."
        )
    logger.info("Executor GPU visibility: ROCR_VISIBLE_DEVICES=%s", visible_devices)

    result = target_executor.run(f"python3 {shlex.quote(str(_HIP_GPU_INFO_SCRIPT))}", timeout=30)
    if not result.ok:
        logger.warning(
            "HIP host-GPU probe failed: exit=%s stdout=%s stderr=%s",
            result.exit_code,
            (result.stdout or "")[:1000].strip(),
            (result.stderr or "")[:1000].strip(),
        )
        pytest.skip("Cannot verify the allocated GPU BDF and VRAM through HIP")

    try:
        info = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        pytest.skip(f"Cannot verify the allocated GPU: invalid HIP probe output: {exc}")

    if not isinstance(info, dict):
        pytest.skip(f"Cannot verify the allocated GPU: unexpected HIP probe output {info!r}")

    bdf = info.get("bdf")
    if not isinstance(bdf, str) or not _PCI_BUS_ID_RE.fullmatch(bdf):
        pytest.skip(f"Cannot verify the allocated GPU: HIP probe returned invalid BDF {bdf!r}")

    try:
        free_vram_mib = int(info["free_bytes"]) // (1024 * 1024)
    except (TypeError, ValueError):
        pytest.skip(f"Cannot verify VRAM usage: HIP probe returned invalid free_bytes {info.get('free_bytes')!r}")

    logger.info("HIP-visible host GPU: bdf=%s free_vram_mib=%s", bdf, free_vram_mib)
    return visible_devices, bdf, free_vram_mib


def _launch_tenant_containers(
    target_executor,
    runtime: str,
    container_flags: str,
    image_q: str,
    shared_dir: PurePosixPath,
    container_prefix: str,
    container_names: list[str],
) -> None:
    """Launch all tenant containers detached under unique names."""
    shared_dir_q = shlex.quote(str(shared_dir))
    for i in range(1, _NUM_CONTAINERS + 1):
        seed = 1000 * i
        container_name = f"{container_prefix}_tenant_{i}"
        container_names.append(container_name)
        run_cmd = (
            f"{runtime} run -d --name {shlex.quote(container_name)} {container_flags} "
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
        logger.info("Launching %s", container_name)
        assert launch.ok, (
            f"[Scenario 1] {runtime} run -d for {container_name} failed "
            f"(exit={launch.exit_code}):\n{launch.stderr[:500]}"
        )


def _wait_containers_and_check(target_executor, runtime: str, container_prefix: str) -> None:
    """Wait for all containers and assert they all exited 0."""
    exit_failures: list[str] = []
    for i in range(1, _NUM_CONTAINERS + 1):
        container_name = f"{container_prefix}_tenant_{i}"
        name_q = shlex.quote(container_name)
        wait_result = target_executor.run(f"{runtime} wait {name_q}", timeout=600)
        exit_code_str = wait_result.stdout.strip() if wait_result.ok else "999"
        logs_result = target_executor.run(f"{runtime} logs {name_q} 2>&1", timeout=30)
        logs_snippet = (logs_result.stdout or "")[:1000]
        logger.info(
            "%s exit=%s logs=%s",
            container_name,
            exit_code_str,
            (logs_result.stdout or logs_result.stderr or "")[:4000].strip(),
        )
        if exit_code_str != "0":
            exit_failures.append(f"{container_name}: exit={exit_code_str}\nlogs: {logs_snippet}")
    assert not exit_failures, "[Scenario 1] One or more containers failed:\n" + "\n".join(exit_failures)


def _verify_results_files(target_executor, shared_dir: PurePosixPath, host_bdf: str) -> None:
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
                except ValueError as exc:
                    pytest.fail(f"[Scenario 1] Invalid device_count for tenant_{i}: {exc}")

    logger.info(
        "GPU identity comparison: host_bdf=%s tenant_bdfs=%s visible_device_counts=%s",
        host_bdf or "<unavailable>",
        pci_bus_ids,
        device_counts,
    )
    assert (
        len(pci_bus_ids) == _NUM_CONTAINERS
    ), f"[Scenario 1] Expected {_NUM_CONTAINERS} pci_bus_id entries, got {len(pci_bus_ids)}"
    assert (
        len(device_counts) == _NUM_CONTAINERS
    ), f"[Scenario 1] Expected {_NUM_CONTAINERS} device_count entries, got {len(device_counts)}"

    invalid_bdfs = [bdf for bdf in pci_bus_ids if not _PCI_BUS_ID_RE.fullmatch(bdf)]
    assert not invalid_bdfs, f"[Scenario 1] Invalid PCI bus ID(s) reported: {invalid_bdfs}"

    unique_bdfs = set(pci_bus_ids)
    assert len(unique_bdfs) == 1, f"[Scenario 1] Containers targeted {len(unique_bdfs)} different GPUs: {unique_bdfs}"
    container_bdf = pci_bus_ids[0]

    assert (
        host_bdf.lower() == container_bdf.lower()
    ), f"[Scenario 1] Host BDF ({host_bdf}) != container BDF ({container_bdf})"

    for dc, tenant_id in device_counts:
        assert dc == 1, f"[Scenario 1] {tenant_id} saw {dc} GPUs (expected 1 via ROCR_VISIBLE_DEVICES)"


def _run_scenario_1(target_executor, image: str, container_prefix: str) -> None:
    """Run Scenario 1: concurrent container integrity check."""
    visible_devices, host_bdf, baseline_vram = _get_host_gpu_info(target_executor)
    runtime, container_flags = _container_flags(image)

    mktemp_result = target_executor.run("mktemp -d", timeout=15)
    assert mktemp_result.ok, (
        f"[Scenario 1] mktemp -d failed (exit={mktemp_result.exit_code}):\n" f"{mktemp_result.stderr[:500]}"
    )
    shared_dir_value = mktemp_result.stdout.strip()
    assert shared_dir_value, "[Scenario 1] mktemp -d returned an empty path"
    shared_dir = PurePosixPath(shared_dir_value)
    shared_dir_q = shlex.quote(str(shared_dir))
    container_names: list[str] = []

    try:
        _launch_tenant_containers(
            target_executor,
            runtime,
            container_flags,
            shlex.quote(image),
            shared_dir,
            container_prefix,
            container_names,
        )
        _wait_containers_and_check(target_executor, runtime, container_prefix)
        _verify_results_files(target_executor, shared_dir, host_bdf)

        final_visible_devices, final_bdf, final_vram = _get_host_gpu_info(target_executor)
        assert (
            final_visible_devices == visible_devices
        ), f"Target GPU visibility changed during the test: {visible_devices} -> {final_visible_devices}"
        assert host_bdf.lower() == final_bdf.lower(), f"Target GPU changed during the test: {host_bdf} -> {final_bdf}"
        vram_delta_mib = abs(baseline_vram - final_vram)
        assert vram_delta_mib <= _LEAK_THRESHOLD_MIB, (
            f"[Scenario 1] VRAM differs from baseline by {vram_delta_mib} MiB "
            f"(threshold {_LEAK_THRESHOLD_MIB} MiB; "
            f"baseline={baseline_vram} MiB, final={final_vram} MiB)"
        )
    finally:
        for container_name in container_names:
            cleanup = target_executor.run(f"{runtime} rm -f {shlex.quote(container_name)}", timeout=30)
            if not cleanup.ok:
                logger.warning("Failed to remove tenant container %s: %s", container_name, cleanup.stderr[:500])
        target_executor.run(f"rm -rf {shared_dir_q}", timeout=30)


def _run_scenario_2(target_executor, image: str, container_prefix: str) -> None:
    """Run Scenario 2: HIP IPC memory sharing inside a single container."""
    runtime, container_flags = _container_flags(image)
    container_name = f"{container_prefix}_ipc"
    ipc_shell_cmd = (
        "mkdir -p /shared || exit 1; "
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
        f"{runtime} run --name {shlex.quote(container_name)} {container_flags} "
        f"--entrypoint bash {shlex.quote(image)} -c {shlex.quote(ipc_shell_cmd)}"
    )
    try:
        ipc_result = target_executor.run(ipc_run_cmd, timeout=_IPC_TIMEOUT + 60)
        assert ipc_result.ok, (
            f"[Scenario 2] HIP IPC container failed (exit={ipc_result.exit_code}):\n"
            f"stdout: {ipc_result.stdout[:2000]}\nstderr: {ipc_result.stderr[:500]}"
        )

        combined_output = ipc_result.stdout + ipc_result.stderr
        assert "[producer] PASS:" in combined_output, (
            f"[Scenario 2] Producer did not report PASS.\n"
            f"stdout: {ipc_result.stdout[:2000]}\nstderr: {ipc_result.stderr[:500]}"
        )
        assert "[consumer] PASS:" in combined_output, (
            f"[Scenario 2] Consumer did not report PASS.\n"
            f"stdout: {ipc_result.stdout[:2000]}\nstderr: {ipc_result.stderr[:500]}"
        )
    finally:
        cleanup = target_executor.run(f"{runtime} rm -f {shlex.quote(container_name)}", timeout=30)
        if not cleanup.ok:
            logger.warning("Failed to remove IPC container %s: %s", container_name, cleanup.stderr[:500])


@pytest.mark.runtime.soak  # type: ignore[attr-defined]
def test_container_multi_tenant(
    target_executor,
    docker_image: str,
):
    """Container multi-tenant GPU robustness test: concurrent integrity + HIP IPC sharing.

    Scenario 1 runs N containers in parallel on one GPU and validates data integrity,
    GPU identity, and VRAM cleanup. Scenario 2 validates HIP IPC memory sharing inside
    one container. Both scenarios must pass for the test to succeed.
    """
    container_prefix = f"rocmtest_{uuid.uuid4().hex[:12]}"
    _run_scenario_1(target_executor, docker_image, container_prefix)
    _run_scenario_2(target_executor, docker_image, container_prefix)
