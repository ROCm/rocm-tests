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

from framework.executors import SshExecutor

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

_DOCKER_COMMON = "--device=/dev/kfd " "--device=/dev/dri " "--group-add video " "--security-opt seccomp=unconfined"


def _gpu_device_gids(target_executor) -> list[int]:
    """Return numeric groups owning the target's AMD GPU device nodes."""
    result = target_executor.run(
        "groups=$(stat -c '%g' /dev/kfd /dev/dri/card* /dev/dri/renderD*) || exit $?; "
        "printf '%s\\n' \"$groups\" | sort -nu",
        timeout=15,
    )
    if not result.ok:
        pytest.fail(
            "Could not determine GPU device group IDs for nested containers: "
            f"exit={result.exit_code}, stderr={result.stderr[:500]}"
        )
    try:
        gids = sorted({int(line.strip()) for line in result.stdout.splitlines() if line.strip()})
    except ValueError as exc:
        pytest.fail(f"GPU device group probe returned an invalid GID: {exc}")
    if not gids:
        pytest.fail("GPU device group probe returned no GIDs")
    logger.info("GPU device GIDs for nested containers: %s", gids)
    return gids


def _docker_common(
    visible_devices: str,
    device_gids: list[int],
    *,
    match_host_user: bool = False,
) -> str:
    """Return Docker GPU flags and, when needed, the target user's UID/GID."""
    flags = [_DOCKER_COMMON]
    flags.extend(f"--group-add={gid}" for gid in device_gids)
    if match_host_user:
        flags.append('--user="$(id -u):$(id -g)"')
    flags.append(f"-e ROCR_VISIBLE_DEVICES={shlex.quote(visible_devices)}")
    return " ".join(flags)


def _stage_gpu_info_script(target_executor) -> str:
    """Make the HIP probe script available on the executor host."""
    executor = next(iter(target_executor))
    if isinstance(executor, SshExecutor):
        remote_src = executor.upload_tree(str(_HIP_GPU_INFO_SCRIPT.parent))
        return str(PurePosixPath(remote_src) / _HIP_GPU_INFO_SCRIPT.name)
    return str(_HIP_GPU_INFO_SCRIPT)


def _get_host_gpu_info(target_executor, gpu_info_script: str) -> tuple[str, str, int]:
    """Return target GPU visibility, its HIP-visible BDF, and free VRAM in MiB."""
    visibility_result = target_executor.run('printf "%s" "${ROCR_VISIBLE_DEVICES-unset}"', timeout=15)
    visible_devices = (visibility_result.stdout or "").strip()
    if not visibility_result.ok or not visible_devices or visible_devices == "unset":
        pytest.fail(
            "Could not read ROCR_VISIBLE_DEVICES from target_executor; "
            "cannot pin the nested containers to the allocated GPU."
        )
    logger.info("Executor GPU visibility: ROCR_VISIBLE_DEVICES=%s", visible_devices)

    result = target_executor.run(f"python3 {shlex.quote(gpu_info_script)}", timeout=30)
    if not result.ok:
        logger.warning(
            "HIP host-GPU probe failed: exit=%s stdout=%s stderr=%s",
            result.exit_code,
            (result.stdout or "")[:1000].strip(),
            (result.stderr or "")[:1000].strip(),
        )
        pytest.fail(
            "HIP GPU probe failed; a hw.gpu test requires a working HIP runtime: "
            f"exit={result.exit_code}, stderr={(result.stderr or '')[:1000]}"
        )

    try:
        info = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        pytest.fail(f"HIP GPU probe returned invalid JSON: {exc}")

    if not isinstance(info, dict):
        pytest.fail(f"HIP GPU probe returned unexpected output: {info!r}")

    bdf = info.get("bdf")
    if not isinstance(bdf, str) or not _PCI_BUS_ID_RE.fullmatch(bdf):
        pytest.fail(f"HIP GPU probe returned invalid BDF {bdf!r}")

    try:
        free_vram_mib = int(info["free_bytes"]) // (1024 * 1024)
    except (KeyError, TypeError, ValueError):
        pytest.fail(f"HIP GPU probe returned invalid free_bytes {info.get('free_bytes')!r}")

    logger.info("HIP-visible host GPU: bdf=%s free_vram_mib=%s", bdf, free_vram_mib)
    return visible_devices, bdf, free_vram_mib


def _launch_tenant_containers(
    target_executor,
    image_q: str,
    shared_dir: PurePosixPath,
    visible_devices: str,
    device_gids: list[int],
) -> list[str]:
    """Launch all tenant containers detached; return list of container IDs."""
    container_ids: list[str] = []
    shared_dir_q = shlex.quote(str(shared_dir))
    docker_common = _docker_common(visible_devices, device_gids, match_host_user=True)
    for i in range(1, _NUM_CONTAINERS + 1):
        seed = 1000 * i
        run_cmd = (
            f"docker run -d {docker_common} "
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
        logger.info("Launching tenant_%d with ROCR_VISIBLE_DEVICES=%s", i, visible_devices)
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
        logger.info(
            "tenant_%d container=%s exit=%s logs=%s",
            i,
            cid[:12],
            exit_code_str,
            (logs_result.stdout or logs_result.stderr or "")[:4000].strip(),
        )
        if exit_code_str != "0":
            exit_failures.append(f"tenant_{i} ({cid[:12]}): exit={exit_code_str}\nlogs: {logs_snippet}")
    assert not exit_failures, "[Scenario 1] One or more containers failed:\n" + "\n".join(exit_failures)


def _remove_tenant_containers(target_executor, container_ids: list[str]) -> list[str]:
    """Remove tenant containers and retain IDs whose cleanup failed for a final retry."""
    remaining: list[str] = []
    for cid in container_ids:
        result = target_executor.run(f"docker rm -f {shlex.quote(cid)}", timeout=30)
        if not result.ok:
            logger.warning("Could not remove tenant container %s: %s", cid, result.stderr[:500])
            remaining.append(cid)
    container_ids[:] = remaining
    return remaining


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


def _run_scenario_1(target_executor, image_q: str) -> str:
    """Run Scenario 1: concurrent container integrity check."""
    gpu_info_script = _stage_gpu_info_script(target_executor)
    visible_devices, host_bdf, baseline_vram = _get_host_gpu_info(target_executor, gpu_info_script)
    device_gids = _gpu_device_gids(target_executor)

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
        container_ids = _launch_tenant_containers(target_executor, image_q, shared_dir, visible_devices, device_gids)
        _wait_containers_and_check(target_executor, container_ids)
        _verify_results_files(target_executor, shared_dir, host_bdf)

        remaining_containers = _remove_tenant_containers(target_executor, container_ids)
        assert (
            not remaining_containers
        ), "[Scenario 1] Could not remove stopped containers before the VRAM leak check: " + ", ".join(
            remaining_containers
        )

        final_visible_devices, final_bdf, final_vram = _get_host_gpu_info(target_executor, gpu_info_script)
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
        _remove_tenant_containers(target_executor, container_ids)
        target_executor.run(f"rm -rf {shared_dir_q}", timeout=30)
    return visible_devices


def _run_scenario_2(target_executor, image_q: str, visible_devices: str) -> None:
    """Run Scenario 2: HIP IPC memory sharing inside a single container."""
    device_gids = _gpu_device_gids(target_executor)
    shared_dir = "/tmp/hip-ipc-shared"
    ipc_shell_cmd = (
        f"mkdir -p {shared_dir} || exit 1; "
        f"/usr/local/bin/hip_ipc_test --role producer --shared-dir {shared_dir} "
        f"--buf-mb {_IPC_BUF_MB} --timeout {_IPC_TIMEOUT} & "
        "PID_A=$!; "
        "sleep 2; "
        f"/usr/local/bin/hip_ipc_test --role consumer --shared-dir {shared_dir} "
        f"--buf-mb {_IPC_BUF_MB} --timeout {_IPC_TIMEOUT}; "
        "EXIT_B=$?; "
        "wait $PID_A; "
        "EXIT_A=$?; "
        "if [ $EXIT_A -eq 0 ] && [ $EXIT_B -eq 0 ]; then exit 0; else exit 1; fi"
    )

    docker_common = f"{_docker_common(visible_devices, device_gids)} --ipc=host"
    container_name = f"rocmtest_hip_ipc_{uuid.uuid4().hex[:12]}"
    container_name_q = shlex.quote(container_name)
    ipc_run_cmd = (
        f"docker run --name {container_name_q} {docker_common} "
        f"--entrypoint bash {image_q} -c {shlex.quote(ipc_shell_cmd)}"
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
        target_executor.run(f"docker rm -f {container_name_q}", timeout=30)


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
    image_q = shlex.quote(docker_image)
    visible_devices = _run_scenario_1(target_executor, image_q)
    _run_scenario_2(target_executor, image_q, visible_devices)
