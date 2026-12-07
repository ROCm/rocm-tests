"""
test_dmabuf_pin_probe_admitted.py — DMA-BUF pin accounting across RDMA and peer GPUs.

RDMA sub-cases (``test_dmabuf_pin_probe_admitted``):

    rdma_pin_all                 — RDMA register full working set, probe admitted
    rdma_offset                  — RDMA register 2 MiB subranges, probe admitted
    rdma_churn                   — RDMA register/release cycles, probe admitted

Cross-GPU sub-cases (``test_dmabuf_cross_gpu_pin_probe_admitted``):

    cross_gpu_replicate_count    — peer-GPU pin_dmabuf imports do not multi-charge
    cross_gpu_probe_admitted     — after peer pin, 4 MiB probe still admitted

Confirmed fake_oom / pin_leak / refused probe fails the matching sub-case.

Skip and fail rules:
    RDMA skips only when /sys/class/infiniband has no device. A missing
    libibverbs.so.1 fails the sub-case.
    Cross-GPU fails when passwordless sudo or /lib/modules/$(uname -r)/build is missing.

Cross-GPU sub-cases are marked gpu_state.mutating. They insert pin_dmabuf.ko, an
unsigned out-of-tree kernel module that taints the kernel until reboot and needs
module signature enforcement off. Run them only on a dedicated host with
--gpu-state-mutations=allow and passwordless sudo. The module is built on the
build host and must load on that same host, so use a single-node pool.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/dmabuf/:
    hw.multi_gpu, layer.driver, ci.weekly, e2e.stack, os.linux

Explicit markers:
    runtime.fast, gpu_count(2)
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import pathlib
import shlex

import pytest

from framework.executors.cpu_executor import CpuExecutor

logger = logging.getLogger(__name__)

_SRC_DIR = pathlib.Path(__file__).parent / "src"
_RDMA_SCRIPT = _SRC_DIR / "dmabuf_pinned_vram.py"
_MODULE_KO = "pin_dmabuf_kmod/pin_dmabuf.ko"

_COMMON_ARGS = "--target-gib 0 --chunk-mib 800 --probe-mib 1024 --device 0"

_PIN_GB = 50
_REPLICATE_GB = 2

# (id, args, timeout_s, check_unpin)
_RDMA_SUBTESTS = (
    (
        "rdma_pin_all",
        f"{_COMMON_ARGS} --pattern pin-all --foreign-probe",
        1800,
        False,
    ),
    (
        "rdma_offset",
        f"{_COMMON_ARGS} --pattern offset --foreign-probe",
        1800,
        False,
    ),
    (
        "rdma_churn",
        f"{_COMMON_ARGS} --pattern churn --churn-cycles 50 --foreign-probe",
        7200,
        True,
    ),
)

# (id, binary, args, timeout_s, expect_admitted)
_CROSS_GPU_SUBTESTS = (
    pytest.param(
        "cross_gpu_replicate_count",
        "replicate_count_dmabufsize",
        f"--src-gpu 0 --size-gb {_REPLICATE_GB}",
        600,
        False,
        id="cross_gpu_replicate_count",
        marks=pytest.mark.gpu_state.mutating,
    ),
    pytest.param(
        "cross_gpu_probe_admitted",
        "fake_oom_4mb",
        f"--src-gpu 0 --import-gpu 1 --pin-gb {_PIN_GB}",
        1800,
        True,
        id="cross_gpu_probe_admitted",
        marks=pytest.mark.gpu_state.mutating,
    ),
)


@dataclass(frozen=True)
class _CrossGpuBuild:
    fake_oom_dir: str
    boot_id: str


def _stage_src(executor) -> pathlib.Path:
    """Return the src/ tree path on the executor's node, uploading it when remote."""
    if hasattr(executor, "upload_tree"):
        return pathlib.Path(executor.upload_tree(str(_SRC_DIR)))
    return _SRC_DIR


def _src_on_target(target_executor) -> pathlib.Path:
    return _stage_src(next(iter(target_executor)))


def _boot_id(executor) -> str:
    result = executor.run("cat /proc/sys/kernel/random/boot_id", timeout=30)
    assert result.ok, f"cannot read boot id: {result.stderr[:500]}"
    return result.stdout.strip()


def _require_rdma(target_executor, ld: str) -> None:
    devices = target_executor.run("ls -1 /sys/class/infiniband", timeout=30)
    if not devices.ok or not devices.stdout.strip():
        pytest.skip("RDMA dma-buf pin needs an InfiniBand device under /sys/class/infiniband")
    probe = target_executor.run(
        f"env LD_LIBRARY_PATH={ld} python3 -c " "'import ctypes; ctypes.CDLL(\"libibverbs.so.1\")'",
        timeout=60,
    )
    if not probe.ok:
        pytest.fail(f"libibverbs.so.1 failed to load on the test node:\n{probe.stderr[:1000]}")


def _require_cross_gpu_prereqs(executor) -> None:
    if not executor.run("sudo -n true", timeout=30).ok:
        pytest.fail("cross-GPU sub-cases need passwordless sudo to load pin_dmabuf.ko and run the fake-OOM binaries")
    if not executor.run("test -d /lib/modules/$(uname -r)/build", timeout=30).ok:
        pytest.fail("cross-GPU sub-cases need kernel headers: /lib/modules/$(uname -r)/build is missing")


def _assert_pass(result, label: str) -> None:
    assert result.ok, (
        f"{label} failed (exit={result.exit_code}):\n" f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    assert "Result                 PASS" in result.stdout, f"{label}: expected Result PASS:\n{result.stdout[:2000]}"
    assert "Result                 FAIL" not in result.stdout, f"{label}: Result FAIL:\n{result.stdout[:2000]}"


def _build_cross_gpu(executor, fake_oom_dir: str, rock_dir: str) -> None:
    build = executor.run(
        f"set -e; cd {shlex.quote(fake_oom_dir)}; "
        "KDIR=/lib/modules/$(uname -r)/build; "
        f'make -C pin_dmabuf_kmod KDIR="$KDIR"; '
        f"make ROCM_PATH={shlex.quote(rock_dir)} HIPCC={shlex.quote(rock_dir + '/bin/hipcc')} all; "
        "chmod +x fake_oom_4mb replicate_count_dmabufsize",
        timeout=600,
    )
    assert build.ok, (
        f"cross-GPU fake-OOM build failed (exit={build.exit_code}):\n"
        f"stdout: {build.stdout[:2000]}\nstderr: {build.stderr[:1000]}"
    )


@pytest.fixture(scope="session")
def cross_gpu_build(cmake_executor, rock_dir: str) -> _CrossGpuBuild:
    """Build pin_dmabuf.ko and the cross-GPU binaries before GPU reservation."""
    executor = CpuExecutor() if cmake_executor is None else cmake_executor
    _require_cross_gpu_prereqs(executor)
    fake_oom_dir = _stage_src(executor) / "fake_oom"
    _build_cross_gpu(executor, str(fake_oom_dir), rock_dir)
    return _CrossGpuBuild(fake_oom_dir=str(fake_oom_dir), boot_id=_boot_id(executor))


def _require_same_host(target_executor, build_boot_id: str) -> None:
    if _boot_id(target_executor) != build_boot_id:
        pytest.fail(
            "pin_dmabuf.ko and the binaries were built on the build host, but the test node "
            "is a different machine; cross-GPU sub-cases need a single-node pool"
        )


def _load_pin_module(target_executor, fake_oom_dir: str) -> None:
    ko = shlex.quote(f"{fake_oom_dir}/{_MODULE_KO}")
    target_executor.run("sudo -n rmmod pin_dmabuf 2>/dev/null || true", timeout=60)
    loaded = target_executor.run(f"sudo -n insmod {ko}", timeout=60)
    assert loaded.ok, (
        f"insmod pin_dmabuf.ko failed (exit={loaded.exit_code}):\n"
        f"stdout: {loaded.stdout[:1000]}\nstderr: {loaded.stderr[:1000]}"
    )
    assert target_executor.run("test -e /dev/pin_dmabuf", timeout=30).ok, "/dev/pin_dmabuf missing after insmod"


def _unload_pin_module(target_executor) -> None:
    target_executor.run("sudo -n rmmod pin_dmabuf 2>/dev/null || true", timeout=60)


@pytest.mark.runtime.fast
@pytest.mark.gpu_count(2)
@pytest.mark.parametrize(
    ("subtest", "args", "timeout", "check_unpin"),
    _RDMA_SUBTESTS,
    ids=[s[0] for s in _RDMA_SUBTESTS],
)
def test_dmabuf_pin_probe_admitted(
    target_executor,
    ld_path: dict,
    subtest: str,
    args: str,
    timeout: int,
    check_unpin: bool,
):
    """One parametrized RDMA sub-case of dma-buf pin probe admission."""
    ld = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    _require_rdma(target_executor, ld)
    src = _src_on_target(target_executor)
    logger.info("subtest=%s", subtest)

    script = shlex.quote(str(src / _RDMA_SCRIPT.name))
    result = target_executor.run(
        f"env LD_LIBRARY_PATH={ld} python3 {script} {args}",
        timeout=timeout,
    )
    _assert_pass(result, subtest)
    assert "while pinned : admitted" in result.stdout, f"{subtest}: probe was not admitted:\n{result.stdout[:2000]}"
    if check_unpin:
        assert (
            "after release : admitted" in result.stdout
        ), f"{subtest}: probe after unpin was not admitted:\n{result.stdout[:2000]}"


@pytest.mark.runtime.fast
@pytest.mark.gpu_count(2)
@pytest.mark.parametrize(
    ("subtest", "binary", "args", "timeout", "expect_admitted"),
    _CROSS_GPU_SUBTESTS,
)
def test_dmabuf_cross_gpu_pin_probe_admitted(
    target_executor,
    ld_path: dict,
    cross_gpu_build: _CrossGpuBuild,
    subtest: str,
    binary: str,
    args: str,
    timeout: int,
    expect_admitted: bool,
):
    """One parametrized cross-GPU sub-case; runs the binary as root after loading pin_dmabuf.ko."""
    ld = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    binary_path = shlex.quote(f"{cross_gpu_build.fake_oom_dir}/{binary}")
    _require_same_host(target_executor, cross_gpu_build.boot_id)
    _load_pin_module(target_executor, cross_gpu_build.fake_oom_dir)
    try:
        result = target_executor.run(
            f"sudo -n env LD_LIBRARY_PATH={ld} {binary_path} {args}",
            timeout=timeout,
        )
        _assert_pass(result, subtest)
        if expect_admitted:
            assert (
                "while pinned : admitted" in result.stdout
            ), f"{subtest}: probe was not admitted:\n{result.stdout[:2000]}"
    finally:
        _unload_pin_module(target_executor)
