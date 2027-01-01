# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Checks the verdict rules of the ROCgdb kernel-printf tests against sample logs. Needs no GPU."""

from __future__ import annotations

import pytest

from tests.e2e.system_tools.rocgdb_hostcall.tools import node_state, session_checks

pytestmark = [pytest.mark.hw.cpu_only, pytest.mark.ci.pr, pytest.mark.os.both]

BDF = "0000:29:00.0"
START = f"HC_START pid=42 bdf={BDF} workgroups=4 launches=2"
END = ["HC_DONE launches=2", "[Inferior 1 (process 42) exited normally]"]
STOP = [
    "Thread 1 received signal SIGINT, Interrupt.",
    "ROCGDB_INTERRUPTED=100.0",
    "* 1 AMDGPU Dispatch 1:1:1 (PKID 0) hostcall_kernel(int)",
    "  7 AMDGPU Wave 1:1:1:1 (0,0,0)/0 hostcall_kernel",
    "ROCGDB_RESUMING=102.0",
]


def _printed(launch: int, groups: range) -> list[str]:
    return [f"HC launch={launch} wg={group}" for group in groups]


def _failed(lines: list[str], kind: str = "sigint", **changes) -> list[str]:
    values = {"returncode": 0, "workgroups": 4, "launches": 2, "bdf": BDF, "sent_after": 2, "threshold": 2, "hold": 2.0}
    run = session_checks.Session(kind=kind, lines=lines, **{**values, **changes})
    return [item["name"] for item in session_checks.check_session(run).items if not item["ok"]]


GOOD = [START, *_printed(0, range(2)), *STOP, *_printed(0, range(2, 4)), *_printed(1, range(4)), *END]


@pytest.mark.runtime.fast
def test_async_stop_rules() -> None:
    """A clean session passes; each broken one fails on the check that covers it."""
    assert not _failed(GOOD)
    assert not _failed([*GOOD[:3], session_checks.CMD_MARKER, *GOOD[3:]], kind="interrupt")
    assert _failed(GOOD, kind="interrupt") == ["one stop"]
    assert _failed(GOOD, sent_after=-1) == ["sent while printing"]
    assert _failed(GOOD, returncode=124) == ["rocgdb session"]
    assert _failed(GOOD, bdf="0000:30:00.0") == ["GPU placement"]
    assert _failed([*GOOD, GOOD[1]]) == ["kernel printf lines"]
    assert _failed([line for line in GOOD if line != "HC launch=1 wg=3"]) == ["kernel printf lines"]
    assert _failed([*GOOD, "fatal error: narrowing error: overflow"]) == ["no debugger or runtime error"]
    assert _failed(GOOD[:-1]) == ["program completed"]
    between = [START, *_printed(0, range(4)), *STOP, *_printed(1, range(4)), *END]
    assert _failed(between) == ["output in flight"]
    leaking = [START, *_printed(0, range(1)), *STOP[:4], *_printed(0, range(1, 2)), STOP[4], *GOOD[8:]]
    assert _failed(leaking) == ["stopped while held"]


@pytest.mark.runtime.fast
def test_breakpoint_rules(tmp_path) -> None:
    """Both stops must be at the kernel printf line, with the HIP runtime of the ROCm under test."""
    where = "hostcall_kernel (launch=0) at src/hostcall_printf.hip:17"
    hit = f'Thread 7 "hostcall_printf" hit Breakpoint 1, with lanes [0], {where}'
    lines = [
        START,
        hit,
        "ROCGDB_STOP_1",
        f"#0  {where}",
        f"0x0001  0x0002  Yes  {tmp_path}/lib/libamdhip64.so.7",
        "* 1 AMDGPU Dispatch 1:1:1 (PKID 0) hostcall_kernel(int)",
        hit,
        "ROCGDB_STOP_2",
        f"#0  {where}",
        *_printed(0, range(4)),
        *_printed(1, range(4)),
        *END,
    ]
    common = {"kind": "breakpoint", "rocm": str(tmp_path), "printf_line": 17}
    assert not _failed(lines, **common)
    assert _failed(lines, **{**common, "printf_line": 18}) == ["breakpoint hits", "stop location"]
    assert _failed(lines, **{**common, "rocm": str(tmp_path / "other")}) == ["HIP runtime"]
    assert _failed([*lines[:8], *lines[9:]], **common) == ["stop location"]


@pytest.mark.runtime.fast
@pytest.mark.parametrize(
    ("status", "forced", "default", "supported", "big_bar"),
    [
        ("PASS", [1], [1], True, True),
        ("PASS", [1], [0], False, None),
        ("SKIP", [0], [0], False, True),
        ("SKIP", [0], [0], True, False),
        ("ERROR", [0], [0], True, None),
        ("FAIL", [0], [0], True, True),
        ("FAIL", [0], [1], False, True),
        ("FAIL", [0], [0, 1], True, False),
        ("FAIL", [0, 1], [0], True, False),
        ("FAIL", [], [0], True, False),
    ],
)
def test_device_ring_verdict(status: str, forced: list, default: list, supported: bool, big_bar: bool | None) -> None:
    """Only an unsupported GPU family or a missing Large BAR makes the device ring buffer not applicable."""
    assert node_state.device_ring_verdict(forced, default, supported, big_bar)[0] == status


@pytest.mark.runtime.fast
def test_device_ring_families() -> None:
    """The gfx rule matches the families for which the runtime enables a device-memory ring buffer."""
    results = {
        True: ["gfx940", "gfx941", "gfx942", "gfx950", "gfx1200", "gfx1201"],
        False: ["gfx900", "gfx908", "gfx90a", "gfx943", "gfx1030", "gfx1100"],
        None: ["gfx", "gfx90a0", "gfx9-4-generic"],
    }
    for expected, targets in results.items():
        for target in targets:
            assert node_state.device_ring_supported(target) is expected, target


@pytest.mark.runtime.fast
def test_kernel_log_rules() -> None:
    """GPU driver faults, resets and queue errors count; other kernel reports do not."""
    errors = [
        "amdgpu 0000:29:00.0: amdgpu: [gfxhub] page fault (src_id:0 ring:24 vmid:8 pasid:32770)",
        "amdgpu 0000:29:00.0: amdgpu: MORE_FAULTS: 0x1",
        "amdgpu 0000:29:00.0: amdgpu: GPU reset begin!",
        "[drm:amdgpu_job_timedout [amdgpu]] *ERROR* ring comp_1.0.0 timeout, signaled seq=1, emitted seq=3",
        "kfd kfd: amdgpu: Queue preemption failed for queue with doorbell_id: 80004008",
        "kfd kfd: amdgpu: Failed to evict process queues",
        "kfd kfd: amdgpu: Pasid 0x8004 destroy queue 0 failed, ret -62",
        "kfd kfd: amdgpu: HWS is hung",
        "amdgpu 0000:29:00.0: amdgpu: MES failed to respond to msg=REMOVE_QUEUE",
        "kfd kfd: amdgpu: Event queue overflow",
        "WARNING: CPU: 5 PID: 4242 at drivers/gpu/drm/amd/amdgpu/../amdkfd/kfd_debug.c:545",
        " kfd_ioctl_dbg_trap+0x3c1/0x9f0 [amdgpu]",
        " amdxcp_get_partition_mode+0x2a/0x60 [amdxcp]",
    ]
    benign = [
        "amdgpu 0000:29:00.0: amdgpu: Fetched VBIOS from ROM BAR",
        "workqueue: copy_context_work_handler [amdgpu] hogged CPU for >10000us 4 times",
        "WARNING: CPU: 82 PID: 3183346 at arch/x86/kernel/fpu/regset.c:198 ssp_get+0x6e/0x90",
        "Modules linked in: amdgpu(OE) amddrm_ttm_helper(OE) amdxcp(OE) drm",
        "BUG: kernel NULL pointer dereference, address: 0000000000000010",
        " ptrace_request+0x1da/0x7c0",
    ]
    assert node_state.gpu_errors([*errors, *benign]) == errors


@pytest.mark.runtime.fast
def test_amd_smi_list_ignores_other_devices() -> None:
    """A network card section after the GPUs must not replace a GPU's PCI address."""
    text = "GPU: 0\n    BDF: 0000:29:00.0\n\nGPU: 1\n    BDF: 0000:6B:00.0\n\nNIC: 0\n    BDF: 0000:0A:00.0\n"
    assert node_state.parse_gpu_bdfs(text) == {"0": "0000:29:00.0", "1": "0000:6b:00.0"}
