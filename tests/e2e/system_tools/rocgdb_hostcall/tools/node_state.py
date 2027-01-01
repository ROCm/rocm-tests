# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Reads the state of the GPU node: amd-smi, Large BAR, ptrace policy and the kernel log."""

from __future__ import annotations

import os
import pathlib
import re
import subprocess

SMI_TIMEOUT = 60

# A kernel log line is a GPU error when it names the driver and an error, when only the GPU driver
# logs that error, or when it is part of a WARNING/BUG report with a frame in the driver.
_KMSG_GPU = re.compile(r"amdgpu|kfd|amdxcp|amdttm|amdkcl|amd_sched|amddrm|drivers/gpu/drm/amd", re.IGNORECASE)
_KMSG_ERROR = re.compile(
    r"gpu fault detected|protection_fault|page fault|vm fault|job_timedout|ring [a-z_0-9.]+ timeout|"
    r"ring buffer overflow|gpu reset|gpu recover|mode[12] reset|hw exception|\*error\*|uncorrectable|poison|"
    r"preemption failed|failed to (evict|restore|suspend|resume)|destroy queue .* failed|hws.*hung|"
    r"(^|[^a-z])mes failed|resetting wave fronts|unrecoverable state|"
    r"(amdgpu|amdkfd|kfd|kgd2kfd)[a-z0-9_]*\+0x[0-9a-f]+/0x[0-9a-f]+|"
    r"\+0x[0-9a-f]+/0x[0-9a-f]+ \[(amdgpu|amdxcp|amdttm|amdkcl|amd_sched|amddrm[a-z_]*)\]|"
    r"(warning: cpu:|kernel bug at|bug:).*(drivers/gpu/drm/amd|amdkfd/|amdgpu/)",
    re.IGNORECASE,
)
_KMSG_GPU_ONLY = re.compile(
    r"more_faults|ih_fifo overflow|kfd.*overflow|memory fault error|sdma_v[0-9_]+.*fault", re.IGNORECASE
)
# These lines list every loaded module, so they name the GPU driver in unrelated reports.
_KMSG_MODULES = re.compile(r"Modules linked in:|Unloaded tainted modules:")
_KMSG_STAMP = re.compile(r"^\[ *(\d+\.\d+)\]")


class SetupError(Exception):
    """The node or the ROCm install cannot run the test."""


class NotApplicableError(Exception):
    """The test does not apply to this node."""


def parse_gpu_bdfs(text: str) -> dict[str, str]:
    """Map GPU index to PCI address from ``amd-smi list``, ignoring sections of other devices."""
    found: dict[str, str] = {}
    index = None
    for line in text.splitlines():
        words = line.split()
        if line[:1].strip():
            index = words[1] if words[0] == "GPU:" and len(words) > 1 else None
        elif index is not None and len(words) > 1 and words[0] == "BDF:":
            found[index] = words[1].lower()
    return found


def amd_smi(rocm: str, *args: str) -> str:
    """Output of one amd-smi query."""
    try:
        done = subprocess.run(
            [f"{rocm}/bin/amd-smi", *args], capture_output=True, text=True, timeout=SMI_TIMEOUT, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SetupError(f"amd-smi {' '.join(args)} did not run: {exc}") from exc
    if done.returncode != 0:
        raise SetupError(f"amd-smi {' '.join(args)} failed (exit {done.returncode}): {done.stderr[-300:]}")
    return done.stdout


def gpu_process_count(rocm: str, *args: str) -> int:
    """Number of processes amd-smi lists, on every GPU or on the one selected by args."""
    return sum("PID:" in line for line in amd_smi(rocm, "process", *args).splitlines())


def find_gpu(rocm: str, bdf: str) -> tuple[str, str]:
    """amd-smi index and gfx target of the GPU at a PCI address."""
    matches = [index for index, address in parse_gpu_bdfs(amd_smi(rocm, "list")).items() if address == bdf]
    if len(matches) > 1:
        raise NotApplicableError(
            f"{len(matches)} GPUs share {bdf} (compute partitions); the test needs one per PCI address"
        )
    if not matches:
        raise SetupError(f"amd-smi lists no GPU at {bdf}")
    asic = amd_smi(rocm, "static", "-g", matches[0], "--asic")
    target = re.search(r"TARGET_GRAPHICS_VERSION:\s*(gfx[0-9a-f]+)\s*$", asic, re.MULTILINE)
    if not target:
        raise SetupError(f"amd-smi gives no gfx target for GPU {matches[0]}")
    return matches[0], target.group(1)


def large_bar(bdf: str) -> bool | None:
    """True when the CPU can reach all VRAM of the GPU, None when the driver does not say."""
    device = pathlib.Path("/sys/bus/pci/devices") / bdf
    try:
        visible = int((device / "mem_info_vis_vram_total").read_text())
        total = int((device / "mem_info_vram_total").read_text())
    except (OSError, ValueError):
        return None
    return visible == total if 0 < visible <= total else None


def device_ring_supported(gfx: str) -> bool | None:
    """Whether the HIP runtime can put the ring buffer in device memory; None for an unknown target name."""
    # Same rule as Settings::setKernelArgImpl in the public CLR sources.
    match = re.fullmatch(r"gfx(\d{1,2})(\d)([0-9a-f])", gfx)
    if not match:
        return None
    major, minor, stepping = int(match.group(1)), int(match.group(2)), int(match.group(3), 16)
    return major >= 12 or (major == 9 and minor >= 4 and stepping <= 2)


def device_ring_verdict(
    forced: list[int], default: list[int], supported: bool, big_bar: bool | None
) -> tuple[str, str]:
    """Judge what the runtime logged when asked for a device-memory ring buffer: (status, reason)."""
    if forced == [1]:
        return "PASS", "device_mem_ring_buf 1"
    if forced != [0]:
        return "FAIL", f"device_mem_ring_buf {forced}, expected [1]"
    if 1 in default:
        return "FAIL", f"device_mem_ring_buf 0 when forced to 1, but {default} by default"
    if not supported:
        return "SKIP", "the runtime does not support a device-memory ring buffer on this GPU family"
    if big_bar is None:
        return "ERROR", "device_mem_ring_buf 0 on a supported family, and the VRAM sizes are not readable in sysfs"
    if not big_bar:
        return "SKIP", "the GPU has no Large BAR, which the device-memory ring buffer needs"
    return "FAIL", "device_mem_ring_buf 0 on a supported family with Large BAR"


def require_ptrace() -> None:
    """ROCgdb starts the program itself, so only the two strictest Yama modes block it."""
    try:
        scope = pathlib.Path("/proc/sys/kernel/yama/ptrace_scope").read_text(encoding="ascii").strip()
    except OSError:
        return
    if scope == "3" or (scope == "2" and os.geteuid() != 0):
        raise NotApplicableError(f"kernel.yama.ptrace_scope={scope} does not let this user run a debugger")


def kernel_log() -> list[str]:
    """Timestamped kernel log lines, or an empty list when this user cannot read them."""
    for command in (["dmesg"], ["sudo", "-n", "dmesg"]):
        try:
            done = subprocess.run(command, capture_output=True, timeout=30, check=False)
        except (OSError, subprocess.TimeoutExpired):
            continue
        lines = [ln for ln in done.stdout.decode(errors="replace").splitlines() if _KMSG_STAMP.match(ln)]
        if done.returncode == 0 and lines:
            return lines
    return []


def kernel_stamp(line: str) -> float:
    """Timestamp of a kernel log line returned by kernel_log()."""
    match = _KMSG_STAMP.match(line)
    return float(match.group(1)) if match else 0.0


def gpu_errors(lines: list[str]) -> list[str]:
    """Kernel log lines that report a GPU error."""
    return [
        line
        for line in lines
        if not _KMSG_MODULES.search(line)
        and (_KMSG_GPU_ONLY.search(line) or (_KMSG_GPU.search(line) and _KMSG_ERROR.search(line)))
    ]
