# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Constants and node-side helpers for the HMM unified-memory oversubscription tests.

The ``hmm_um_oversub`` binary checks its own data and KFD counter evidence and reports
through its exit code (0 pass, 1 fail, 2 setup). The helpers here cover what the binary
cannot see: the kernel log for GPU or host faults during the run, and a scratch results
directory on the execution node.
"""

from __future__ import annotations

import re
import shlex

EXIT_PASS = 0
EXIT_SETUP = 2

# Per-subtest wall budget in seconds, about twice the slowest validated run. Per-step
# stalls are caught much earlier by the binary's own ``--stall-sec`` watchdog (300 s).
SUBTEST_TIMEOUT_SECS: dict[str, float] = {
    "oom": 1800.0,
    "xnack0": 3600.0,
    "touch": 3600.0,
    "prefetch": 3600.0,
    "advise": 7200.0,
    "peer": 7200.0,
    "procs": 7200.0,
    "sysalloc": 7200.0,
    "thrash": 5400.0,
    "writers": 14400.0,
    "sparse": 36000.0,
}
FRAMEWORK_SMOKE_TIMEOUT_SECS = 3600.0

# Only xnack0 runs with XNACK off; every other subtest is the fault-driven path.
XNACK_OFF_SUBTESTS = frozenset({"xnack0"})

APU_RE = re.compile(r"Memory Properties:\s*APU")

# amdgpu names the device ("amdgpu 0000:05:00.0: ...") on its own fault lines, so those are
# counted only for the GPUs the run used. Host-level failures count from any source.
_GPU_FAULT_PATTERN = r"GPU reset|ring [^ ]+ timeout|Can't handle page fault|VM_L2_PROTECTION_FAULT|GPU hang"
_HOST_FAULT_PATTERN = r"BUG:|Oops|general protection fault|Out of memory: Killed process|blocked for more than"
_GPU_FAULT_RE = re.compile(_GPU_FAULT_PATTERN)
_HOST_FAULT_RE = re.compile(_HOST_FAULT_PATTERN)
_PCI_RE = re.compile(r"pci=([0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f])", re.IGNORECASE)


def make_results_dir(target_executor) -> str:
    """Create a scratch results directory on the execution node and return its path."""
    made = target_executor.run("mktemp -d /tmp/hmm_um_oversub.XXXXXX", timeout=30.0)
    path = (made.stdout or "").strip()
    assert made.ok, f"mktemp failed (exit={made.exit_code}): {(made.stderr or '')[:500]}"
    assert path, "mktemp printed no directory name"
    return path


def remove_results_dir(target_executor, path: str) -> None:
    """Delete a results directory created by :func:`make_results_dir`."""
    target_executor.run(f"rm -rf -- {shlex.quote(path)}", timeout=60.0)


def kernel_log_reader(target_executor) -> str | None:
    """Return ``dmesg`` or ``sudo -n dmesg``, whichever can read the kernel log here, else ``None``."""
    for cmd in ("dmesg", "sudo -n dmesg"):
        if target_executor.run(f"{cmd} 2>/dev/null | grep -q .", timeout=60.0).ok:
            return cmd
    return None


def fault_lines(target_executor, reader: str) -> list[str]:
    """Return the kernel log lines that look like a GPU or host fault.

    The grep runs on the node so the executor copies only the matching lines into the
    test's artifact log. grep exits 1 when nothing matches, which is the clean case.
    """
    pattern = shlex.quote(f"{_GPU_FAULT_PATTERN}|{_HOST_FAULT_PATTERN}")
    result = target_executor.run(f"{reader} 2>/dev/null | grep -E {pattern}", timeout=120.0)
    return (result.stdout or "").splitlines()


def new_faults(before: list[str], after: list[str], run_output: str) -> list[str]:
    """Return fault lines logged during the run that belong to this run's GPUs or the host.

    ``run_output`` is the binary's stdout, which names each GPU it used as ``pci=<BDF>``.
    """
    seen = set(before)
    pcis = {m.lower() for m in _PCI_RE.findall(run_output)}
    found = []
    for line in after:
        if line in seen:
            continue
        if _HOST_FAULT_RE.search(line) or (_GPU_FAULT_RE.search(line) and any(pci in line.lower() for pci in pcis)):
            found.append(line)
    return found


def skip_reason_if_apu(target_executor, rock_dir: str, ld_path: dict) -> str | None:
    """Return why the reserved GPU cannot run these tests when it is an APU, else ``None``."""
    rocminfo = shlex.join(["env", f"LD_LIBRARY_PATH={ld_path['LD_LIBRARY_PATH']}", f"{rock_dir}/bin/rocminfo"])
    probe = target_executor.run(rocminfo, timeout=120.0)
    assert probe.ok, f"rocminfo failed (exit={probe.exit_code}):\n{(probe.stderr or probe.stdout or '')[-2000:]}"
    if APU_RE.search(probe.stdout or ""):
        return "the GPU is an APU; there is no discrete VRAM pager path to oversubscribe"
    return None
