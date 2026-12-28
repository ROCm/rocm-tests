# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""
test_hmm_um_oversub.py -- managed memory larger than VRAM stays correct under eviction.

Allocates ``hipMallocManaged`` memory at 1.25x the GPU's VRAM and walks it in chunks, so
chunks evicted from VRAM must page back in intact. Correct data alone is not a pass: the
binary also reads the process's KFD counters (``/sys/class/kfd/kfd/proc/<pid>``) and needs
``page_out`` to rise for prefetched walks above VRAM, or ``faults`` to rise for fault-driven
walks. Missing or unreadable evidence is a setup failure, never a pass.

Validates (one test case per subtest of the ``hmm_um_oversub`` binary):
    1. oom       -- a managed allocation past the address-space cap returns
                    ``hipErrorOutOfMemory`` and a small allocation works afterwards.
    2. touch     -- the GPU writes every element, then every chunk is re-read after the
                    whole buffer was written.
    3. prefetch  -- chunk k+1 is prefetched on one stream while chunk k is filled and
                    checked on another.
    4. xnack0    -- with ``HSA_XNACK=0`` the buffer either is refused up front or is
                    correct with ``page_out`` up and no recoverable faults.
    5. advise    -- ReadMostly, PreferredLocation and AccessedBy (a second GPU) are
                    recorded and read back, in VRAM and at 1.25x.
    6. peer      -- each GPU writes, then the other GPU reads that data back.
    7. writers   -- a CPU thread marks page heads while the GPU prefetches and fills the
                    same chunk; every word holds the GPU value or a page-head CPU mark.
    8. sysalloc  -- ``malloc`` and ``mmap`` memory is shared between CPU and GPU.
    9. procs     -- several processes oversubscribe the same GPU at once.
    10. sparse   -- one word per stride (a little over a page), fault-driven.
    11. thrash   -- repeated 1.25x walks for a fixed duration.
    12. framework_smoke -- a PyTorch run whose weights-like and KV-like tensors total 1.25x
                    VRAM through a ``hipMallocManaged`` pluggable allocator.

Platform: needs an XNACK-capable discrete GPU (MI200, MI300, MI350) with
``amdgpu.noretry=0``; an APU such as MI300A skips. The setup
conditions the binary reports with exit code 2 (XNACK not enabled, counters unreadable,
host RAM too small for 1.25x VRAM, no PyTorch) fail the test: a setup result is not a pass.
``advise`` and ``peer`` reserve two GPUs. The kernel log is scanned for GPU resets, page-fault
failures and host faults during each run when ``dmesg`` (or ``sudo -n dmesg``) is readable.
``framework_smoke`` reads its own KFD counters, so inside a container it needs the host PID
namespace.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/hip_runtime/:
    hw.gpu, layer.runtime, ci.nightly, e2e.stack, os.linux

Explicit markers:
    runtime.* on every case; hw.multi_gpu + gpu_count(2) on advise and peer; ci.weekly on
    the multi-hour sparse and thrash walks.
"""

from __future__ import annotations

import logging
import pathlib
import re
import shlex

import pytest

from tests.common.ml_provisioning.workload import workload_failure_detail
from tests.e2e.hip_runtime._hmm_um_oversub import (
    EXIT_SETUP,
    FRAMEWORK_SMOKE_TIMEOUT_SECS,
    SUBTEST_TIMEOUT_SECS,
    XNACK_OFF_SUBTESTS,
    fault_lines,
    kernel_log_reader,
    make_results_dir,
    new_faults,
    remove_results_dir,
    skip_reason_if_apu,
)

logger = logging.getLogger(__name__)

_SMOKE_SCRIPT = pathlib.Path(__file__).parent / "src" / "hmm_um_oversub" / "framework_smoke.py"
_PAGE_OUT_DELTA_RE = re.compile(r"page_out_delta=([1-9][0-9]*)\b")

_TWO_GPUS = [pytest.mark.hw.multi_gpu, pytest.mark.gpu_count(2)]
_WEEKLY_SOAK = [pytest.mark.runtime.soak, pytest.mark.ci.weekly]

_SUBTESTS = [
    pytest.param("oom", id="oom", marks=pytest.mark.runtime.fast),
    pytest.param("touch", id="touch", marks=pytest.mark.runtime.fast),
    pytest.param("prefetch", id="prefetch", marks=pytest.mark.runtime.fast),
    pytest.param("xnack0", id="xnack0", marks=pytest.mark.runtime.medium),
    pytest.param("advise", id="advise", marks=[pytest.mark.runtime.medium, *_TWO_GPUS]),
    pytest.param("peer", id="peer", marks=[pytest.mark.runtime.medium, *_TWO_GPUS]),
    pytest.param("writers", id="writers", marks=pytest.mark.runtime.medium),
    pytest.param("sysalloc", id="sysalloc", marks=pytest.mark.runtime.medium),
    pytest.param("procs", id="procs", marks=pytest.mark.runtime.medium),
    pytest.param("sparse", id="sparse", marks=_WEEKLY_SOAK),
    pytest.param("thrash", id="thrash", marks=_WEEKLY_SOAK),
]


def _output_tail(result, limit: int = 2500) -> str:
    """Return the tail of a run's stdout and stderr for an assertion message."""
    return f"stdout: {(result.stdout or '')[-limit:]}\nstderr: {(result.stderr or '')[-limit:]}"


@pytest.mark.parametrize("subtest", _SUBTESTS)
def test_hmm_um_oversub(
    target_executor,
    ld_path: dict,
    rock_dir: str,
    hmm_um_oversub_binary: str,
    subtest: str,
) -> None:
    """The subtest passes with correct data and KFD evidence, and the kernel log stays clean."""
    reason = skip_reason_if_apu(target_executor, rock_dir, ld_path)
    if reason:
        pytest.skip(reason)

    results_dir = make_results_dir(target_executor)
    reader = kernel_log_reader(target_executor)
    if reader is None:
        logger.warning("kernel log is not readable here; %s runs without the GPU/host fault scan", subtest)
    before = fault_lines(target_executor, reader) if reader else []

    command = shlex.join(
        [
            "env",
            f"HSA_XNACK={0 if subtest in XNACK_OFF_SUBTESTS else 1}",
            f"LD_LIBRARY_PATH={ld_path['LD_LIBRARY_PATH']}",
            hmm_um_oversub_binary,
            "--subtest",
            subtest,
            "--device",
            "0",
            "--results-dir",
            results_dir,
        ]
    )
    timeout = SUBTEST_TIMEOUT_SECS[subtest]
    try:
        result = target_executor.run(command, timeout=timeout, stream=True)
    except TimeoutError:
        pytest.fail(f"{subtest} did not finish within {timeout:.0f} s; diagnostics are under {results_dir}")

    stdout = result.stdout or ""
    faults = new_faults(before, fault_lines(target_executor, reader), stdout) if reader else []
    assert not faults, (
        f"{subtest}: kernel log shows GPU or host faults during the run (exit={result.exit_code}):\n"
        + "\n".join(faults[:20])
        + f"\n{_output_tail(result)}"
    )

    if result.exit_code == EXIT_SETUP:
        pytest.fail(f"{subtest}: setup precondition not met (exit 2); nothing was verified:\n{_output_tail(result)}")
    assert (
        result.ok
    ), f"{subtest} failed (exit={result.exit_code}); diagnostics are under {results_dir}:\n{_output_tail(result)}"
    verdict = re.compile(rf"^VERDICT: PASS {re.escape(subtest)}\b", re.MULTILINE)
    assert verdict.search(
        stdout
    ), f"{subtest} exited 0 without a 'VERDICT: PASS {subtest}' line:\n{_output_tail(result)}"
    remove_results_dir(target_executor, results_dir)


@pytest.mark.runtime.medium
def test_hmm_um_oversub_framework_smoke(
    require_torch,
    torch_python: str,
    target_executor,
    ld_path: dict,
    rock_dir: str,
    hmm_um_managed_alloc_lib: str,
) -> None:
    """A PyTorch step over 1.25x VRAM of managed tensors completes with correct values and evictions."""
    reason = skip_reason_if_apu(target_executor, rock_dir, ld_path)
    if reason:
        pytest.skip(reason)

    # Stage the script to a remote node when the executor supports it; local runs use it in place.
    executor = next(iter(target_executor))
    if hasattr(executor, "upload_tree"):
        script_path = executor.upload_tree(str(_SMOKE_SCRIPT.parent)) + "/" + _SMOKE_SCRIPT.name
    else:
        script_path = str(_SMOKE_SCRIPT)

    results_dir = make_results_dir(target_executor)
    command = shlex.join(
        [
            "env",
            f"LD_LIBRARY_PATH={ld_path['LD_LIBRARY_PATH']}",
            torch_python,
            "-u",
            script_path,
            "--device",
            "0",
            "--results-dir",
            results_dir,
            "--alloc-lib",
            hmm_um_managed_alloc_lib,
        ]
    )
    try:
        result = target_executor.run(command, timeout=FRAMEWORK_SMOKE_TIMEOUT_SECS, stream=True)
    except TimeoutError:
        pytest.fail(
            f"framework_smoke did not finish within {FRAMEWORK_SMOKE_TIMEOUT_SECS:.0f} s; "
            f"diagnostics are under {results_dir}"
        )

    detail = workload_failure_detail(result, "hmm_um_oversub_framework_smoke")
    if result.exit_code == EXIT_SETUP:
        pytest.fail(f"framework_smoke: setup precondition not met (exit 2); nothing was verified:{detail}")
    assert result.ok, (
        f"framework_smoke failed (exit={result.exit_code}); diagnostics are under {results_dir}:{detail}\n"
        f"{_output_tail(result)}"
    )
    stdout = result.stdout or ""
    verdict = re.search(r"^VERDICT: PASS framework_smoke\b.*$", stdout, re.MULTILINE)
    assert verdict, f"framework_smoke exited 0 without a 'VERDICT: PASS framework_smoke' line:\n{_output_tail(result)}"
    assert _PAGE_OUT_DELTA_RE.search(
        verdict.group(0)
    ), f"framework_smoke passed without a positive page_out_delta, so no eviction was shown:\n{verdict.group(0)}"
    remove_results_dir(target_executor, results_dir)
