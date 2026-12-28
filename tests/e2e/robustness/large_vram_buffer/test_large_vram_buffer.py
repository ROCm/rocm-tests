# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Multi-process large VRAM buffer robustness test.

Validates, on every visible HIP device:
    1. N concurrent worker processes on the same GPU each reserve a share of free VRAM,
       fill a unique seeded pattern, run deterministic compute under peak load, and verify
       every element with zero mismatches.
    2. Free VRAM returns to within 256 MiB of the baseline after all workers exit.

Each worker is the ``large_vram_worker`` binary built from ``src/worker.cpp``. A file
barrier makes all workers reach peak load together. The pytest process only sizes the
workload, starts the workers, and checks their exit codes and the VRAM baseline.

The hardware, CI, layer, scenario, and OS markers are injected by the robustness
category profile; ``os.both`` overrides its Linux-only OS marker.
"""

from concurrent.futures import ThreadPoolExecutor
import os
import re
import tempfile
import time
import uuid

import pytest

_NPROCS = 4
_FRACTION = 0.8
_ITERS = 500
_CHUNK_BYTES = 256 * 1024 * 1024
_LEAK_SLACK_BYTES = 256 * 1024 * 1024
_WORKER_TIMEOUT_S = 1800.0
_MIB = 1024 * 1024


def _last_int(text: str) -> int | None:
    """Return the last line of ``text`` that is a plain integer, else ``None``."""
    lines = [line.strip() for line in (text or "").splitlines() if re.fullmatch(r"\s*\d+\s*", line)]
    return int(lines[-1]) if lines else None


def _query(target_executor, binary_cmd, worker: str, args: str) -> int:
    """Run the worker with a query option and return its integer output."""
    result = target_executor.run(binary_cmd(worker, args), timeout=120.0)
    assert result.ok, f"worker {args} failed (exit={result.exit_code}):\n{result.stdout[:1000]}\n{result.stderr[:1000]}"
    value = _last_int(result.stdout)
    assert value is not None, f"worker {args} printed no number:\n{result.stdout[:1000]}"
    return value


def _barrier_root() -> str:
    """Return a scratch directory root that exists on the target."""
    return tempfile.gettempdir() if os.name == "nt" else "/tmp"


def _stress_device(target_executor, binary_cmd, worker: str, device: int) -> tuple[bool, str]:
    """Run ``_NPROCS`` workers on one device and check VRAM is reclaimed; return ``(ok, log)``."""
    log: list[str] = []
    free = _query(target_executor, binary_cmd, worker, f"--device {device} --query-free")
    budget = int(free * _FRACTION)
    per_proc = budget // _NPROCS
    log.append(
        f"GPU {device}: free={free // _MIB} MiB, using {_FRACTION} => {budget // _MIB} MiB "
        f"across {_NPROCS} procs = {per_proc // _MIB} MiB each"
    )
    if per_proc < 1:
        return False, "\n".join(log + ["no free VRAM to test with"])

    baseline = free
    barrier = os.path.join(_barrier_root(), f"vram_barrier_{uuid.uuid4().hex}")

    def run_worker(worker_id: int):
        args = (
            f"--device {device} --bytes {per_proc} --chunk-bytes {_CHUNK_BYTES} --iters {_ITERS} "
            f'--seed {1000 + worker_id} --id {worker_id} --nprocs {_NPROCS} --barrier-dir "{barrier}"'
        )
        return target_executor.run(binary_cmd(worker, args), timeout=_WORKER_TIMEOUT_S)

    ok = True
    try:
        with ThreadPoolExecutor(max_workers=_NPROCS) as pool:
            results = list(pool.map(run_worker, range(_NPROCS)))
        for worker_id, result in enumerate(results):
            log.append(f"--- worker {worker_id} (exit={result.exit_code}) ---")
            log.append((result.stdout or "")[-1500:])
            if (result.stderr or "").strip():
                log.append((result.stderr or "")[-1500:])
            if not result.ok:
                log.append(f"!! worker id {worker_id} FAILED (exit nonzero)")
                ok = False
    finally:
        cleanup = f'rmdir /s /q "{barrier}"' if os.name == "nt" else f"rm -rf '{barrier}'"
        target_executor.run(cleanup, timeout=60.0)

    time.sleep(1)
    after = _query(target_executor, binary_cmd, worker, f"--device {device} --query-free")
    log.append(f"VRAM free: baseline={baseline // _MIB} MiB, after={after // _MIB} MiB")
    if baseline - after > _LEAK_SLACK_BYTES:
        log.append(f"!! possible VRAM leak: {(baseline - after) // _MIB} MiB not reclaimed")
        ok = False
    return ok, "\n".join(log)


@pytest.mark.runtime.medium
@pytest.mark.os.both
def test_large_vram_buffer(target_executor, binary_cmd, large_vram_worker_binary: str):
    """Concurrent workers hold and verify large VRAM buffers on every device, then VRAM is reclaimed."""
    count = _query(target_executor, binary_cmd, large_vram_worker_binary, "--count")
    assert count > 0, "no HIP devices visible"

    with ThreadPoolExecutor(max_workers=count) as pool:
        outcomes = list(
            pool.map(
                lambda dev: _stress_device(target_executor, binary_cmd, large_vram_worker_binary, dev), range(count)
            )
        )

    report = "\n".join(f"===== device {dev}: {'PASS' if ok else 'FAIL'} =====\n{text}" for dev, (ok, text) in enumerate(outcomes))
    failed = [dev for dev, (ok, _) in enumerate(outcomes) if not ok]
    assert not failed, f"devices failed: {failed}\n{report}"
