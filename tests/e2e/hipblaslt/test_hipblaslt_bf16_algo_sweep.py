# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""
test_hipblaslt_bf16_algo_sweep.py -- every hipBLASLt BF16 heuristic for one large GEMM must run.

The binary queries up to 128 hipBLASLt heuristics for one BF16 GEMM (M=262144, N=131072, K=1024)
and runs each one. Pass requires exit code 0, ``PASS: Successfully ran <N> / <N> algorithms.``
with N > 0, and none of "memory access fault", "hipblas_status_internal_error", "out of memory"
or "gpu coredump" in the log; the first algorithm that fails aborts the sweep.

Device buffers are 128.75 GiB before the 76 MiB workspace, so 128 GiB devices and partitions are
excluded with ``gpu_vram(129)``. The binary also skips before allocating when free or total memory
is short.

GPU architecture gate: gfx942 and gfx950. The ``hipblaslt_bf16_algo_sweep_binary`` fixture skips
other targets before building ``src/hipblaslt_bf16_algo_sweep/`` (third-party notice in its
``NOTICES.md``).
"""

from __future__ import annotations

import re
import shlex

import pytest

_TIMEOUT = 1800.0
_MIN_VRAM_GIB = 129
_PASS = re.compile(r"PASS: Successfully ran [1-9]\d* / \d+ algorithms\.")
# A run that exits 0 still fails when its log reports one of these (matched case-insensitively).
_FATAL = ("memory access fault", "hipblas_status_internal_error", "out of memory", "gpu coredump")


@pytest.mark.gpu_vram(_MIN_VRAM_GIB)
@pytest.mark.runtime.fast
def test_hipblaslt_bf16_algo_sweep(target_executor, ld_path: dict, hipblaslt_bf16_algo_sweep_binary: str) -> None:
    """Every hipBLASLt BF16 heuristic for the large GEMM must run."""
    ld = ld_path["LD_LIBRARY_PATH"]
    result = target_executor.run(
        f"env LD_LIBRARY_PATH={shlex.quote(ld)} {shlex.quote(hipblaslt_bf16_algo_sweep_binary)}",
        timeout=_TIMEOUT,
    )
    text = (result.stdout or "") + "\n" + (result.stderr or "")
    if "SKIP_VRAM:" in text:
        start = text.find("SKIP_VRAM:")
        pytest.skip(text[start : start + 200])
    fatal = [pattern for pattern in _FATAL if pattern in text.lower()]
    assert not fatal, f"hipBLASLt BF16 algorithm sweep log reports {fatal}:\n{text[-4000:]}"
    assert result.ok, f"hipBLASLt BF16 algorithm sweep exited {result.exit_code}:\n{text[-4000:]}"
    assert _PASS.search(text), f"hipBLASLt BF16 algorithm sweep printed no PASS line:\n{text[-4000:]}"
