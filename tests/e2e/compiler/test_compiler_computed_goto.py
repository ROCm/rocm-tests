# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The HIP compiler must compile a kernel that uses a computed goto, or reject it with a diagnostic, and not crash.

``src/computed_goto_kernel.cpp`` has a kernel that jumps through a table of label addresses (``goto *table[i]``),
a GNU extension clang supports. The test compiles it for the GPU with ``hipcc -c -O2``.

Pass requires no compiler crash: none of ``LLVM ERROR``, ``Cannot select``, ``Stack dump`` or ``PLEASE submit a bug
report`` in the output. A clean compile and an ordinary error diagnostic both pass.

Markers: the tests/e2e/compiler profile supplies layer.runtime, e2e.stack and os.linux. The test overrides hw.gpu
with hw.cpu_only (it only compiles, through cpu_executor) and the cadence with ci.weekly. ``--gpu-arch`` selects the
target; gfx942 is used when it is not given.
"""

from __future__ import annotations

import pathlib
import shlex

import pytest

_SOURCE = pathlib.Path(__file__).resolve().parent / "src" / "computed_goto_kernel.cpp"
_CRASH_MARKERS = ("LLVM ERROR", "Cannot select", "Stack dump", "PLEASE submit a bug report")
_TIMEOUT = 180.0


@pytest.mark.hw.cpu_only
@pytest.mark.ci.weekly
@pytest.mark.runtime.fast
def test_compiler_computed_goto_device_code(cpu_executor, rock_dir: str, gpu_arch: str | None):
    """Compile a kernel with a computed goto; the compiler must not crash."""
    hipcc = f"{rock_dir.rstrip('/')}/bin/hipcc"
    if not cpu_executor.run(f"test -x {shlex.quote(hipcc)}", timeout=30.0).ok:
        pytest.fail(f"hipcc not found at {hipcc}")
    arch = (gpu_arch or "gfx942").strip().lower()
    result = cpu_executor.run(
        f"{shlex.quote(hipcc)} -c -x hip -O2 --offload-arch={shlex.quote(arch)} {shlex.quote(str(_SOURCE))} "
        "-o /dev/null",
        timeout=_TIMEOUT,
    )
    output = f"{result.stdout}\n{result.stderr}"
    crash = next((line for line in output.splitlines() if any(m in line for m in _CRASH_MARKERS)), "")
    assert (
        not crash
    ), f"the compiler crashed on a computed goto in device code for {arch} (exit={result.exit_code}): {crash[:300]}"
