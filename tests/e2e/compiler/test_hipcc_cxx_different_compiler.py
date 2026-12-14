# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""
test_hipcc_cxx_different_compiler.py -- hipcc as the CMake CXX compiler.

The ``hipcc_cxx_binaries`` fixture configures the ``src/hipcc_cxx_different_compiler`` CMake project
with ``-DCMAKE_CXX_COMPILER=<rock_dir>/bin/hipcc`` and builds it. The project goes through the FindHIP
module, the hip CMake config, ``hip_add_executable`` on a ``.hip`` source and ``hip::host``. FindHIP
can hand that source to CMake's HIP compiler, so the project also builds ``hip_test_cxx`` from
``hip_test.cpp``, a plain C++ target that hipcc compiles and links. A configure or build failure is
a fixture error.

Validates:
    1. ``hip_test`` (the ``hip_add_executable`` target) exits 0 and prints one
       ``Allocated <n>.<n> MB device buffer`` line. It exits non-zero if ``hipMalloc`` or
       ``hipFree`` fails.
    2. ``hip_test_cxx`` (the plain CXX target) does the same.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/compiler/:
    hw.gpu, layer.runtime, ci.comprehensive, e2e.stack, os.linux

Explicit markers:
    runtime.fast
"""

from __future__ import annotations

import re
import shlex

import pytest

_ALLOCATED_RE = re.compile(r"Allocated \d+\.\d+ MB device buffer")


@pytest.mark.runtime.fast
@pytest.mark.parametrize("target", ["hip_test", "hip_test_cxx"])
def test_hipcc_cxx_different_compiler(
    target_executor, ld_path: dict, rock_dir: str, hipcc_cxx_binaries: dict[str, str], target: str
) -> None:
    """One target of the hipcc-built CMake project allocates and frees a device buffer."""
    command = shlex.join(
        ["env", f"LD_LIBRARY_PATH={ld_path['LD_LIBRARY_PATH']}", f"ROCM_PATH={rock_dir}", hipcc_cxx_binaries[target]]
    )
    result = target_executor.run(command, timeout=120.0)
    output = (result.stdout or "") + (result.stderr or "")
    assert result.ok, f"{target} failed (exit={result.exit_code}):\n{output[-2000:]}"
    banners = _ALLOCATED_RE.findall(result.stdout or "")
    assert len(banners) == 1, f"{target} printed {len(banners)} allocation lines, expected 1:\n{output[-2000:]}"
