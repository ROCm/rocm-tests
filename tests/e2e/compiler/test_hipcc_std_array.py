# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Compile and run std::array HIP samples with hipcc.

Two sources are built at C++11, C++14, C++17, and C++20. Each binary must exit 0 and print ``Success!``.

``array.hip`` is the LLVM test-suite sample, vendored so the test does not clone llvm-test-suite.
``array_kernels.hip`` is the AMD device-code sample.

Directory profile ``tests/e2e/compiler`` injects ``hw.gpu``, ``layer.runtime``, ``ci.comprehensive``, ``e2e.stack``, and
``os.linux``. ``runtime.*`` is declared on the test.
"""

from __future__ import annotations

import shlex

import pytest

_SOURCES = ("array", "array_kernels")
_STANDARDS = ("c++11", "c++14", "c++17", "c++20")


@pytest.mark.runtime.fast
@pytest.mark.parametrize("source", _SOURCES)
@pytest.mark.parametrize("std", _STANDARDS)
def test_hipcc_std_array(target_executor, ld_path, source: str, std: str, hipcc_std_array_binary: str):
    """Run one std::array sample at one C++ standard and check its success marker."""
    result = target_executor.run(
        shlex.join(
            [
                "env",
                f"LD_LIBRARY_PATH={ld_path['LD_LIBRARY_PATH']}",
                str(hipcc_std_array_binary),
            ]
        )
    )
    assert result.ok, (
        f"{source} -std={std} failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    assert "Success!" in result.stdout, f"{source} -std={std} ran without the success marker:\n{result.stdout[:2000]}"
