# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Compile and run std::array HIP samples with hipcc.

Two sources are built at C++11, C++14, C++17, and C++20 with hipcc defaults.
The last line with ``Success!``, ``failure`` or ``Error`` in stdout+stderr decides
each case; a line before the first such line fails it. The exit code is not checked.

``array.hip`` comes from llvm-test-suite ``External/HIP`` at the latest default
branch, refreshed each session. ``array_kernels.hip`` is the AMD device-code sample.

Directory profile ``tests/e2e/compiler`` injects ``hw.gpu``,
``layer.runtime``, ``ci.nightly``, ``e2e.stack``, and ``os.linux``.
``runtime.*`` is declared on the test.
"""

from __future__ import annotations

import re

import pytest

_SOURCES = ("array", "array_kernels")
_STANDARDS = ("c++11", "c++14", "c++17", "c++20")
_RESULT_RE = re.compile(r"(Success!|failure|Error)")


def _verdict(output: str) -> tuple[bool, str]:
    """Return (passed, reason) from the last result line."""
    status = None
    for line in output.splitlines():
        match = _RESULT_RE.search(line)
        if match:
            status = match.group(1) == "Success!"
        elif status is None:
            return False, f"output line before any result line: {line!r}"
    if status is None:
        return False, "no Success!/failure/Error line"
    return status, "" if status else "last result line is failure/Error"


@pytest.mark.runtime.fast
@pytest.mark.parametrize("source", _SOURCES)
@pytest.mark.parametrize("std", _STANDARDS)
def test_hipcc_std_array(source: str, std: str, hipcc_std_array_binary, hipcc_std_array_run):
    """Run one std::array sample at one C++ standard and check its result line."""
    binary, build_error = hipcc_std_array_binary
    assert binary, f"{source} -std={std} build failed:\n{build_error[-2000:]}"
    output = hipcc_std_array_run(binary)
    passed, reason = _verdict(output)
    assert passed, f"{source} -std={std}: {reason}\n{output[:2000]}"
