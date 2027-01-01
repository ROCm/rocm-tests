# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Build fixture for the ROCgdb kernel-printf tests."""

from __future__ import annotations

import pytest

from tests.e2e.system_tools.rocgdb_hostcall._constants import AREA


@pytest.fixture(scope="session")
def hostcall_printf_binary(compile_binary) -> str:
    """Build the kernel-printf program with debug info, so ROCgdb can stop on its printf line."""
    return compile_binary(
        src=f"{AREA}/src/hostcall_printf.hip",
        output_name="hostcall_printf",
        opt="-O0",
        extra_flags=["-g"],
        subdir="rocgdb_hostcall",
    )
