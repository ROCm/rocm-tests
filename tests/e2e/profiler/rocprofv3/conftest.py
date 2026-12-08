# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""conftest.py -- Fixtures for tests/e2e/profiler/rocprofv3/.

- ``trace_workload``: compiles ``src/trace_work.cpp`` once per session.
- ``rocprofv3``: ``<rock_dir>/bin/rocprofv3`` on the node that runs the test; setup fails when it is missing.
"""

from __future__ import annotations

import shlex

import pytest

_SRC = "tests/e2e/profiler/rocprofv3/src/trace_work.cpp"
_SUBDIR = "profiler/rocprofv3"


@pytest.fixture(scope="session")
def trace_workload(compile_binary) -> str:
    """Compile the HIP allocate, copy, and launch workload."""
    return compile_binary(src=_SRC, output_name="trace_work", subdir=_SUBDIR)


@pytest.fixture
def rocprofv3(target_executor, rock_dir: str) -> str:
    """Return ``<rock_dir>/bin/rocprofv3``; fail setup when it is not there."""
    path = f"{rock_dir}/bin/rocprofv3"
    if not target_executor.run(f"test -x {shlex.quote(path)}", timeout=60.0).ok:
        pytest.fail(f"rocprofv3 is missing or not executable: {path}")
    return path
