# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""conftest.py -- Fixtures for tests/e2e/profiler/rocprof_sys/.

- ``attach_workload``: compiles ``src/attach_workload.cpp`` once per session.
- ``rocprof_sys_attach``: ``<rock_dir>/bin/rocprof-sys-attach``; fails when the attach stack is missing from the build.
"""

from __future__ import annotations

import shlex

import pytest

_SRC = "tests/e2e/profiler/rocprof_sys/src/attach_workload.cpp"
_SUBDIR = "profiler/rocprof_sys"
_ROCATTACH_LIB = "librocprofiler-sdk-rocattach.so"


@pytest.fixture(scope="session")
def attach_workload(compile_binary) -> str:
    """Compile the HIP transpose loop used as the attach target."""
    return compile_binary(src=_SRC, output_name="attach_workload", subdir=_SUBDIR)


@pytest.fixture
def rocprof_sys_attach(target_executor, rock_dir: str) -> str:
    """Return ``<rock_dir>/bin/rocprof-sys-attach``; fail when it or the rocattach library is absent."""
    tool = f"{rock_dir}/bin/rocprof-sys-attach"
    if not target_executor.run(f"test -x {shlex.quote(tool)}", timeout=60.0).ok:
        pytest.fail(f"rocprof-sys-attach is missing or not executable: {tool}")
    probe = f"find {shlex.quote(rock_dir + '/lib')} -name '{_ROCATTACH_LIB}*' | grep -q ."
    if not target_executor.run(probe, timeout=60.0).ok:
        pytest.fail(f"{_ROCATTACH_LIB} is missing under {rock_dir}/lib")
    return tool
