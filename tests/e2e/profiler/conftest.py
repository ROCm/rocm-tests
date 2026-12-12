# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""conftest.py -- Build and node fixtures for tests/e2e/profiler/.

- ``_profiler_build_dir``: builds every program of ``src/CMakeLists.txt`` once per session (needs ``--gpu-arch``).
- ``profiler_ctx``: the case's context: node helper staged on the execution node, a fresh work directory there (removed
  afterwards unless ROCM_TEST_PROFILER_KEEP_OUTPUTS=1), the staged ``src/`` directory, the case's programs, the
  hardware-profile loader; a GPU-idle precheck runs first.
"""

from __future__ import annotations

import os
import pathlib
import re

import pytest

from tests.common.profiler import gpu_idle, hw_profile
from tests.common.profiler.command import join
from tests.common.profiler.node import ProfilerNode, library_path, stage_dir
from tests.common.profiler.risky import require_risky_allowed
from tests.common.profiler.verdict import NOT_REPRODUCED_TITLE, not_reproduced_rows
from tests.e2e.profiler._constants import BUILD_SUBDIR, FORWARDED_ENV, SRC_DIR, ProfilerCase
from tests.e2e.profiler._context import CaseContext


@pytest.fixture(scope="session")
def _profiler_build_dir(cmake_build_dir, gpu_arch: str | None, require_gpu_arch_for) -> str:
    """Build the profiler test programs (HIP kernels; pass ``--gpu-arch``)."""
    require_gpu_arch_for("profiler")
    return cmake_build_dir(
        src=SRC_DIR,
        subdir=BUILD_SUBDIR,
        gpu_arch=gpu_arch,
        compiler_mode="cxx_hip",
        label="profiler",
        sync_dirs=[SRC_DIR],
        artifact="cu_mask_check",
    )


def _ld_library_path(ld_path: dict, rock_dir: str) -> str:
    """rock_dir/lib and rock_dir/lib/llvm/lib first (the thread-trace decoder and compiler runtime live there), then the
    inherited entries."""
    return library_path(rock_dir, ld_path["LD_LIBRARY_PATH"])


@pytest.fixture
def risky_gate(case: ProfilerCase) -> None:
    """Risky cases also need their id in ROCM_TEST_PROFILER_ALLOW_RISKY (checked before any other fixture)."""
    if case.risky:
        require_risky_allowed(case.id, case.description)


def require_ptrace(node: ProfilerNode) -> None:
    """An attach case needs a node where rocprofv3 --attach can ptrace a running process (probed once per test);
    where the kernel refuses that (a container without CAP_SYS_PTRACE) the case is not applicable."""
    why = node.ptrace_denied()
    if why:
        pytest.skip(f"TEST PLATFORM: {why}")


@pytest.fixture
def profiler_ctx(
    request, case: ProfilerCase, target_executor, rock_dir: str, ld_path: dict, framework_config, run_ctx, built_binary
):
    """Context of one profiler case; removes the node work directory afterwards."""
    log_dir = (
        pathlib.Path(framework_config.framework.artifact_dir) / "profiler" / re.sub(r"[^\w.-]+", "_", request.node.name)
    )
    extra = {k: os.environ[k] for k in FORWARDED_ENV if k in os.environ}
    node = ProfilerNode(
        target_executor,
        rock_dir=rock_dir,
        ld_library_path=_ld_library_path(ld_path, rock_dir),
        log_dir=log_dir,
        extra_env=extra,
    )
    if case.attach:
        require_ptrace(node)
    binaries = {}
    if case.binaries or case.optional:
        build = request.getfixturevalue("_profiler_build_dir")
        # local builds return a path relative to the repository; the cases run programs from their own directories
        binaries = {b: os.path.abspath(built_binary(os.path.join(build, b), b)) for b in case.binaries}
        for b in case.optional:
            path = os.path.abspath(os.path.join(build, b))
            if node.sh(f"test -f {join([path])}").ok:
                binaries[b] = path
    src = stage_dir(target_executor, pathlib.Path(__file__).resolve().parent / "src")
    cache_dir = pathlib.Path(framework_config.framework.artifact_dir).parent / "profiler-cache"
    session = hw_profile.session_key(run_ctx.run_id)
    idle_before = gpu_idle.precheck(node)  # may skip: before the work directory, which only teardown removes
    work = node.mkdtemp(case.id.split("_")[1])
    ctx = CaseContext(
        case=case,
        node=node,
        work=work,
        src=src,
        binaries=binaries,
        test_item=request.node,
        hw_loader=lambda: hw_profile.load(node, cache_dir, session),
        idle_before=idle_before,
    )
    yield ctx
    if not ctx.keep_outputs:
        node.sh(f"chmod -R u+rwX {join([work])} 2>/dev/null; rm -rf {join([work])}")


def pytest_terminal_summary(terminalreporter) -> None:
    """Session-end section: each profiler test whose case's known defects did not reproduce (report only)."""
    rows = not_reproduced_rows(terminalreporter.stats)
    if rows:
        terminalreporter.section(NOT_REPRODUCED_TITLE)
        for nodeid, keys in rows:
            terminalreporter.line(f"{nodeid} -> {keys}")
