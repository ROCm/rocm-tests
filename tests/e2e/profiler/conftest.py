# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""conftest.py -- Build and node fixtures for tests/e2e/profiler/ and its sub-areas.

- ``_profiler_build_dir``: builds every program of ``src/CMakeLists.txt`` once per session (needs ``--gpu-arch``); a
  program that fails to compile is left out (the cases that need it fail, the others run).
- ``profiler_subarea``: ``None`` here; a sub-area's ``conftest.py`` overrides it with a ``SubArea`` (``_subarea.py``,
  ``README.md``), which makes ``profiler_ctx`` and ``run_case`` use the sub-area's modules, known defects, staged
  directories, forwarded variables and own programs.
- ``profiler_ctx``: the case's context: node helper staged on the execution node, a fresh work directory there (removed
  afterwards unless ROCM_TEST_PROFILER_KEEP_OUTPUTS=1), the staged ``src/`` directory (and the sub-area's directories),
  the case's programs, the hardware-profile loader; a GPU-idle precheck runs first.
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
from tests.e2e.profiler._constants import BUILD_SENTINEL, BUILD_SUBDIR, FORWARDED_ENV, SRC_DIR, ProfilerCase
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler._subarea import SubArea, find_programs

AREA_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = AREA_DIR.parents[2]


@pytest.fixture(scope="session")
def _profiler_build_dir(cmake_build_dir, gpu_arch: str | None, require_gpu_arch_for) -> str:
    """Build the profiler test programs (HIP kernels; pass ``--gpu-arch``); absolute path of the build directory."""
    require_gpu_arch_for("profiler")
    build = cmake_build_dir(
        src=SRC_DIR,
        subdir=BUILD_SUBDIR,
        gpu_arch=gpu_arch,
        compiler_mode="cxx_hip",
        label="profiler",
        sync_dirs=[SRC_DIR],
        artifact=BUILD_SENTINEL,
        tolerate_build_failure=True,
    )
    # local builds return a path relative to the repository; the cases run programs from their own directories
    return os.path.abspath(build)


@pytest.fixture(scope="session")
def _profiler_subarea_builds(cmake_build_dir, gpu_arch: str | None, require_gpu_arch_for):
    """Builder of sub-area CMake projects (``SubArea.cmake``), one build per sub-area and session."""
    built: dict[str, str] = {}

    def _build(sub: SubArea) -> str:
        if sub.name not in built:
            require_gpu_arch_for(f"profiler/{sub.name}")
            src = sub.cmake_src(REPO_ROOT)
            built[sub.name] = os.path.abspath(
                cmake_build_dir(
                    src=src,
                    subdir=f"{BUILD_SUBDIR}_{sub.name}",
                    gpu_arch=gpu_arch,
                    compiler_mode="cxx_hip",
                    label=f"profiler/{sub.name}",
                    sync_dirs=[src],
                    artifact=sub.cmake_artifact,
                    tolerate_build_failure=True,  # like the shared build: a program that fails fails only its cases
                )
            )
        return built[sub.name]

    return _build


def _ld_library_path(ld_path: dict, rock_dir: str) -> str:
    """rock_dir/lib and rock_dir/lib/llvm/lib first (the thread-trace decoder and compiler runtime live there), then the
    inherited entries."""
    return library_path(rock_dir, ld_path["LD_LIBRARY_PATH"])


@pytest.fixture(scope="session")
def profiler_subarea() -> SubArea | None:
    """The sub-area of the running test; sub-area conftest files override this fixture."""
    return None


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


BUILD_TOOLS = (
    ("cmake on PATH", "command -v cmake >/dev/null"),
    (
        "the ROCm clang++",
        "test -x {r}/lib/llvm/bin/clang++ || test -x {r}/llvm/bin/clang++ || test -x {r}/bin/amdclang++",
    ),
    (
        "HIP's CMake packages ({r}/lib/cmake/hip, {r}/lib/cmake/hip-lang: the ROCm development package)",
        "test -f {r}/lib/cmake/hip/hip-config.cmake && test -f {r}/lib/cmake/hip-lang/hip-lang-config.cmake",
    ),
)


def missing_build_tools(node: ProfilerNode) -> list[str]:
    """What the CMake build of the test programs needs and the node lacks (``BUILD_TOOLS``)."""
    r = join([node.rock_dir])
    return [what.format(r=node.rock_dir) for what, test in BUILD_TOOLS if not node.sh(test.format(r=r)).ok]


def require_build_tools(node: ProfilerNode) -> None:
    """A case with programs needs the build tools on the node; without them (a framework image with the runtime-only
    ROCm and no cmake) it is BLOCKED: a missing tool is a precondition of the node, not a platform the case does not
    apply to."""
    missing = missing_build_tools(node)
    if missing:
        pytest.skip(f"BLOCKED: the case's test programs cannot be built on this node: no {'; no '.join(missing)}")


@pytest.fixture
def profiler_ctx(
    request,
    case: ProfilerCase,
    profiler_subarea: SubArea | None,
    target_executor,
    rock_dir: str,
    ld_path: dict,
    framework_config,
    run_ctx,
    built_binary,
):
    """Context of one profiler case; removes the node work directory afterwards."""
    sub = profiler_subarea
    log_dir = (
        pathlib.Path(framework_config.framework.artifact_dir) / "profiler" / re.sub(r"[^\w.-]+", "_", request.node.name)
    )
    forwarded = (*FORWARDED_ENV, *(sub.forward_env if sub else ()))
    extra = {k: os.environ[k] for k in forwarded if k in os.environ}
    node = ProfilerNode(
        target_executor,
        rock_dir=rock_dir,
        ld_library_path=_ld_library_path(ld_path, rock_dir),
        log_dir=log_dir,
        extra_env=extra,
    )
    if case.attach:
        require_ptrace(node)
    binaries: dict[str, str] = {}
    build_dir = None
    if case.binaries or case.optional:
        require_build_tools(node)
        build_dir = request.getfixturevalue("_profiler_build_dir")
        builds = [build_dir]
        if sub and sub.cmake:
            builds.insert(0, request.getfixturevalue("_profiler_subarea_builds")(sub))
        binaries = find_programs((*case.binaries, *case.optional), builds, lambda p: node.sh(f"test -f {join([p])}").ok)
        for b in case.binaries:
            if b not in binaries:
                built_binary(os.path.join(builds[-1], b), b)  # fails the test: a required program was not built
    src = stage_dir(target_executor, AREA_DIR / "src")
    staged = {d: stage_dir(target_executor, sub.directory / d) for d in sub.stage} if sub else {}
    cache_dir = pathlib.Path(framework_config.framework.artifact_dir).parent / "profiler-cache"
    session = hw_profile.session_key(run_ctx.run_id)
    idle_before = gpu_idle.precheck(node)  # before the work directory: its skip would leave the directory behind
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
        subarea=sub,
        staged=staged,
        build_dir=build_dir,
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
