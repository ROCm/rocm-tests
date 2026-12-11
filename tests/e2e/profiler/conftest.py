# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""conftest.py -- Build and node fixtures for tests/e2e/profiler/.

- ``_profiler_build_dir``: builds every program of ``src/CMakeLists.txt`` once per session (needs ``--gpu-arch``).
- ``profiler_ctx``: the case's context: node helper staged on the execution node, a fresh work directory there (removed
  afterwards unless ROCM_TEST_PROFILER_KEEP_OUTPUTS=1), the staged ``src/`` directory, the case's programs, the
  hardware-profile loader; a GPU-idle precheck runs first.
- ``_profiler_stacks``: once per session, before the first case, gdb is provisioned through the framework's OS_DEPS
  (never fails or skips a test) and a self-test takes one backtrace of a sleeping child on the node
  (``tests/common/profiler/stack_capture.py``); ``profiler_stacks_available`` (yes, or no with the reason) is a session
  property and a session-end section, and the reason reaches every "stack not captured" note on the node.
- ``_profiler_trace_processor``: once per session the pinned Perfetto trace processor is provisioned on the node
  (``tests/common/profiler/node_setup.py``; never fails or skips a test); ``profiler_trace_processor`` (yes with the
  path, or no with the reason) is a session property and a session-end section, and every case's node gets the path
  in ROCM_TEST_PROFILER_TRACE_PROCESSOR. Without it the Perfetto checks are INCONCLUSIVE, never PASS.
- ``_profiler_pre_slot``: the session setup above and, for a case with programs, the build run before the case's GPU
  slot is taken (``pytest_collection_modifyitems`` puts the fixture first), on the framework's session executor of the
  node (local mode: the framework's CPU executor); with --no-gpu or --container-mode they wait for the case's own
  executor.
"""

from __future__ import annotations

import logging
import os
import pathlib
import re

import pytest

from framework.executors.executor_group import NodeExecutorGroup
from tests.common.profiler import gpu_idle, hw_profile, node_setup, stack_capture
from tests.common.profiler.command import join
from tests.common.profiler.node import ProfilerNode, library_path, stage_dir
from tests.common.profiler.risky import require_risky_allowed
from tests.common.profiler.verdict import NOT_REPRODUCED_TITLE, not_reproduced_rows
from tests.e2e.profiler._constants import (
    BUILD_SUBDIR,
    FORWARDED_ENV,
    SRC_DIR,
    ProfilerCase,
)
from tests.e2e.profiler._context import CaseContext

STACKS_KEY = pytest.StashKey[dict]()
STACKS_TITLE = "Profiler stacks (gdb self-test on the execution node)"
TP_KEY = pytest.StashKey[dict]()
TP_TITLE = "Profiler trace processor (Perfetto, on the execution node)"
logger = logging.getLogger("rocm.test")


@pytest.fixture(scope="session")
def _profiler_stacks() -> dict:
    """The session's stack-capture answer (``stack_capture_check``), filled by the first case."""
    return {}


def stacks_property(st: dict) -> str:
    """'yes', or 'no: <reason>'."""
    return st["available"] if not st.get("reason") else f"{st['available']}: {st['reason']}"


def stack_capture_check(request, node: ProfilerNode, executor) -> None:
    """Once per session: gdb through OS_DEPS, then the self-test; records ``profiler_stacks_available``. Every case's
    node gets the reason (when stacks are not available) for its "stack not captured" notes.
    """
    st = request.getfixturevalue("_profiler_stacks")
    if not st:
        prov = stack_capture.ensure_gdb(executor)
        try:
            selftest = node.stacks_selftest()
        except (
            Exception,
            pytest.fail.Exception,
        ) as e:  # the self-test must not stop the case
            selftest = {
                "available": False,
                "reason": f"self-test did not run: {str(e).strip()[:200]}",
            }
        available, reason = stack_capture.stacks_status(prov, selftest)
        st.update(available=available, reason=reason, provision=prov, selftest=selftest)
        logger.info(
            "profiler_stacks_available=%s (gdb: %s; self-test: %s)",
            stacks_property(st),
            prov,
            selftest,
        )
        request.getfixturevalue("record_testsuite_property")("profiler_stacks_available", stacks_property(st))
        request.config.stash[STACKS_KEY] = st
        if reason:
            os.environ[stack_capture.STACKS_REASON_ENV] = reason
    if st.get("reason"):
        node.base_env[stack_capture.STACKS_REASON_ENV] = st["reason"]


@pytest.fixture(scope="session")
def _profiler_trace_processor() -> dict:
    """The session's trace-processor answer (``trace_processor_check``), filled by the first case."""
    return {}


def trace_processor_check(request, node: ProfilerNode) -> None:
    """Once per session: the pinned Perfetto trace processor on the node (downloads follow the framework's package
    policy); records ``profiler_trace_processor``. Every case's node gets the path."""
    tp = request.getfixturevalue("_profiler_trace_processor")
    if not tp:
        try:
            got = node.trace_processor(download=node_setup.tp_download_allowed())
        except (
            Exception,
            pytest.fail.Exception,
        ) as e:  # provisioning must not stop the case
            got = {
                "path": "",
                "reason": f"provisioning did not run: {str(e).strip()[:200]}",
            }
        tp.update(got, checked=True)
        logger.info("profiler_trace_processor=%s", node_setup.tp_property(tp))
        request.getfixturevalue("record_testsuite_property")("profiler_trace_processor", node_setup.tp_property(tp))
        request.config.stash[TP_KEY] = tp
        if tp.get("path"):
            os.environ[node_setup.TP_ENV] = tp["path"]
    if tp.get("path"):
        node.base_env[node_setup.TP_ENV] = tp["path"]


def node_setup_check(request, node: ProfilerNode, executor) -> None:
    """The once-per-session node setup: gdb and the stack self-test, then the trace processor."""
    stack_capture_check(request, node, executor)
    trace_processor_check(request, node)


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
    where the kernel refuses that (a container without CAP_SYS_PTRACE) the case is not applicable.
    """
    why = node.ptrace_denied()
    if why:
        pytest.skip(f"TEST PLATFORM: {why}")


@pytest.fixture(scope="session")
def _profiler_pre_slot_nodes() -> dict:
    """{sub-area name: the ProfilerNode of the pre-slot setup} (its helper is staged once per session)."""
    return {}


@pytest.fixture
def _profiler_pre_slot(
    request,
    case: ProfilerCase,
    rock_dir: str,
    ld_path: dict,
    framework_config,
    cmake_executor,
) -> None:
    """Before the case's GPU slot is taken: the session's node setup (gdb, stack self-test, trace processor) and, for a
    case with programs, the builds. ``pytest_collection_modifyitems`` puts this fixture first in the case's fixtures.
    """
    if case.risky:
        require_risky_allowed(case.id, case.description)
    ex = node_setup.setup_executor(request.config, cmake_executor)
    if ex is None:
        return
    nodes = request.getfixturevalue("_profiler_pre_slot_nodes")
    k = ""
    if k not in nodes:
        forwarded = (*FORWARDED_ENV, stack_capture.STACKS_REASON_ENV, node_setup.TP_ENV)
        nodes[k] = ProfilerNode(
            NodeExecutorGroup([ex]),
            rock_dir=rock_dir,
            ld_library_path=_ld_library_path(ld_path, rock_dir),
            log_dir=pathlib.Path(framework_config.framework.artifact_dir) / "profiler" / "_pre_slot",
            extra_env={k2: os.environ[k2] for k2 in forwarded if k2 in os.environ},
        )
    node = nodes[k]
    node_setup_check(request, node, ex)
    if case.binaries or case.optional:
        request.getfixturevalue("_profiler_build_dir")


def pytest_collection_modifyitems(items) -> None:
    """Every profiler case runs ``_profiler_pre_slot`` first: before the framework's fixtures take its GPU slot."""
    for item in items:
        names = getattr(item, "fixturenames", None)
        if names is not None and "profiler_ctx" in names and "_profiler_pre_slot" not in names:
            names.insert(0, "_profiler_pre_slot")


@pytest.fixture
def profiler_ctx(
    request,
    case: ProfilerCase,
    target_executor,
    rock_dir: str,
    ld_path: dict,
    framework_config,
    run_ctx,
    built_binary,
):
    """Context of one profiler case; removes the node work directory afterwards."""
    log_dir = (
        pathlib.Path(framework_config.framework.artifact_dir) / "profiler" / re.sub(r"[^\w.-]+", "_", request.node.name)
    )
    forwarded = (*FORWARDED_ENV, stack_capture.STACKS_REASON_ENV, node_setup.TP_ENV)
    extra = {k: os.environ[k] for k in forwarded if k in os.environ}
    node = ProfilerNode(
        target_executor,
        rock_dir=rock_dir,
        ld_library_path=_ld_library_path(ld_path, rock_dir),
        log_dir=log_dir,
        extra_env=extra,
    )
    node_setup_check(request, node, target_executor)  # done before the slot unless the setup had to wait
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
    """Session-end sections: the stack self-test's answer, the trace processor, and each profiler test whose case's
    known defects did not reproduce (report only)."""
    st = terminalreporter.config.stash.get(STACKS_KEY, None)
    if st:
        terminalreporter.section(STACKS_TITLE)
        terminalreporter.line(f"profiler_stacks_available={stacks_property(st)}")
        prov = st.get("provision") or {}
        terminalreporter.line(
            f"gdb: {'present' if prov.get('present') else 'missing'}"
            + (" (installed by OS_DEPS)" if prov.get("installed") else "")
            + f"; install policy {prov.get('policy', '?')}"
            + (f"; {prov['reason']}" if prov.get("reason") else "")
            + f"; {(st.get('selftest') or {}).get('context', '')}"
        )
    tp = terminalreporter.config.stash.get(TP_KEY, None)
    if tp:
        terminalreporter.section(TP_TITLE)
        terminalreporter.line(f"profiler_trace_processor={node_setup.tp_property(tp)}")
    rows = not_reproduced_rows(terminalreporter.stats)
    if rows:
        terminalreporter.section(NOT_REPRODUCED_TITLE)
        for nodeid, keys in rows:
            terminalreporter.line(f"{nodeid} -> {keys}")
