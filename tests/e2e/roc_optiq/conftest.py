# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
conftest.py -- Build fixtures for tests/e2e/roc_optiq/.

Clones roc-optiq, injects the C++ test stubs, and builds the
``roc-optiq-tests`` target once per session using the framework's
remote-aware ``external_build`` and ``cmake_build_dir`` fixtures so the
build runs on the same node that will execute the test (local or SSH).

Prerequisites:
    Install the required system packages before running (once per node):

        pytest ... --pre-install pkg=cmake,build-essential,xvfb,libgl1-mesa-dev,libvulkan-dev,libglfw3-dev,ninja-build
"""

from __future__ import annotations

import logging
import os
import pathlib
import re
import shlex
import shutil

import pytest

from framework.executors.background_process import _blocking_stream_run

logger = logging.getLogger(__name__)

_ROC_OPTIQ_URL = "https://github.com/ROCm/roc-optiq.git"
_ROC_OPTIQ_REF = "main"
_SUBDIR = "roc_optiq"
_TEST_BINARY_NAME = "roc-optiq-tests"

# Stub registry — stem → exact Register function name as declared in each .h file.
# Only the stubs required for this test (roc_optiq_tooltip_column_test) are listed.
# Additional test stubs will be added in future PRs.
_STUB_REGISTRY = [
    ("compute_metric_tooltip_column_test", "RegisterMetricTooltipColumnTests"),
]
_STUB_STEMS = [stem for stem, _ in _STUB_REGISTRY]

# Real C++ stub sources shipped alongside this test area.
_TESTSTUB_DIR = pathlib.Path(__file__).resolve().parent / "testlib"


# ---------------------------------------------------------------------------
# Stub injection and header patching (run on coordinator; paths are
# repo-local so they work for both local and remote builds because
# external_build.clone_repo() returns a path valid on the build node and
# the stub copy is done via plain pathlib on the coordinator's local copy
# of the clone when cmake_executor is None, or via the executor otherwise).
# ---------------------------------------------------------------------------


def _inject_stubs(repo_dir: pathlib.Path, cmake_executor, build_timeout: float) -> None:
    """Copy real C++ stubs from testlib/ into the clone and patch cmake/app_tests.

    When cmake_executor is None (local build) the clone lives on the coordinator
    and pathlib writes work directly.  When cmake_executor is set (remote build)
    the clone also lives on the remote node; we write file content via the executor.
    """
    stub_dir = _TESTSTUB_DIR
    if not stub_dir.is_dir():
        pytest.fail(
            f"roc_optiq: testlib directory not found at {stub_dir}. "
            "Ensure tests/e2e/roc_optiq/testlib/ is present in the rocm-tests repo."
        )

    repo_dir = pathlib.Path(repo_dir)
    test_src_dir = repo_dir / "src" / "app" / "test"
    app_tests_path = test_src_dir / "app_tests.cpp"
    cmake_lists_path = repo_dir / "CMakeLists.txt"

    # ── Step 1: Copy .h and .cpp for each stub ───────────────────────────────
    for stem in _STUB_STEMS:
        for ext in (".h", ".cpp"):
            src = stub_dir / f"{stem}{ext}"
            if not src.is_file():
                pytest.fail(f"roc_optiq: stub file missing: {src}")
            dest = test_src_dir / f"{stem}{ext}"
            if cmake_executor is None:
                # Local build — write directly.
                if not dest.is_file() or src.read_bytes() != dest.read_bytes():
                    shutil.copy2(str(src), str(dest))
                    logger.info("roc_optiq: copied stub %s%s", stem, ext)
                else:
                    logger.info("roc_optiq: stub up to date: %s%s", stem, ext)
            else:
                # Remote build — write content via executor.
                content = src.read_text(encoding="utf-8")
                dest_q = shlex.quote(str(dest))
                result = cmake_executor.run(
                    f"cat > {dest_q} << 'ROCM_STUB_EOF'\n{content}\nROCM_STUB_EOF",
                    timeout=15.0,
                )
                if not result.ok:
                    pytest.fail(
                        f"roc_optiq: failed to copy stub {stem}{ext} to remote node "
                        f"(exit={result.exit_code}):\n{result.stderr[:500]}"
                    )
                logger.info("roc_optiq: synced stub %s%s to remote", stem, ext)

    # ── Step 2: Patch app_tests.cpp ──────────────────────────────────────────
    app_tests_content = app_tests_path.read_text(encoding="utf-8")
    for stem, func_name in _STUB_REGISTRY:
        include_line = f'#include "{stem}.h"'
        if func_name not in app_tests_content:
            anchor = '#include "rocprofvis_view_test_access.h"'
            if anchor in app_tests_content:
                app_tests_content = app_tests_content.replace(
                    anchor, anchor + f"\n{include_line}", 1
                )
            else:
                app_tests_content += f"\n{include_line}\n"
            logger.info("roc_optiq: app_tests.cpp: added #include for %s", stem)

        if func_name + "(e)" not in app_tests_content:
            if app_tests_content.rstrip().endswith("}"):
                app_tests_content = (
                    app_tests_content.rstrip()[:-1].rstrip() + f"\n    {func_name}(e);\n}}\n"
                )
            else:
                app_tests_content += f"\n// {func_name} called via stub\n"
            logger.info("roc_optiq: app_tests.cpp: added Register call for %s", stem)

    app_tests_path.write_text(app_tests_content, encoding="utf-8")

    # ── Step 3: Patch CMakeLists.txt ─────────────────────────────────────────
    cmake_content = cmake_lists_path.read_text(encoding="utf-8")
    missing_cpps = [
        f"src/app/test/{stem}.cpp"
        for stem in _STUB_STEMS
        if f"src/app/test/{stem}.cpp" not in cmake_content
    ]
    if not missing_cpps:
        logger.info("roc_optiq: CMakeLists.txt already has all stub .cpp files")
    else:
        extra = " ".join(missing_cpps)
        cmake_anchors = [
            "src/app/test/compute_kernel_sol_table_test.cpp)",
            "src/app/test/compute_summary_sol_table_test.cpp)",
            "src/app/test/compute_theme_font_scaling_test.cpp)",
            "src/app/test/compute_metric_tooltip_column_test.cpp)",
            "src/app/test/compute_table_view_full_coverage.cpp)",
            "src/app/test/optiq_welcome_test.cpp)",
            "src/app/test/app_tests.cpp)",
        ]
        patched = False
        for anchor in cmake_anchors:
            if anchor in cmake_content:
                new_anchor = anchor.rstrip(")") + " " + extra + ")"
                cmake_content = cmake_content.replace(anchor, new_anchor, 1)
                cmake_lists_path.write_text(cmake_content, encoding="utf-8")
                logger.info("roc_optiq: CMakeLists.txt patched (anchor: %s)", anchor)
                patched = True
                break
        if not patched:
            # Could not locate any known anchor — the build will fail to include
            # the custom test sources and must be treated as a hard failure.
            pytest.fail(
                "roc_optiq: could not locate a known add_executable anchor in "
                "CMakeLists.txt to register stub .cpp files. "
                "The upstream CMakeLists.txt layout may have changed; update "
                "cmake_anchors in conftest.py._inject_stubs()."
            )

    # ── Steps 4 & 5: always run — independent of whether cmake needed patching ──
    _patch_view_test_access_h(repo_dir)
    _patch_notification_manager_h(repo_dir)
    _patch_test_main_cpp(repo_dir)


def _patch_view_test_access_h(repo_dir: pathlib.Path) -> None:
    """Patch rocprofvis_view_test_access.h with the four additions required by
    the custom test stubs.

    Patches applied (all idempotent):
      4a. MetricColumnCount() in KernelMetricTableTestPeer
      4b. Pin() in ComputeTableViewTestPeer (next to Unpin)
      4c. NotificationManagerTestPeer struct + notification_manager.h include
      4e. SolTablePtr / SolTableClientId in ComputeKernelDetailsViewTestPeer
    """
    access_path = pathlib.Path(repo_dir) / "src" / "view" / "test" / "rocprofvis_view_test_access.h"
    if not access_path.is_file():
        logger.warning("roc_optiq: rocprofvis_view_test_access.h not found — skipping patches")
        return

    # Restore to git state so stale patches from a previous run do not accumulate.
    # Uses _blocking_stream_run (local-only; patches are always applied on the
    # coordinator before the build script uploads them to the remote node).
    repo_dir_abs = str(pathlib.Path(repo_dir).resolve())
    rel_path = access_path.relative_to(repo_dir_abs)
    _blocking_stream_run(
        command=f"git checkout -- {shlex.quote(str(rel_path))}",
        env=os.environ.copy(),
        cwd=repo_dir_abs,
        timeout=30.0,
        stream_stdout=False,
        stream_stderr=False,
        log_path=None,
    )

    content = access_path.read_text(encoding="utf-8")

    # ── 4a: MetricColumnCount ────────────────────────────────────────────────
    if "MetricColumnCount" not in content:
        old = "    int SortOrder() const { return v.m_sort_order; }"
        new = (
            "    int    SortOrder()         const { return v.m_sort_order; }\n"
            "    size_t MetricColumnCount() const { return v.m_metrics_params.size(); }"
        )
        content = content.replace(old, new, 1)
        logger.info("roc_optiq: view_test_access.h: added MetricColumnCount()")

    # ── 4b: Pin() next to Unpin() in ComputeTableViewTestPeer ───────────────
    wrong_pin = (
        "\n    void Pin(const MetricId& metric_id)\n"
        "    {\n"
        "        v.m_pinned_metrics.insert(metric_id);\n"
        "        v.m_pinned_metric_table.RefillTable(v.m_pinned_metrics);\n"
        "    }"
    )
    if wrong_pin in content and "m_sort_column_index" in content:
        kernel_peer_end = content.find("struct ComputeTableViewTestPeer")
        wrong_pos = content.find(wrong_pin)
        if 0 <= wrong_pos < kernel_peer_end:
            content = content.replace(wrong_pin, "", 1)
            logger.info("roc_optiq: view_test_access.h: removed misplaced Pin()")

    unpin = (
        "    void Unpin(const MetricId& id)\n"
        "    {\n"
        "        v.m_pinned_metrics.erase(id);\n"
        "        v.m_pinned_metric_table.RefillTable(v.m_pinned_metrics);\n"
        "    }"
    )
    correct_pin = (
        "    void Pin(const MetricId& metric_id)\n"
        "    {\n"
        "        v.m_pinned_metrics.insert(metric_id);\n"
        "        v.m_pinned_metric_table.RefillTable(v.m_pinned_metrics);\n"
        "    }"
    )
    if "void Pin(" not in content:
        if unpin in content:
            content = content.replace(unpin, unpin + "\n" + correct_pin, 1)
            logger.info("roc_optiq: view_test_access.h: added Pin()")
        else:
            logger.warning("roc_optiq: view_test_access.h: Unpin() anchor not found — Pin() not added")

    # ── 4c: NotificationManagerTestPeer struct + include ────────────────────
    if "rocprofvis_notification_manager.h" not in content:
        note_inc_anchor = '#include "widgets/rocprofvis_tab_container.h"'
        if note_inc_anchor in content:
            content = content.replace(
                note_inc_anchor,
                '#include "widgets/rocprofvis_notification_manager.h"\n' + note_inc_anchor,
                1,
            )
            logger.info("roc_optiq: view_test_access.h: added notification_manager include")

    if "NotificationManagerTestPeer" not in content:
        peer_block = (
            "\nstruct NotificationManagerTestPeer\n"
            "{\n"
            "    NotificationManager& v;\n"
            "    size_t Count() const { return v.m_notifications.size(); }\n"
            "    void   ClearAll() { v.ClearAll(); }\n"
            "    bool HasMessageContaining(const std::string& needle) const\n"
            "    {\n"
            "        for(const auto& note : v.m_notifications)\n"
            "            if(note.message.find(needle) != std::string::npos) return true;\n"
            "        return false;\n"
            "    }\n"
            "};\n"
        )
        ns_close = "}  // namespace View"
        if ns_close in content:
            content = content.replace(ns_close, peer_block + "\n" + ns_close, 1)
            logger.info("roc_optiq: view_test_access.h: added NotificationManagerTestPeer")
        else:
            logger.warning("roc_optiq: view_test_access.h: namespace-close anchor not found")

    # ── 4e: SolTablePtr / SolTableClientId ──────────────────────────────────
    if "SolTableClientId" not in content:
        kd_anchor = (
            "    KernelMetricTable* KernelMetricTablePtr() const "
            "{ return v.m_kernel_metric_table.get(); }"
        )
        if kd_anchor in content:
            content = content.replace(
                kd_anchor,
                kd_anchor
                + "\n    MetricTableWidget* SolTablePtr() const { return v.m_sol_table.get(); }\n"
                + "    uint64_t SolTableClientId() const\n"
                + "    { return v.m_sol_table ? v.m_sol_table->GetClientId() : 0; }",
                1,
            )
            logger.info("roc_optiq: view_test_access.h: added SolTablePtr/SolTableClientId")

    access_path.write_text(content, encoding="utf-8")


def _patch_notification_manager_h(repo_dir: pathlib.Path) -> None:
    """Add 'friend struct NotificationManagerTestPeer' to rocprofvis_notification_manager.h.

    Tries three strategies (exact anchor → regex → class-close fallback) so
    the patch survives upstream reformatting.
    """
    note_mgr_path = (
        pathlib.Path(repo_dir) / "src" / "view" / "src" / "widgets" / "rocprofvis_notification_manager.h"
    )
    if not note_mgr_path.is_file():
        logger.warning("roc_optiq: rocprofvis_notification_manager.h not found — skipping")
        return

    content = note_mgr_path.read_text(encoding="utf-8")
    if "friend struct NotificationManagerTestPeer" in content:
        logger.info("roc_optiq: notification_manager.h: friend already present")
        return

    friend_line = "\n    friend struct NotificationManagerTestPeer;"
    patched = False

    exact_anchor = "    uint64_t                 m_next_uid;"
    if exact_anchor in content:
        content = content.replace(exact_anchor, exact_anchor + "\n" + friend_line, 1)
        patched = True
        logger.info("roc_optiq: notification_manager.h: added friend (exact anchor)")

    if not patched:
        m = re.search(r"(^[ \t]*uint64_t\s+m_next_uid\s*;[ \t]*$)", content, re.MULTILINE)
        if m:
            content = content[: m.end()] + "\n" + friend_line + content[m.end() :]
            patched = True
            logger.info("roc_optiq: notification_manager.h: added friend (regex)")

    if not patched:
        m = re.search(r"(class\s+NotificationManager\b.*?)(\n\};)", content, re.DOTALL)
        if m:
            content = content[: m.start(2)] + friend_line + content[m.start(2) :]
            patched = True
            logger.info("roc_optiq: notification_manager.h: added friend (class-close fallback)")

    if patched:
        note_mgr_path.write_text(content, encoding="utf-8")
    else:
        logger.warning("roc_optiq: notification_manager.h: could not add friend — build may fail")


def _patch_test_main_cpp(repo_dir: pathlib.Path) -> None:
    """Patch test_main.cpp to add --test-name filter support and suppress [UNKNOWN] lines."""
    test_main_path = pathlib.Path(repo_dir) / "src" / "app" / "test" / "test_main.cpp"
    if not test_main_path.is_file():
        logger.warning("roc_optiq: test_main.cpp not found — skipping patch")
        return

    content = test_main_path.read_text(encoding="utf-8")

    if '"test-name"' not in content:
        old_opt = (
            '    result &= cli_parser.AddOption(\n'
            '        "t", "run-tests",\n'
            '        "Run all registered UI tests headlessly, print results, and exit", false);'
        )
        new_opt = (
            '    result &= cli_parser.AddOption(\n'
            '        "t", "run-tests",\n'
            '        "Run all registered UI tests headlessly, print results, and exit", false);\n'
            '    result &= cli_parser.AddOption(\n'
            '        "n", "test-name",\n'
            '        "Run only the named test (category/name or just name)", true);'
        )
        if old_opt not in content:
            logger.warning("roc_optiq: test_main.cpp: run-tests anchor not found — skipping --test-name patch")
        else:
            content = content.replace(old_opt, new_opt, 1)

            old_queue = (
                '                            ImGuiTestEngine_QueueTests(\n'
                '                                engine, ImGuiTestGroup_Tests, nullptr,\n'
                '                                ImGuiTestRunFlags_RunFromCommandLine);'
            )
            new_queue = (
                '                            const char* name_filter = nullptr;\n'
                '                            std::string filter_str;\n'
                '                            if(cli_parser.WasOptionFound("test-name") &&\n'
                '                               !cli_parser.GetOptionValue("test-name").empty())\n'
                '                            {\n'
                '                                filter_str = cli_parser.GetOptionValue("test-name");\n'
                '                                name_filter = filter_str.c_str();\n'
                '                            }\n'
                '                            ImGuiTestEngine_QueueTests(\n'
                '                                engine, ImGuiTestGroup_Tests, name_filter,\n'
                '                                ImGuiTestRunFlags_RunFromCommandLine);'
            )
            if old_queue not in content:
                logger.warning("roc_optiq: test_main.cpp: QueueTests anchor not found — --test-name not wired")
            else:
                content = content.replace(old_queue, new_queue, 1)
            test_main_path.write_text(content, encoding="utf-8")
            logger.info("roc_optiq: test_main.cpp: added --test-name filter")
    else:
        logger.info("roc_optiq: test_main.cpp: --test-name already present")

    # Suppress [UNKNOWN] lines (idempotent).
    content = test_main_path.read_text(encoding="utf-8")
    old_print = (
        '                                std::cout << "  [" << status << "] " << test->Category\n'
        '                                          << "/" << test->Name << "\\n";'
    )
    new_print = (
        '                                if(strcmp(status, "UNKNOWN") != 0)\n'
        '                                    std::cout << "  [" << status << "] " << test->Category\n'
        '                                              << "/" << test->Name << "\\n";'
    )
    if old_print in content:
        content = content.replace(old_print, new_print, 1)
        test_main_path.write_text(content, encoding="utf-8")
        logger.info("roc_optiq: test_main.cpp: suppressed [UNKNOWN] lines")


# Shell script that initializes submodules, then configures and builds
# roc-optiq-tests.  Runs on whatever node cmake_executor points to — the
# remote GPU host when --remote-node is set, the coordinator otherwise.
# Written as a single script so both steps share the same remote invocation.
#
# Non-UTF-8 bytes in cmake output (e.g. 0x97 em-dash from some thirdparty
# CMakeLists) are suppressed by setting LC_ALL=C before cmake runs.
_BUILD_SCRIPT = r"""
set -eu
LC_ALL=C
export LC_ALL

# Submodules (spdlog, catch2, glfw, yaml-cpp, imgui, imgui_test_engine …).
# external_build.clone_repo() does not init submodules — do it here so the
# same remote invocation handles both steps.
echo "roc_optiq: git submodule update --init --recursive"
git -C "${SRC}" submodule update --init --recursive

mkdir -p "${BUILD}"
echo "roc_optiq: cmake configure"
cmake \
  -DCMAKE_BUILD_TYPE=Debug \
  -DBUILD_TESTING=ON \
  -DROCPROFVIS_ENABLE_UI_TESTS=ON \
  -DGLFW_LINK_STATIC=ON \
  -DROCM_PATH="${ROCK}" \
  -DCMAKE_PREFIX_PATH="${ROCK}" \
  -S "${SRC}" -B "${BUILD}"

echo "roc_optiq: cmake build"
cmake --build "${BUILD}" --target "${TARGET}" --parallel "${JOBS}"
"""


def _run_build(cmd: str, *, cmake_executor, timeout: float, log_path: str) -> None:
    """Run the build script on the correct node.

    Mirrors the RAJA conftest pattern: ``cmake_executor.run()`` when a remote
    node is configured, ``_blocking_stream_run()`` locally.  Never calls
    ``subprocess.run`` directly so the same code works for both endpoints.
    """
    logger.info("roc_optiq: build -> %s", log_path)
    if cmake_executor is not None:
        result = cmake_executor.run(cmd, timeout=timeout, stream=True)
        if not result.ok:
            pytest.fail(
                f"roc_optiq: build failed on remote (exit={result.exit_code}):\n"
                f"stdout: {result.stdout[-4000:]}\nstderr: {result.stderr[-2000:]}"
            )
        return

    result = _blocking_stream_run(
        command=cmd,
        env=os.environ.copy(),
        cwd=None,
        timeout=timeout,
        stream_stdout=True,
        stream_stderr=True,
        log_path=log_path,
    )
    if not result.ok:
        pytest.fail(
            f"roc_optiq: build failed locally (exit={result.exit_code}). Log: {log_path}\n"
            f"stdout: {result.stdout[-4000:]}\nstderr: {result.stderr[-2000:]}"
        )


# ---------------------------------------------------------------------------
# Session-scoped fixture — uses framework remote-aware build fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def roc_optiq_build(
    compiler_build_dir,
    framework_config,
    external_build,
    cmake_executor,
    rock_dir: str,
) -> dict:
    """Clone, patch, and build roc-optiq-tests once per session.

    Follows the RAJA conftest pattern: ``external_build.clone_repo()`` for
    remote-aware cloning, then a single shell script run via
    ``cmake_executor.run()`` (remote) or ``_blocking_stream_run()`` (local)
    for submodule init + cmake configure + cmake build.  No ``subprocess.run``
    is called directly, so the fixture works identically on the coordinator
    (local) and on a remote GPU fleet node (SSH executor).

    Prerequisites — install once per node with ``--pre-install``:

        pytest ... --pre-install pkg=cmake,build-essential,xvfb,\\
            libgl1-mesa-dev,libvulkan-dev,libglfw3-dev,ninja-build

    Returns a dict with keys:
        ``build_dir`` (str): directory containing the roc-optiq-tests binary.
        ``repo_dir``  (str): root of the cloned roc-optiq source tree.
        ``rocm_dir``  (str): resolved ROCm install path.
    """
    from framework.builder.binary_builder import resolve_parallel_jobs

    build_timeout = float(framework_config.therock.build_timeout_secs)

    # clone_repo() clones on the remote host when cmake_executor is set,
    # locally otherwise.  Returns a path valid on whichever node runs the build.
    logger.info(
        "roc_optiq: cloning %s @ %s (first run: ~1 min)",
        _ROC_OPTIQ_URL,
        _ROC_OPTIQ_REF,
    )
    repo_dir = external_build.clone_repo(
        _ROC_OPTIQ_URL,
        f"{_SUBDIR}/roc-optiq",
        ref=_ROC_OPTIQ_REF,
        timeout=build_timeout,
    )

    if cmake_executor is not None and hasattr(cmake_executor, "workspace_path_for"):
        repo_dir_str = str(cmake_executor.workspace_path_for(repo_dir))
    else:
        repo_dir_str = str(pathlib.Path(repo_dir).resolve())

    logger.info("roc_optiq: clone ready at %s", repo_dir_str)

    logger.info("roc_optiq: injecting C++ test stubs")
    _inject_stubs(pathlib.Path(repo_dir_str), cmake_executor, build_timeout)

    build_dir = str(pathlib.Path(compiler_build_dir).resolve() / _SUBDIR / "build")
    jobs = resolve_parallel_jobs(remote_executor=cmake_executor)
    log_dir = os.path.join(framework_config.framework.artifact_dir, "roc_optiq")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "roc-optiq-build.log")

    cmd = (
        f"env SRC={shlex.quote(repo_dir_str)} BUILD={shlex.quote(build_dir)} "
        f"ROCK={shlex.quote(rock_dir)} TARGET={shlex.quote(_TEST_BINARY_NAME)} "
        f"JOBS={jobs} "
        f"bash -lc {shlex.quote(_BUILD_SCRIPT)}"
    )
    logger.info("roc_optiq: running submodule init + cmake configure + build")
    _run_build(cmd, cmake_executor=cmake_executor, timeout=build_timeout, log_path=log_path)

    return {"build_dir": build_dir, "repo_dir": repo_dir_str, "rocm_dir": rock_dir}
