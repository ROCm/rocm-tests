# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
conftest.py -- Build fixtures for tests/e2e/roc_optiq/.

Clones the roc-optiq repository on the coordinator, injects the C++ test stubs,
configures via CMake with ROCPROFVIS_ENABLE_UI_TESTS=ON, and builds the
``roc-optiq-tests`` target once per session.

All clone/build steps run as local subprocess calls on the coordinator (this
machine) so the fixture can be session-scoped without conflicting with the
function-scoped ``target_executor``.  The GPU steps (rocprof-compute profile,
Xvfb UI test) run via ``target_executor`` inside the test function itself.
"""

from __future__ import annotations

import logging
import os
import pathlib
import re
import shlex
import shutil
import subprocess

import pytest

logger = logging.getLogger(__name__)

_ROC_OPTIQ_URL = "https://github.com/ROCm/roc-optiq.git"
_ROC_OPTIQ_REF = os.environ.get("ROCM_TEST_ROC_OPTIQ_REF", "main")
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

# System packages required for the cmake build.
_BUILD_DEPS = [
    "git", "cmake", "build-essential", "xvfb",
    "libgl1-mesa-dev", "libvulkan-dev", "libglfw3-dev",
    "python3", "ninja-build",
]


# ---------------------------------------------------------------------------
# Coordinator-side helpers (subprocess, not target_executor)
# ---------------------------------------------------------------------------

def _run(cmd: str, cwd: str = None, timeout: float = 1800.0) -> subprocess.CompletedProcess:
    """Run a shell command on the coordinator and return the CompletedProcess."""
    result = subprocess.run(
        cmd, shell=True, cwd=cwd,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        timeout=timeout,
    )
    # Decode bytes with replace so a non-UTF-8 byte in cmake/compiler output
    # (e.g. 0x97 em-dash from a dependency's CMakeLists) never crashes the runner.
    result.stdout = result.stdout.decode("utf-8", errors="replace")
    result.stderr = result.stderr.decode("utf-8", errors="replace")
    return result


def _run_or_fail(cmd: str, cwd: str = None, timeout: float = 1800.0, label: str = "") -> str:
    """Run a shell command; call pytest.fail on non-zero exit. Returns stdout."""
    result = _run(cmd, cwd=cwd, timeout=timeout)
    if result.returncode != 0:
        pytest.fail(
            f"roc_optiq: {label or cmd} failed (exit={result.returncode}):\n"
            f"stdout: {result.stdout[-2000:]}\nstderr: {result.stderr[-1000:]}"
        )
    return result.stdout


def _install_build_deps(build_timeout: float) -> None:
    """Install apt build deps on the coordinator if Xvfb is not already present."""
    if shutil.which("Xvfb"):
        logger.info("roc_optiq: build deps already present (Xvfb found)")
        return
    logger.info("roc_optiq: installing build deps via apt")
    sudo = "" if os.geteuid() == 0 else "sudo -n "
    pkgs = " ".join(_BUILD_DEPS)
    _run_or_fail(
        f"{sudo}apt-get update -qq && {sudo}apt-get install -y --no-install-recommends {pkgs}",
        timeout=build_timeout,
        label="apt-get install build deps",
    )


def _clone_and_submodules(dest: pathlib.Path, build_timeout: float) -> str:
    """Clone roc-optiq (or reuse an existing checkout) and init submodules.

    Returns the absolute path to the repo directory as a string.
    """
    repo_dir = dest

    if not (repo_dir / "CMakeLists.txt").is_file():
        logger.info("roc_optiq: cloning %s @ %s → %s", _ROC_OPTIQ_URL, _ROC_OPTIQ_REF, repo_dir)
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        _run_or_fail(
            f"git clone --branch {shlex.quote(_ROC_OPTIQ_REF)} --depth 1 "
            f"{_ROC_OPTIQ_URL} {shlex.quote(str(repo_dir))}",
            timeout=build_timeout,
            label="git clone roc-optiq",
        )
    else:
        logger.info("roc_optiq: existing checkout found at %s", repo_dir)

    logger.info("roc_optiq: initialising git submodules")
    _run_or_fail(
        "git submodule update --init --recursive",
        cwd=str(repo_dir),
        timeout=build_timeout,
        label="git submodule update",
    )
    return str(repo_dir)


def _inject_stubs(repo_dir: str, build_timeout: float) -> None:
    """Copy real C++ stubs from testlib/ into the clone and patch cmake/app_tests."""
    stub_dir = _TESTSTUB_DIR
    if not stub_dir.is_dir():
        pytest.fail(
            f"roc_optiq: testlib directory not found at {stub_dir}. "
            "Ensure tests/e2e/roc_optiq/testlib/ is present in the rocm-tests repo."
        )

    test_src_dir = pathlib.Path(repo_dir) / "src" / "app" / "test"
    app_tests_path = test_src_dir / "app_tests.cpp"
    cmake_lists_path = pathlib.Path(repo_dir) / "CMakeLists.txt"

    # ── Step 1: Copy .h and .cpp for each stub ───────────────────────────────
    for stem in _STUB_STEMS:
        for ext in (".h", ".cpp"):
            src = stub_dir / f"{stem}{ext}"
            if not src.is_file():
                pytest.fail(f"roc_optiq: stub file missing: {src}")
            dest = test_src_dir / f"{stem}{ext}"
            if not dest.is_file() or src.read_bytes() != dest.read_bytes():
                shutil.copy2(str(src), str(dest))
                logger.info("roc_optiq: copied stub %s%s", stem, ext)
            else:
                logger.info("roc_optiq: stub up to date: %s%s", stem, ext)

    # ── Step 2: Patch app_tests.cpp ──────────────────────────────────────────
    app_tests_content = app_tests_path.read_text(encoding="utf-8")
    for stem, func_name in _STUB_REGISTRY:
        include_line = f'#include "{stem}.h"'
        if func_name not in app_tests_content:
            # Insert include after the rocprofvis_view_test_access.h anchor, or append.
            anchor = '#include "rocprofvis_view_test_access.h"'
            if anchor in app_tests_content:
                app_tests_content = app_tests_content.replace(
                    anchor, anchor + f"\n{include_line}", 1
                )
            else:
                app_tests_content += f"\n{include_line}\n"
            logger.info("roc_optiq: app_tests.cpp: added #include for %s", stem)

        if func_name + "(e)" not in app_tests_content:
            # Insert Register call before the closing } of RegisterAppTests.
            if app_tests_content.rstrip().endswith("}"):
                app_tests_content = (
                    app_tests_content.rstrip()[:-1].rstrip()
                    + f"\n    {func_name}(e);\n}}\n"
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
            logger.warning(
                "roc_optiq: could not locate cmake anchor — build may miss custom sources"
            )

    # ── Steps 4 & 5: always run — independent of whether cmake needed patching ──
    _patch_view_test_access_h(repo_dir)
    _patch_notification_manager_h(repo_dir)
    _patch_test_main_cpp(repo_dir)


def _patch_view_test_access_h(repo_dir: str) -> None:
    """Patch rocprofvis_view_test_access.h with the four additions required by
    the custom test stubs (ported verbatim from roc_optiq_ops._inject_custom_tests).

    Patches applied (all idempotent):
      4a. MetricColumnCount() in KernelMetricTableTestPeer
      4b. Pin() in ComputeTableViewTestPeer (next to Unpin)
      4c. NotificationManagerTestPeer struct + notification_manager.h include
      4e. SolTablePtr / SolTableClientId in ComputeKernelDetailsViewTestPeer
    """
    access_path = (
        pathlib.Path(repo_dir) / "src" / "view" / "test"
        / "rocprofvis_view_test_access.h"
    )
    if not access_path.is_file():
        logger.warning("roc_optiq: rocprofvis_view_test_access.h not found — skipping patches")
        return

    # Always restore to git state first so stale patches from a previous run
    # do not accumulate.
    _run(f"git checkout -- {shlex.quote(str(access_path))}", cwd=repo_dir)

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


def _patch_notification_manager_h(repo_dir: str) -> None:
    """Add 'friend struct NotificationManagerTestPeer' to rocprofvis_notification_manager.h.

    Tries three strategies (exact anchor → regex → class-close fallback) so
    the patch survives upstream reformatting.
    """
    note_mgr_path = (
        pathlib.Path(repo_dir) / "src" / "view" / "src" / "widgets"
        / "rocprofvis_notification_manager.h"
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


def _patch_test_main_cpp(repo_dir: str) -> None:
    """Patch test_main.cpp to add --test-name filter support and suppress [UNKNOWN] lines."""
    test_main_path = (
        pathlib.Path(repo_dir) / "src" / "app" / "test" / "test_main.cpp"
    )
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


def _cmake_build(repo_dir: str, build_dir: str, rock_dir: str, build_timeout: float) -> None:
    """Configure and build roc-optiq-tests via cmake on the coordinator."""
    pathlib.Path(build_dir).mkdir(parents=True, exist_ok=True)
    ncpus = str(os.cpu_count() or 4)
    repo_q = shlex.quote(repo_dir)
    rock_q = shlex.quote(rock_dir)

    cmake_cmd = (
        f"cmake -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTING=ON "
        f"-DROCPROFVIS_ENABLE_UI_TESTS=ON -DGLFW_LINK_STATIC=ON "
        f"-DROCM_PATH={rock_q} -DCMAKE_PREFIX_PATH={rock_q} "
        f"{repo_q}"
    )
    logger.info("roc_optiq: cmake configure")
    _run_or_fail(cmake_cmd, cwd=build_dir, timeout=build_timeout, label="cmake configure")

    build_cmd = f"cmake --build . --target {_TEST_BINARY_NAME} -j{ncpus}"
    logger.info("roc_optiq: cmake build (j=%s)", ncpus)
    _run_or_fail(build_cmd, cwd=build_dir, timeout=build_timeout, label="cmake build")


# ---------------------------------------------------------------------------
# Session-scoped fixture — no target_executor dependency
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def roc_optiq_build(
    compiler_build_dir: str,
    framework_config,
    request,
) -> dict:
    """Clone, patch, and build roc-optiq-tests once per session on the coordinator.

    Returns a dict with keys:
        ``build_dir`` (str): directory containing the roc-optiq-tests binary.
        ``repo_dir`` (str): root of the cloned roc-optiq source tree.

    All work runs locally via subprocess — no target_executor — so this fixture
    can be session-scoped without a ScopeMismatch error.
    """
    build_timeout = float(framework_config.therock.build_timeout_secs)

    # compiler_build_dir can be a relative path (e.g. "output/test-binaries/").
    # Resolve to absolute so cmake -S <repo> works correctly when cwd=<build_dir>.
    build_base = pathlib.Path(compiler_build_dir).resolve()

    # Resolve ROCm path: --rock-dir flag → ROCK_DIR env → /opt/rocm fallback.
    # rock_dir fixture is NOT requested here (it fails when --rock-dir is absent).
    rock_dir = (
        request.config.getoption("--rock-dir", default=None)
        or os.environ.get("ROCK_DIR")
        or os.environ.get("ROCM_TEST_THEROCK_ROCK_DIR")
        or framework_config.therock.rock_dir
        or "/opt/rocm"
    )

    _install_build_deps(build_timeout)

    dest = build_base / _SUBDIR / "roc-optiq"
    repo_dir = _clone_and_submodules(dest, build_timeout)

    logger.info("roc_optiq: injecting C++ test stubs")
    _inject_stubs(repo_dir, build_timeout)

    build_dir = str(build_base / _SUBDIR / "build")
    _cmake_build(repo_dir, build_dir, rock_dir, build_timeout)

    return {"build_dir": build_dir, "repo_dir": repo_dir, "rocm_dir": rock_dir}
