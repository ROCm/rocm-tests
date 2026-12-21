# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
conftest.py -- Build fixtures for tests/e2e/roc_optiq/.

Clones roc-optiq, injects the C++ test stubs, and builds the
``roc-optiq-tests`` target once per session using the framework's
remote-aware ``external_build`` fixture so the build runs on the same
node that will execute the test (local or SSH).

All file operations (stub copy, header patching, cmake) run via a single
shell script dispatched through ``cmake_executor.run()`` when remote or
``_blocking_stream_run()`` locally — no ``pathlib`` or ``subprocess`` calls
are made against remote paths on the coordinator.

OS package dependencies are declared via ``OS_DEPS`` and installed
automatically on the build node before the build runs.
"""

from __future__ import annotations

import hashlib
import logging
import os
import pathlib
import shlex
import sys
import textwrap

import pytest

from framework.executors.background_process import _blocking_stream_run
from framework.plugins.os_deps_plugin import OS_DEPS

logger = logging.getLogger(__name__)

_ROC_OPTIQ_URL = "https://github.com/ROCm/roc-optiq.git"
_ROC_OPTIQ_REF = "main"
_SUBDIR = "roc_optiq"
_TEST_BINARY_NAME = "roc-optiq-tests"

# Stub registry — stem → exact Register function name as declared in each .h file.
# All roc-optiq UI test stubs. Register function names must match exactly what
# is declared in each .h file — not auto-derived from the filename.
_STUB_REGISTRY = [
    ("compute_metric_tooltip_column_test", "RegisterMetricTooltipColumnTests"),
    ("compute_theme_font_scaling_test", "RegisterThemeFontScalingTests"),
    ("compute_table_view_full_coverage", "RegisterComputeTableViewTests"),
    ("compute_summary_sol_table_test", "RegisterSummarySolTableTests"),
    ("compute_kernel_sol_table_test", "RegisterKernelSolTableTests"),
    ("compute_kernel_selection_table_test", "RegisterKernelSelectionTableTests"),
    ("compute_kernel_roofline_test", "RegisterKernelRooflineTests"),
]
_STUB_STEMS = [stem for stem, _ in _STUB_REGISTRY]

# Real C++ stub sources shipped alongside this test area (always on the coordinator).
_TESTSTUB_DIR = pathlib.Path(__file__).resolve().parent / "testlib"

# OS build dependencies for roc-optiq-tests (cmake, Vulkan, GLFW, Wayland, X11).
# Dict maps package-manager key → package list so OS_DEPS auto-selects the right
# names for apt (Ubuntu/Debian), dnf (Fedora/RHEL), and zypper (openSUSE).
_BUILD_DEPS_APT = [
    "cmake",
    "build-essential",
    "xvfb",
    "ninja-build",
    "libvulkan-dev",
    "libgl1-mesa-dev",
    "libglfw3-dev",
    "libwayland-dev",
    "wayland-protocols",
    "libxkbcommon-dev",
    "libxrandr-dev",
    "libxinerama-dev",
    "libxcursor-dev",
    "libxi-dev",
    "libdbus-1-dev",
]

_BUILD_DEPS_SPEC = {
    "apt": _BUILD_DEPS_APT,
    "dnf": [
        "cmake",
        "gcc-c++",
        "xorg-x11-server-Xvfb",
        "ninja-build",
        "vulkan-devel",
        "mesa-libGL-devel",
        "glfw-devel",
        "wayland-devel",
        "wayland-protocols-devel",
        "libxkbcommon-devel",
        "libXrandr-devel",
        "libXinerama-devel",
        "libXcursor-devel",
        "libXi-devel",
        "dbus-devel",
    ],
    "zypper": [
        "cmake",
        "gcc-c++",
        "xorg-x11-server",
        "ninja",
        "vulkan-devel",
        "Mesa-libGL-devel",
        "libglfw-devel",
        "wayland-devel",
        "wayland-protocols-devel",
        "libxkbcommon-devel",
        "libXrandr-devel",
        "libXinerama-devel",
        "libXcursor-devel",
        "libXi-devel",
        "dbus-1-devel",
    ],
}


# ---------------------------------------------------------------------------
# Build + patch script
#
# Everything that must run ON THE BUILD NODE lives here as a single shell
# script.
# cmake_executor.run() (remote) or _blocking_stream_run() (local) so there
# are zero coordinator-side pathlib reads/writes against remote paths.
#
# The Python patch helper (_PATCH_SCRIPT) is embedded as a heredoc so Python
# string-manipulation logic (regex, replace) runs on the build node where
# the files actually live.
# ---------------------------------------------------------------------------

# Python script that patches the upstream roc-optiq headers and test_main.cpp.
# Runs on the build node via "python3 <(cat <<'EOF' ... EOF)".
_PATCH_SCRIPT = r"""
import re, sys, pathlib, subprocess

repo_root = pathlib.Path(sys.argv[1])

# Restore upstream files to git state before patching so stale content from
# previous runs does not accumulate.  app_tests.cpp must be restored here
# because earlier iterations may have appended calls outside function scope.
upstream_files_to_restore = [
    "src/view/test/rocprofvis_view_test_access.h",
    "src/app/test/app_tests.cpp",
    "CMakeLists.txt",
]
for upstream_file_rel in upstream_files_to_restore:
    upstream_file_abs = repo_root / upstream_file_rel
    if upstream_file_abs.is_file():
        subprocess.run(
            ["git", "checkout", "--", upstream_file_rel],
            cwd=str(repo_root),
            check=False,
        )

# ── rocprofvis_view_test_access.h ────────────────────────────────────────────
access_path = repo_root / "src" / "view" / "test" / "rocprofvis_view_test_access.h"
if access_path.is_file():
    content = access_path.read_text(encoding="utf-8")

    # 4a: MetricColumnCount + IsTableShown + SetTableShown + bar chart + copy
    if "MetricColumnCount" not in content:
        old = "    int SortOrder() const { return v.m_sort_order; }"
        new = (
            "    int    SortOrder()         const { return v.m_sort_order; }\n"
            "    size_t MetricColumnCount() const { return v.m_metrics_params.size(); }\n"
            "    bool   IsTableShown()      const { return v.m_show_kernel_table; }\n"
            "    void   SetTableShown(bool shown) { const_cast<KernelMetricTable&>(v).m_show_kernel_table = shown; }\n"
            "    // Bar chart columns: set of column indices with bar charts enabled\n"
            "    size_t BarChartColumnCount() const { return v.m_bar_chart_columns.size(); }\n"
            "    bool   IsBarChartColumn(int col) const { return v.m_bar_chart_columns.count(col) > 0; }\n"
            "    void   AddBarChartColumn(int col)"
            " { const_cast<KernelMetricTable&>(v).m_bar_chart_columns.insert(col); }\n"
            "    void   RemoveBarChartColumn(int col)"
            " { const_cast<KernelMetricTable&>(v).m_bar_chart_columns.erase(col); }\n"
            "    void   ClearBarChartColumns() { const_cast<KernelMetricTable&>(v).m_bar_chart_columns.clear(); }\n"
            "    // Copy context menu target: row/column of last right-click\n"
            "    int    CellMenuRow()    const { return v.m_cell_menu.row; }\n"
            "    int    CellMenuColumn() const { return v.m_cell_menu.column; }\n"
            "    void   SetCellMenu(int row, int col) {\n"
            "        const_cast<KernelMetricTable&>(v).m_cell_menu.row    = row;\n"
            "        const_cast<KernelMetricTable&>(v).m_cell_menu.column = col;\n"
            "    }"
        )
        content = content.replace(old, new, 1)
        print("view_test_access.h: added MetricColumnCount/IsTableShown/SetTableShown/BarChart/CellMenu")

    # 4b: Pin() next to Unpin()
    wrong_pin = (
        "\n    void Pin(const MetricId& metric_id)\n"
        "    {\n"
        "        v.m_pinned_metrics.insert(metric_id);\n"
        "        v.m_pinned_metric_table.RefillTable(v.m_pinned_metrics);\n"
        "    }"
    )
    if wrong_pin in content and "m_sort_column_index" in content:
        compute_table_view_peer_pos = content.find("struct ComputeTableViewTestPeer")
        wrong_pin_pos = content.find(wrong_pin)
        if 0 <= wrong_pin_pos < compute_table_view_peer_pos:
            content = content.replace(wrong_pin, "", 1)
            print("view_test_access.h: removed misplaced Pin()")
    unpin = (
        "    void Unpin(const MetricId& id)\n"
        "    {\n"
        "        v.m_pinned_metrics.erase(id);\n"
        "        v.m_pinned_metric_table.RefillTable(v.m_pinned_metrics);\n"
        "    }"
    )
    pin = (
        "    void Pin(const MetricId& metric_id)\n"
        "    {\n"
        "        v.m_pinned_metrics.insert(metric_id);\n"
        "        v.m_pinned_metric_table.RefillTable(v.m_pinned_metrics);\n"
        "    }"
    )
    if "void Pin(" not in content and unpin in content:
        content = content.replace(unpin, unpin + "\n" + pin, 1)
        print("view_test_access.h: added Pin()")

    # 4c: Roofline + MemoryChart includes
    if "rocprofvis_compute_roofline.h" not in content:
        kd_include = '#include "compute/rocprofvis_compute_kernel_details.h"'
        if kd_include in content:
            content = content.replace(
                kd_include,
                '#include "compute/rocprofvis_compute_roofline.h"\n'
                + '#include "compute/rocprofvis_compute_memory_chart.h"\n'
                + kd_include,
                1,
            )
            print("view_test_access.h: added rocprofvis_compute_roofline.h + memory_chart.h include")
    if "rocprofvis_notification_manager.h" not in content:
        tab_container_include = '#include "widgets/rocprofvis_tab_container.h"'
        if tab_container_include in content:
            content = content.replace(
                tab_container_include,
                '#include "widgets/rocprofvis_notification_manager.h"\n' + tab_container_include,
                1,
            )
            print("view_test_access.h: added notification_manager include")
    if "NotificationManagerTestPeer" not in content:
        notification_peer_block = (
            "\nstruct NotificationManagerTestPeer\n"
            "{\n"
            "    NotificationManager& v;\n"
            "    size_t Count() const { return v.m_notifications.size(); }\n"
            "    void   ClearAll() { v.ClearAll(); }\n"
            "    bool HasMessageContaining(const std::string& needle) const\n"
            "    {\n"
            "        for(const auto& note : v.m_notifications)\n"
            '            if(note.message.find(needle) != std::string::npos) return true;\n'
            "        return false;\n"
            "    }\n"
            "};\n"
        )
        namespace_view_close = "}  // namespace View"
        if namespace_view_close in content:
            content = content.replace(namespace_view_close, notification_peer_block + "\n" + namespace_view_close, 1)
            print("view_test_access.h: added NotificationManagerTestPeer")

    # 4e: SolTablePtr / SolTableClientId / RooflinePtr / MemoryChartClientId
    if "SolTableClientId" not in content:
        kd = (
            "    KernelMetricTable* KernelMetricTablePtr() const "
            "{ return v.m_kernel_metric_table.get(); }"
        )
        if kd in content:
            content = content.replace(
                kd,
                kd
                + "\n    MetricTableWidget* SolTablePtr() const { return v.m_sol_table.get(); }\n"
                + "    uint64_t SolTableClientId() const\n"
                + "    { return v.m_sol_table ? v.m_sol_table->GetClientId() : 0; }\n"
                + "    Roofline* RooflinePtr() const { return v.m_roofline.get(); }\n"
                + "    uint64_t MemoryChartClientId() const\n"
                + "    { return v.m_memory_chart.GetClientId(); }",
                1,
            )
            print("view_test_access.h: added SolTablePtr/SolTableClientId/RooflinePtr/MemoryChartClientId")

    # 4f: RooflineTestPeer
    if "RooflineTestPeer" not in content:
        roofline_peer_block = (
            "\nstruct RooflineTestPeer\n"
            "{\n"
            "    Roofline& v;\n"
            "    // Total items (ceiling lines + intensity dots)\n"
            "    size_t ItemCount() const { return v.m_items.size(); }\n"
            "    // Items whose visible[Plot] bit is set\n"
            "    size_t VisibleItemCount() const {\n"
            "        size_t n = 0;\n"
            "        for (const auto& it : v.m_items)\n"
            "            if (it.visible[Roofline::ItemModel::Visible::Plot]) n++;\n"
            "        return n;\n"
            "    }\n"
            "    // Count ceiling-line items (CeilingCompute + CeilingBandwidth)\n"
            "    size_t CeilingItemCount() const {\n"
            "        size_t n = 0;\n"
            "        for (const auto& it : v.m_items)\n"
            "            if (it.type == Roofline::ItemModel::Type::CeilingCompute ||\n"
            "                it.type == Roofline::ItemModel::Type::CeilingBandwidth) n++;\n"
            "        return n;\n"
            "    }\n"
            "    // Count visible ceiling-line items\n"
            "    size_t VisibleCeilingItemCount() const {\n"
            "        size_t n = 0;\n"
            "        for (const auto& it : v.m_items)\n"
            "            if ((it.type == Roofline::ItemModel::Type::CeilingCompute ||\n"
            "                 it.type == Roofline::ItemModel::Type::CeilingBandwidth) &&\n"
            "                it.visible[Roofline::ItemModel::Visible::Plot]) n++;\n"
            "        return n;\n"
            "    }\n"
            "    // Count intensity-dot items (Intensity type)\n"
            "    size_t IntensityItemCount() const {\n"
            "        size_t n = 0;\n"
            "        for (const auto& it : v.m_items)\n"
            "            if (it.type == Roofline::ItemModel::Type::Intensity) n++;\n"
            "        return n;\n"
            "    }\n"
            "    // Count visible intensity-dot items\n"
            "    size_t VisibleIntensityItemCount() const {\n"
            "        size_t n = 0;\n"
            "        for (const auto& it : v.m_items)\n"
            "            if (it.type == Roofline::ItemModel::Type::Intensity &&\n"
            "                it.visible[Roofline::ItemModel::Visible::Plot]) n++;\n"
            "        return n;\n"
            "    }\n"
            "    // Toggle visibility of all ceiling items (roofline lines)\n"
            "    void SetCeilingsVisible(bool show) {\n"
            "        for (auto& it : v.m_items)\n"
            "            if (it.type == Roofline::ItemModel::Type::CeilingCompute ||\n"
            "                it.type == Roofline::ItemModel::Type::CeilingBandwidth)\n"
            "                it.visible[Roofline::ItemModel::Visible::Plot] = show;\n"
            "    }\n"
            "    // Toggle visibility of all intensity items (AI dots)\n"
            "    void SetIntensitiesVisible(bool show) {\n"
            "        for (auto& it : v.m_items)\n"
            "            if (it.type == Roofline::ItemModel::Type::Intensity)\n"
            "                it.visible[Roofline::ItemModel::Visible::Plot] = show;\n"
            "    }\n"
            "    // The kernel id the chart is currently showing\n"
            "    uint32_t RequestedKernelId() const { return v.m_requested_primary_kernel_id; }\n"
            "    // Current legend/menu placement (0=InsideTopLeft ... 4=Outside)\n"
            "    int MenusPlacement() const { return static_cast<int>(v.m_menus_placement); }\n"
            "    void SetMenusPlacement(int p) {\n"
            "        v.m_menus_placement = static_cast<Roofline::MenusPlacement>(p);\n"
            "    }\n"
            "    // Whether gear/menus overlay is shown\n"
            "    bool ShowMenus() const { return v.m_show_menus; }\n"
            "    void SetShowMenus(bool show) { v.m_show_menus = show; }\n"
            "    // Hovered item index (nullopt = nothing hovered)\n"
            "    bool HasHoveredItem() const { return v.m_hovered_item_idx.has_value(); }\n"
            "    // The KernelInfo the chart has loaded (null if not yet populated)\n"
            "    bool HasKernelData() const { return v.m_kernel_primary != nullptr; }\n"
            "};\n"
        )
        namespace_view_close = "}  // namespace View"
        if namespace_view_close in content:
            content = content.replace(
                namespace_view_close,
                roofline_peer_block + "\n" + namespace_view_close,
                1,
            )
            print("view_test_access.h: added RooflineTestPeer")

    access_path.write_text(content, encoding="utf-8")

# ── rocprofvis_notification_manager.h ────────────────────────────────────────
notification_manager_path = repo_root / "src" / "view" / "src" / "widgets" / "rocprofvis_notification_manager.h"
if notification_manager_path.is_file():
    content = notification_manager_path.read_text(encoding="utf-8")
    if "friend struct NotificationManagerTestPeer" not in content:
        friend_declaration = "\n    friend struct NotificationManagerTestPeer;"
        friend_added = False
        exact_uid_anchor = "    uint64_t                 m_next_uid;"
        if exact_uid_anchor in content:
            content = content.replace(exact_uid_anchor, exact_uid_anchor + "\n" + friend_declaration, 1)
            friend_added = True
            print("notification_manager.h: added friend (exact anchor)")
        if not friend_added:
            uid_field_match = re.search(r"(^[ \t]*uint64_t\s+m_next_uid\s*;[ \t]*$)", content, re.MULTILINE)
            if uid_field_match:
                insert_pos = uid_field_match.end()
                content = content[:insert_pos] + "\n" + friend_declaration + content[insert_pos:]
                friend_added = True
                print("notification_manager.h: added friend (regex)")
        if not friend_added:
            class_close_match = re.search(r"(class\s+NotificationManager\b.*?)(\n\};)", content, re.DOTALL)
            if class_close_match:
                class_close_pos = class_close_match.start(2)
                content = content[:class_close_pos] + friend_declaration + content[class_close_pos:]
                friend_added = True
                print("notification_manager.h: added friend (class-close fallback)")
        if friend_added:
            notification_manager_path.write_text(content, encoding="utf-8")
    else:
        print("notification_manager.h: friend already present")

# ── rocprofvis_compute_roofline.h — add friend struct RooflineTestPeer ────────
roofline_h_path = repo_root / "src" / "view" / "src" / "compute" / "rocprofvis_compute_roofline.h"
if roofline_h_path.is_file():
    content = roofline_h_path.read_text(encoding="utf-8")
    if "friend struct RooflineTestPeer" not in content:
        friend_declaration = "\n    friend struct RooflineTestPeer;"
        friend_added = False
        # Anchor on DataProvider& m_data_provider which is the last private member
        anchor = "    DataProvider&    m_data_provider;"
        if anchor in content:
            content = content.replace(anchor, anchor + "\n" + friend_declaration, 1)
            friend_added = True
            print("rocprofvis_compute_roofline.h: added friend RooflineTestPeer (anchor)")
        if not friend_added:
            # Fallback: insert before closing }; of the Roofline class
            class_close = re.search(r"(\n\};)\s*\n\s*\}\s*//\s*namespace View", content)
            if class_close:
                content = content[:class_close.start(1)] + friend_declaration + content[class_close.start(1):]
                friend_added = True
                print("rocprofvis_compute_roofline.h: added friend RooflineTestPeer (fallback)")
        if friend_added:
            roofline_h_path.write_text(content, encoding="utf-8")
    else:
        print("rocprofvis_compute_roofline.h: friend already present")

# ── test_main.cpp ─────────────────────────────────────────────────────────────
test_main_path = repo_root / "src" / "app" / "test" / "test_main.cpp"
if test_main_path.is_file():
    content = test_main_path.read_text(encoding="utf-8")
    if '"test-name"' not in content:
        old_run_tests_option = (
            '    result &= cli_parser.AddOption(\n'
            '        "t", "run-tests",\n'
            '        "Run all registered UI tests headlessly, print results, and exit", false);'
        )
        new_run_tests_option = (
            '    result &= cli_parser.AddOption(\n'
            '        "t", "run-tests",\n'
            '        "Run all registered UI tests headlessly, print results, and exit", false);\n'
            '    result &= cli_parser.AddOption(\n'
            '        "n", "test-name",\n'
            '        "Run only the named test (category/name or just name)", true);'
        )
        if old_run_tests_option in content:
            content = content.replace(old_run_tests_option, new_run_tests_option, 1)
            old_queue_tests_call = (
                '                            ImGuiTestEngine_QueueTests(\n'
                '                                engine, ImGuiTestGroup_Tests, nullptr,\n'
                '                                ImGuiTestRunFlags_RunFromCommandLine);'
            )
            new_queue_tests_call = (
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
            if old_queue_tests_call in content:
                content = content.replace(old_queue_tests_call, new_queue_tests_call, 1)
            test_main_path.write_text(content, encoding="utf-8")
            print("test_main.cpp: added --test-name filter")
    else:
        print("test_main.cpp: --test-name already present")

    content = test_main_path.read_text(encoding="utf-8")
    old_print_all_results = (
        '                                std::cout << "  [" << status << "] " << test->Category\n'
        '                                          << "/" << test->Name << "\\n";'
    )
    new_print_known_only = (
        '                                if(strcmp(status, "UNKNOWN") != 0)\n'
        '                                    std::cout << "  [" << status << "] " << test->Category\n'
        '                                              << "/" << test->Name << "\\n";'
    )
    if old_print_all_results in content:
        content = content.replace(old_print_all_results, new_print_known_only, 1)
        test_main_path.write_text(content, encoding="utf-8")
        print("test_main.cpp: suppressed [UNKNOWN] lines")

# ── app_tests.cpp ─────────────────────────────────────────────────────────────
app_tests_path = repo_root / "src" / "app" / "test" / "app_tests.cpp"
if app_tests_path.is_file():
    content = app_tests_path.read_text(encoding="utf-8")
    for stub_stem, register_func in [
        ("compute_metric_tooltip_column_test", "RegisterMetricTooltipColumnTests"),
        ("compute_theme_font_scaling_test", "RegisterThemeFontScalingTests"),
        ("compute_table_view_full_coverage", "RegisterComputeTableViewTests"),
        ("compute_summary_sol_table_test", "RegisterSummarySolTableTests"),
        ("compute_kernel_sol_table_test", "RegisterKernelSolTableTests"),
        ("compute_kernel_selection_table_test", "RegisterKernelSelectionTableTests"),
        ("compute_kernel_roofline_test", "RegisterKernelRooflineTests"),
    ]:
        stub_include_line = f'#include "{stub_stem}.h"'
        if register_func not in content:
            view_test_access_include = '#include "rocprofvis_view_test_access.h"'
            if view_test_access_include in content:
                replacement = view_test_access_include + f"\n{stub_include_line}"
                content = content.replace(view_test_access_include, replacement, 1)
            else:
                content += f"\n{stub_include_line}\n"
            print(f"app_tests.cpp: added #include for {stub_stem}")
        register_call = f"{register_func}(e);"
        if register_call not in content:
            if content.rstrip().endswith("}"):
                content = content.rstrip()[:-1].rstrip() + f"\n    {register_call}\n}}\n"
            print(f"app_tests.cpp: added {register_call}")
    app_tests_path.write_text(content, encoding="utf-8")

# ── CMakeLists.txt ────────────────────────────────────────────────────────────
cmake_lists_path = repo_root / "CMakeLists.txt"
if cmake_lists_path.is_file():
    content = cmake_lists_path.read_text(encoding="utf-8")
    for stub_stem in [
        "compute_metric_tooltip_column_test",
        "compute_theme_font_scaling_test",
        "compute_table_view_full_coverage",
        "compute_summary_sol_table_test",
        "compute_kernel_sol_table_test",
        "compute_kernel_selection_table_test",
        "compute_kernel_roofline_test",
    ]:
        stub_cpp_cmake_ref = f"src/app/test/{stub_stem}.cpp"
        if stub_cpp_cmake_ref not in content:
            cmake_anchors_to_try = [
                "src/app/test/compute_kernel_roofline_test.cpp)",
                "src/app/test/compute_kernel_selection_table_test.cpp)",
                "src/app/test/compute_kernel_sol_table_test.cpp)",
                "src/app/test/compute_summary_sol_table_test.cpp)",
                "src/app/test/compute_theme_font_scaling_test.cpp)",
                "src/app/test/compute_metric_tooltip_column_test.cpp)",
                "src/app/test/compute_table_view_full_coverage.cpp)",
                "src/app/test/optiq_welcome_test.cpp)",
                "src/app/test/app_tests.cpp)",
            ]
            for cmake_anchor in cmake_anchors_to_try:
                if cmake_anchor in content:
                    new_cmake_anchor = cmake_anchor.rstrip(")") + " " + stub_cpp_cmake_ref + ")"
                    content = content.replace(cmake_anchor, new_cmake_anchor, 1)
                    print(f"CMakeLists.txt: added {stub_cpp_cmake_ref}")
                    break
    cmake_lists_path.write_text(content, encoding="utf-8")
"""


def _stub_fingerprint(stub_contents: dict) -> str:
    """SHA256 of all stub file contents + the patch script.

    Changes to any stub or the patch script produce a different hash, which
    triggers a clean rebuild.  Unchanged content reuses the cached binary.
    """
    h = hashlib.sha256()
    for name in sorted(stub_contents):
        h.update(name.encode())
        h.update(stub_contents[name].encode())
    h.update(_PATCH_SCRIPT.encode())
    return h.hexdigest()


def _build_script(repo_dir_str: str, build_dir_str: str, rock_dir: str, jobs: int, stub_contents: dict) -> str:
    """Return the shell script that runs on the build node.

    All file operations (stub copy, header patching, cmake) happen inside
    this script so they execute on whichever node cmake_executor targets —
    no coordinator-side pathlib reads/writes against remote paths.

    ``stub_contents`` maps filename → file content (read on the coordinator
    from _TESTSTUB_DIR, which always exists locally).
    """
    # Embed stub file contents as heredocs so they are written on the build node.
    # All other patching (app_tests.cpp, CMakeLists.txt, header files) is done
    # inside _PATCH_SCRIPT so Python handles the precise string insertions.
    stub_writes = []
    for filename, content in stub_contents.items():
        dest = f"{repo_dir_str}/src/app/test/{filename}"
        stub_writes.append(
            f"cat > {shlex.quote(dest)} << 'ROCM_STUB_HEREDOC_END'\n" f"{content}\n" f"ROCM_STUB_HEREDOC_END"
        )

    # Embed _PATCH_SCRIPT as a heredoc executed by python3.
    patch_script_heredoc = (
        f"python3 - {shlex.quote(repo_dir_str)} << 'ROCM_PATCH_SCRIPT_END'\n"
        f"{_PATCH_SCRIPT}\n"
        f"ROCM_PATCH_SCRIPT_END"
    )

    stubs_block = "\n".join(stub_writes)

    return textwrap.dedent(f"""\
        set -eu
        LC_ALL=C
        export LC_ALL

        # ── apt build-deps (Vulkan, GLFW, Wayland, X11) ──────────────────────
        # Installs build deps so cmake FindVulkan/FindGLFW succeed on fresh
        # containers.  Runs apt-get update first; uses sudo only when non-root
        # (dev machines).  On CI containers the runner is root — no sudo needed.
        if command -v apt-get > /dev/null 2>&1; then
            _APT_PKGS="libvulkan-dev libgl1-mesa-dev libglfw3-dev libwayland-dev \
                wayland-protocols libxkbcommon-dev libxrandr-dev libxinerama-dev \
                libxcursor-dev libxi-dev libdbus-1-dev ninja-build xvfb"
            if [ "$(id -u)" = "0" ]; then
                apt-get update -qq
                apt-get install -y --no-install-recommends $_APT_PKGS
            else
                sudo apt-get update -qq 2>/dev/null || true
                sudo apt-get install -y --no-install-recommends $_APT_PKGS 2>/dev/null || true
            fi
        fi

        # ── submodules ────────────────────────────────────────────────────────
        echo "roc_optiq: git submodule update --init --recursive"
        git -C {shlex.quote(repo_dir_str)} submodule update --init --recursive

        # ── stub files ────────────────────────────────────────────────────────
        echo "roc_optiq: writing stub files"
        {stubs_block}

        # ── header + test_main patches (Python) ───────────────────────────────
        echo "roc_optiq: patching upstream headers"
        {patch_script_heredoc}

        # ── cmake (rebuild only when stubs/patches changed) ──────────────────
        _STUB_HASH={shlex.quote(_stub_fingerprint(stub_contents))}
        _HASH_FILE={shlex.quote(build_dir_str + "/.rocm_test_stub_hash")}
        _BINARY={shlex.quote(build_dir_str + "/" + _TEST_BINARY_NAME)}
        if [ -f "$_HASH_FILE" ] && [ "$(cat "$_HASH_FILE")" = "$_STUB_HASH" ] && [ -x "$_BINARY" ]; then
            echo "roc_optiq: stubs/patches unchanged (hash=$_STUB_HASH) — reusing cached binary"
        else
            echo "roc_optiq: stubs/patches changed or binary missing — clean rebuild"
            rm -rf {shlex.quote(build_dir_str)}
            mkdir -p {shlex.quote(build_dir_str)}
            echo "roc_optiq: cmake configure"
            cmake \\
              -DCMAKE_BUILD_TYPE=Debug \\
              -DBUILD_TESTING=ON \\
              -DROCPROFVIS_ENABLE_UI_TESTS=ON \\
              -DGLFW_LINK_STATIC=ON \\
              -DROCPROFVIS_ENABLE_PROFILER_HUB=OFF \\
              -DROCM_PATH={shlex.quote(rock_dir)} \\
              -DCMAKE_PREFIX_PATH={shlex.quote(rock_dir)} \\
              -S {shlex.quote(repo_dir_str)} -B {shlex.quote(build_dir_str)}

            echo "roc_optiq: cmake build"
            cmake --build {shlex.quote(build_dir_str)} \\
              --target {shlex.quote(_TEST_BINARY_NAME)} \\
              --parallel {jobs}

            printf '%s' "$_STUB_HASH" > "$_HASH_FILE"
            echo "roc_optiq: wrote stub hash to $_HASH_FILE"
        fi
        """)


def _run_build(cmd: str, *, cmake_executor, timeout: float, log_path: str) -> None:
    """Dispatch the build script to the correct node.

    Uses ``cmake_executor.run()`` for remote nodes, ``_blocking_stream_run()``
    locally.  Never calls subprocess directly.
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
# Session-scoped fixture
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

    All file operations — stub copy, header patching, cmake — run inside the
    script on the build node so there are no coordinator-side reads/writes
    against remote paths.  Stub file contents are read from _TESTSTUB_DIR
    on the coordinator (always local) and embedded as heredocs in the script.

    OS build dependencies are installed automatically via OS_DEPS before the
    build runs — no manual ``--pre-install`` flag is needed.

    Returns a dict with keys:
        ``build_dir`` (str): directory containing the roc-optiq-tests binary.
        ``repo_dir``  (str): root of the cloned roc-optiq source tree.
        ``rocm_dir``  (str): resolved ROCm install path.
    """
    from framework.builder.binary_builder import resolve_parallel_jobs

    build_timeout = float(framework_config.therock.build_timeout_secs)

    # Install all OS packages required to build roc-optiq-tests.
    # _BUILD_DEPS_SPEC maps apt/dnf/zypper → correct package names per distro so
    # OS_DEPS auto-selects the right names on Ubuntu, Fedora, and openSUSE.
    _os_deps_result = OS_DEPS(_BUILD_DEPS_SPEC).install(executor=cmake_executor)
    if not _os_deps_result.ok:
        pytest.fail(
            "roc_optiq: OS build-deps install failed — cmake will not find Vulkan/GLFW/etc.\n"
            f"{_os_deps_result.stderr[-2000:]}"
        )

    # Install rocprof-compute analyze Python dependencies into the SAME Python
    # interpreter that runs the analyze step (sys.executable = the active venv).
    # We use sys.executable -m pip install directly (not OS_DEPS) so the packages
    # land in the venv rather than the system Python, and version pinning is
    # enforced exactly (rocprofiler-compute requires pyyaml==6.0.3, not 6.0.4).
    _pip_packages = [
        "numpy>=1.26.4,<2.6",
        "pandas==2.2.3",
        "plotly==6.9.0",
        "pyyaml==6.0.3",
        "rich==15.0.0",
        "sqlalchemy==2.0.46",
        "tabulate==0.9.0",
    ]
    _pip_cmd = f"{shlex.quote(sys.executable)} -m pip install --quiet " + " ".join(
        shlex.quote(p) for p in _pip_packages
    )
    _pip_result = _blocking_stream_run(
        command=_pip_cmd,
        env=os.environ.copy(),
        cwd=None,
        timeout=300.0,
        stream_stdout=False,
        stream_stderr=False,
        log_path=None,
    )
    if not _pip_result.ok:
        pytest.fail(
            f"roc_optiq: pip install of rocprof-compute analyze deps failed "
            f"(exit={_pip_result.exit_code}) — rocprof-compute analyze will fail without them.\n"
            f"{_pip_result.stderr[-500:]}"
        )

    # Read stub file contents on the coordinator (always local).
    if not _TESTSTUB_DIR.is_dir():
        pytest.fail(
            f"roc_optiq: testlib directory not found at {_TESTSTUB_DIR}. "
            "Ensure tests/e2e/roc_optiq/testlib/ is present in the rocm-tests repo."
        )
    stub_contents: dict = {}
    for stem in _STUB_STEMS:
        for ext in (".h", ".cpp"):
            fname = f"{stem}{ext}"
            src = _TESTSTUB_DIR / fname
            if not src.is_file():
                pytest.fail(f"roc_optiq: stub file missing: {src}")
            stub_contents[fname] = src.read_text(encoding="utf-8")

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

    build_dir_str = str(pathlib.Path(compiler_build_dir).resolve() / _SUBDIR / "build")
    if cmake_executor is not None and hasattr(cmake_executor, "workspace_path_for"):
        build_dir_str = str(cmake_executor.workspace_path_for(pathlib.Path(compiler_build_dir) / _SUBDIR / "build"))

    jobs = resolve_parallel_jobs(remote_executor=cmake_executor)
    log_dir = os.path.join(framework_config.framework.artifact_dir, "roc_optiq")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "roc-optiq-build.log")

    script = _build_script(repo_dir_str, build_dir_str, rock_dir, jobs, stub_contents)

    # The script is too large to pass as a bash -lc argument (5 C++ stubs +
    # the Python patch heredoc exceed ARG_MAX on Linux).  Write it to a file
    # and run with "bash -l <file>" instead.  The -l flag preserves the
    # login-shell environment (PATH to cmake, git, python3 etc.) exactly as
    # bash -lc did before.
    #
    # For remote nodes: SshExecutor has upload_tree() (directory upload) but
    # not upload_file().  Place the script in its own subdirectory so
    # upload_tree() can stage it, then run via cmake_executor.run().
    script_dir = pathlib.Path(log_dir) / "build-script"
    script_dir.mkdir(parents=True, exist_ok=True)
    script_path = script_dir / "roc-optiq-build.sh"
    script_path.write_text(script, encoding="utf-8")

    if cmake_executor is not None:
        # upload_tree stages the directory on the remote node and returns
        # the remote path to that directory.
        remote_script_dir = cmake_executor.upload_tree(str(script_dir))
        remote_script_path = f"{remote_script_dir}/roc-optiq-build.sh"
        cmd = f"bash -l {shlex.quote(remote_script_path)}"
    else:
        cmd = f"bash -l {shlex.quote(str(script_path))}"

    logger.info("roc_optiq: running submodule init + stub inject + cmake on build node")
    _run_build(cmd, cmake_executor=cmake_executor, timeout=build_timeout, log_path=log_path)

    return {"build_dir": build_dir_str, "repo_dir": repo_dir_str, "rocm_dir": rock_dir}
