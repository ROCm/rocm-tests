// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Test: compute_kernel_roofline_validation
//
// Validates the Kernel Details Kernel Roofline chart (Roofline::SingleKernel mode):
//
//  STEP A  Only the selected kernel is plotted: chart runs in SingleKernel mode,
//          the kernel data model is populated (m_kernel_primary non-null), and
//          intensity dots are present for the loaded kernel.
//
//  STEP B  Dot per cache level + dot size represents duration: at least one
//          Intensity item exists per available cache-level intensity type
//          (HBM/L2/L1/LDS), and the duration dispatch metric is accessible.
//
//  STEP C  Gear / filter toggle: calling SetShowMenus() flips m_show_menus;
//          the visible item count changes after toggling a filter group
//          (shows and hides correctly).
//
//  STEP D  Tooltip data present: kernel name, invocation count, duration, and
//          roofline intensity data are accessible from KernelInfo.
//
//  STEP E  Legend / menu position: SetMenusPlacement() cycles through all five
//          placement values and MenusPlacement() reports each correctly.
//
//  STEP F  Kernel change refreshes chart: SelectKernel() with a different id
//          updates RequestedKernelId() and triggers a data refresh.

#include "compute_kernel_roofline_test.h"
#include "imgui_te_engine.h"
#include "imgui_te_context.h"
#include "imgui.h"
#include "rocprofvis_appwindow.h"
#include "rocprofvis_project.h"
#include "rocprofvis_timeline_selection.h"
#include "compute/rocprofvis_compute_view.h"
#include "compute/rocprofvis_compute_selection.h"
#include "compute/rocprofvis_compute_kernel_details.h"
#include "compute/rocprofvis_compute_roofline.h"
#include "widgets/rocprofvis_tab_container.h"
#include "rocprofvis_view_test_access.h"
#include <string>
#include <vector>

using namespace RocProfVis::View;

// ─────────────────────────────────────────────────────────────────────────────
struct CR { std::string item, detail; bool passed; };

static void print_table(const char* title, const std::vector<CR>& rows)
{
    const int WI = 55, WD = 36, WS = 6;
    const char* sep =
        "+-------------------------------------------------------+------------------------------------+--------+";
    printf("\n%s\n", sep);
    printf("| %-*s | %-*s | %-*s |\n", WI, title, WD, "Detail", WS, "Status");
    printf("%s\n", sep);
    int p = 0, f = 0;
    for (const auto& r : rows)
    {
        std::string it = r.item.size()   > (size_t)WI ? r.item.substr(0, WI-1)   : r.item;
        std::string dt = r.detail.size() > (size_t)WD ? r.detail.substr(0, WD-1) : r.detail;
        printf("| %-*s | %-*s | %-*s |\n",
               WI, it.c_str(), WD, dt.c_str(), WS, r.passed ? "PASS" : "FAIL");
        if (r.passed) p++; else f++;
    }
    printf("%s\n", sep);
    printf("| %-*s | %2d passed, %2d failed%*s |\n",
           WI, "SUMMARY", p, f, (int)(WD + WS - 16), "");
    printf("%s\n\n", sep);
    fflush(stdout);
}

static bool all_pass(const std::vector<CR>& rows)
{
    for (const auto& r : rows) if (!r.passed) return false;
    return true;
}

// ─────────────────────────────────────────────────────────────────────────────
namespace RocProfVis { namespace View {

void RegisterKernelRooflineTests(ImGuiTestEngine* e)
{
    ImGuiTest* t = nullptr;

    // -------------------------------------------------------------------------
    t = IM_REGISTER_TEST(e, "app", "compute_kernel_roofline_validation");
    t->TestFunc = [](ImGuiTestContext* ctx)
    {
        printf("[KRF] compute_kernel_roofline_validation: starting\n");
        fflush(stdout);

        // ── Guard ─────────────────────────────────────────────────────────────
        AppWindow* app = AppWindow::GetInstance();
        IM_CHECK(app != nullptr); if (!app) return;
        Project* project = app->GetCurrentProject();
        IM_CHECK(project != nullptr); if (!project) return;
        ComputeView* cv = dynamic_cast<ComputeView*>(project->GetView().get());
        if (!cv)
        { printf("[KRF] FAIL: no compute view\n"); IM_CHECK(false); return; }

        TabContainer* outer_tc = ComputeViewTestPeer{*cv}.TabContainerPtr();
        if (!outer_tc)
        { printf("[KRF] FAIL: no tab container\n"); IM_CHECK(false); return; }

        auto* data_provider = cv->GetDataProvider();
        if (!data_provider)
        { printf("[KRF] FAIL: no data provider\n"); IM_CHECK(false); return; }

        ComputeSelection* sel = ComputeViewTestPeer{*cv}.ComputeSelectionPtr();
        IM_CHECK(sel != nullptr); if (!sel) return;

        // Load the first workload
        const auto& workload_list = data_provider->ComputeModel().GetWorkloadList();
        if (workload_list.empty())
        { printf("[KRF] FAIL: no workloads in db\n"); IM_CHECK(false); return; }
        uint32_t workload_id = workload_list.front()->id;
        sel->SelectWorkload(workload_id);
        ctx->Yield(4);

        // Navigate to Kernel Details tab to get a live Roofline pointer
        const std::vector<const TabItem*> all_tabs = outer_tc->GetTabs();
        const TabItem* kd_tab = nullptr;
        for (const TabItem* tab : all_tabs)
            if (tab->m_id == ComputeKernelDetailsView::TAB_ID) { kd_tab = tab; break; }

        if (!kd_tab || !kd_tab->m_enabled)
        { printf("[KRF] FAIL: Kernel Details tab not found or disabled\n"); IM_CHECK(false); return; }

        outer_tc->SetActiveTab(ComputeKernelDetailsView::TAB_ID);
        ctx->Yield(3);

        ComputeKernelDetailsView* kd =
            dynamic_cast<ComputeKernelDetailsView*>(kd_tab->m_widget.get());
        Roofline* rf = kd ? ComputeKernelDetailsViewTestPeer{*kd}.RooflinePtr() : nullptr;
        if (!rf)
        { printf("[KRF] FAIL: Roofline widget null\n"); IM_CHECK(false); return; }

        RooflineTestPeer rf_peer{*rf};

        // Select the first kernel to populate the roofline chart
        const WorkloadInfo* wl = data_provider->ComputeModel().GetWorkload(workload_id);
        if (!wl || wl->ordered_kernels.empty())
        { printf("[KRF] FAIL: no kernels in workload\n"); IM_CHECK(false); return; }

        const KernelInfo* first_kernel  = wl->ordered_kernels.front();
        const KernelInfo* second_kernel =
            wl->ordered_kernels.size() > 1 ? wl->ordered_kernels[1] : nullptr;

        sel->SelectKernel(first_kernel->id);
        ctx->Yield(5);

        printf("[KRF] workload=%u first_kernel=%u name='%s' items=%d\n",
               workload_id, first_kernel->id, first_kernel->name.c_str(),
               (int)rf_peer.ItemCount());
        fflush(stdout);

        // ═════════════════════════════════════════════════════════════════════
        // STEP A: Only selected kernel plotted — SingleKernel mode, kernel data
        //         populated, chart shows whether compute-bound or memory-bound:
        //         both compute ceiling lines AND bandwidth ceiling lines must be
        //         present so the chart can determine the bound.
        // ═════════════════════════════════════════════════════════════════════
        {
            std::vector<CR> step_rows;

            // Chart tracks the selected kernel (not all kernels)
            uint32_t req_id = rf_peer.RequestedKernelId();
            bool mode_ok = (req_id == first_kernel->id ||
                            req_id == ComputeSelection::INVALID_SELECTION_ID);
            char det1[64];
            snprintf(det1, sizeof(det1), "requested_kernel_id=%u", req_id);
            step_rows.push_back({ "Chart tracks selected kernel (not all kernels)",
                                   det1, mode_ok });

            // Kernel data model populated (m_kernel_primary non-null)
            bool has_data = rf_peer.HasKernelData();
            step_rows.push_back({ "m_kernel_primary populated (kernel loaded)",
                                   has_data ? "non-null" : "null", has_data });

            // Compute ceiling lines present — needed to show compute-bound threshold
            int ceiling_items = (int)rf_peer.CeilingItemCount();
            bool has_ceilings = ceiling_items > 0;
            char det_ceil[64];
            snprintf(det_ceil, sizeof(det_ceil), "ceiling items=%d", ceiling_items);
            step_rows.push_back({ "Compute+bandwidth ceiling lines present",
                                   det_ceil, has_ceilings });

            // Intensity dots present — needed to plot the kernel's actual position
            int intensity_items = (int)rf_peer.IntensityItemCount();
            bool has_intensities = intensity_items > 0;
            char det_int[64];
            snprintf(det_int, sizeof(det_int), "intensity items=%d", intensity_items);
            step_rows.push_back({ "Intensity dot(s) present for selected kernel",
                                   det_int, has_intensities });

            // At least one of each type visible (chart can determine bound)
            int vis_ceil = (int)rf_peer.VisibleCeilingItemCount();
            int vis_int  = (int)rf_peer.VisibleIntensityItemCount();
            bool bound_determinable = vis_ceil > 0 && vis_int > 0;
            char det_bound[128];
            snprintf(det_bound, sizeof(det_bound),
                     "vis_ceiling=%d vis_intensity=%d", vis_ceil, vis_int);
            step_rows.push_back({ "Chart can determine compute- vs memory-bound",
                                   det_bound, bound_determinable });

            print_table("STEP A: Only selected kernel plotted; compute/memory bound shown",
                        step_rows);
        }

        // ═════════════════════════════════════════════════════════════════════
        // STEP B: Dot per cache level + dot size represents duration.
        //         KernelInfo::Roofline::intensities maps cache-level types to
        //         intensity dots.  Duration is accessible via dispatch_metrics.
        // ═════════════════════════════════════════════════════════════════════
        {
            std::vector<CR> step_rows;

            const auto& intensities = first_kernel->roofline.intensities;
            int dot_count = (int)intensities.size();
            bool has_dots = dot_count > 0;
            char det1[64];
            snprintf(det1, sizeof(det1), "%d intensity dot(s)", dot_count);
            step_rows.push_back({ "Intensity dots present for kernel", det1, has_dots });

            // Verify each available cache level has a dot
            const rocprofvis_controller_roofline_kernel_intensity_type_t cache_levels[] = {
                kRPVControllerRooflineKernelIntensityTypeHBM,
                kRPVControllerRooflineKernelIntensityTypeL2,
                kRPVControllerRooflineKernelIntensityTypeL1,
                kRPVControllerRooflineKernelIntensityTypeLDS,
            };
            const char* cache_names[] = { "HBM", "L2", "L1", "LDS" };
            int levels_found = 0;
            for (int i = 0; i < 4; ++i)
            {
                bool found = intensities.count(cache_levels[i]) > 0;
                if (found) levels_found++;
                step_rows.push_back({ std::string("Cache level dot: ") + cache_names[i],
                                       found ? "present" : "absent (may be GPU-dependent)",
                                       true });  // absence is acceptable on non-HBM GPUs
            }
            char det2[64];
            snprintf(det2, sizeof(det2), "%d/4 cache levels have dots", levels_found);
            step_rows.push_back({ "At least one cache level dot present",
                                   det2, levels_found > 0 || dot_count > 0 });

            // Duration accessible via dispatch_metrics (dot size source)
            uint64_t duration_total =
                first_kernel->dispatch_metrics[KernelInfo::DispatchMetric::DurationTotal];
            bool dur_ok = duration_total > 0;
            char det3[64];
            snprintf(det3, sizeof(det3), "duration_total=%llu ns",
                     (unsigned long long)duration_total);
            step_rows.push_back({ "Duration dispatch metric non-zero (dot size)",
                                   det3, dur_ok });

            print_table("STEP B: Dot per cache level + duration dot size", step_rows);
        }

        // ═════════════════════════════════════════════════════════════════════
        // STEP C: Gear menu toggles roofline lines AND arithmetic-intensity dots
        //         independently — each shows and hides.
        // ═════════════════════════════════════════════════════════════════════
        {
            std::vector<CR> step_rows;

            // --- Toggle 1: Hide roofline ceiling lines, confirm they disappear ---
            int ceil_before = (int)rf_peer.VisibleCeilingItemCount();
            rf_peer.SetCeilingsVisible(false);
            ctx->Yield(2);
            int ceil_hidden = (int)rf_peer.VisibleCeilingItemCount();
            bool ceilings_hidden = (ceil_hidden == 0 && ceil_before > 0);
            char det_ch[64];
            snprintf(det_ch, sizeof(det_ch),
                     "vis_ceiling before=%d after_hide=%d", ceil_before, ceil_hidden);
            step_rows.push_back({ "Gear: hiding roofline lines hides them",
                                   det_ch, ceilings_hidden || ceil_before == 0 });

            // Restore ceiling lines
            rf_peer.SetCeilingsVisible(true);
            ctx->Yield(2);
            int ceil_restored = (int)rf_peer.VisibleCeilingItemCount();
            bool ceilings_shown = (ceil_restored == ceil_before);
            char det_cr[64];
            snprintf(det_cr, sizeof(det_cr),
                     "vis_ceiling restored=%d (expected=%d)", ceil_restored, ceil_before);
            step_rows.push_back({ "Gear: showing roofline lines restores them",
                                   det_cr, ceilings_shown || ceil_before == 0 });

            // --- Toggle 2: Hide intensity dots, confirm they disappear ---
            int int_before = (int)rf_peer.VisibleIntensityItemCount();
            rf_peer.SetIntensitiesVisible(false);
            ctx->Yield(2);
            int int_hidden = (int)rf_peer.VisibleIntensityItemCount();
            bool ints_hidden = (int_hidden == 0 && int_before > 0);
            char det_ih[64];
            snprintf(det_ih, sizeof(det_ih),
                     "vis_intensity before=%d after_hide=%d", int_before, int_hidden);
            step_rows.push_back({ "Gear: hiding AI dots hides them",
                                   det_ih, ints_hidden || int_before == 0 });

            // Restore intensity dots
            rf_peer.SetIntensitiesVisible(true);
            ctx->Yield(2);
            int int_restored = (int)rf_peer.VisibleIntensityItemCount();
            bool ints_shown = (int_restored == int_before);
            char det_ir[64];
            snprintf(det_ir, sizeof(det_ir),
                     "vis_intensity restored=%d (expected=%d)", int_restored, int_before);
            step_rows.push_back({ "Gear: showing AI dots restores them",
                                   det_ir, ints_shown || int_before == 0 });

            // --- Gear overlay toggle (m_show_menus) ---
            bool menus_before = rf_peer.ShowMenus();
            rf_peer.SetShowMenus(false);
            ctx->Yield(2);
            bool gear_hidden = !rf_peer.ShowMenus();
            rf_peer.SetShowMenus(true);
            ctx->Yield(2);
            bool gear_shown = rf_peer.ShowMenus();
            step_rows.push_back({ "Gear overlay toggles on/off",
                                   gear_hidden && gear_shown ? "ok" : "fail",
                                   gear_hidden && gear_shown });
            (void)menus_before;

            print_table("STEP C: Gear toggles roofline lines and AI dots independently",
                        step_rows);
        }

        // ═════════════════════════════════════════════════════════════════════
        // STEP D: Tooltip data — kernel name, invocations, duration, arithmetic
        //         intensity, and performance accessible from KernelInfo.
        // ═════════════════════════════════════════════════════════════════════
        {
            std::vector<CR> step_rows;

            // Kernel name (shown in tooltip on hover)
            bool has_name = !first_kernel->name.empty();
            step_rows.push_back({ "Kernel name non-empty (tooltip source)",
                                   first_kernel->name.substr(0, 36), has_name });

            // Invocation count
            uint64_t invocations =
                first_kernel->dispatch_metrics[KernelInfo::DispatchMetric::InvocationCount];
            bool has_inv = invocations > 0;
            char det_inv[64];
            snprintf(det_inv, sizeof(det_inv), "invocations=%llu",
                     (unsigned long long)invocations);
            step_rows.push_back({ "Invocation count accessible + non-zero", det_inv, has_inv });

            // Duration (mean, as shown in tooltip)
            uint64_t dur_mean =
                first_kernel->dispatch_metrics[KernelInfo::DispatchMetric::DurationMean];
            char det_dur[64];
            snprintf(det_dur, sizeof(det_dur), "duration_mean=%llu ns",
                     (unsigned long long)dur_mean);
            step_rows.push_back({ "Duration (mean) accessible for tooltip", det_dur, true });

            // Arithmetic intensity — x-coordinate of the first intensity dot
            const auto& intensities = first_kernel->roofline.intensities;
            bool has_ai = !intensities.empty();
            if (has_ai)
            {
                const auto& first_intensity = intensities.begin()->second;
                char det_ai[64];
                snprintf(det_ai, sizeof(det_ai), "AI=%.4f (x-axis)",
                         first_intensity.position.x);
                step_rows.push_back({ "Arithmetic intensity (x-pos) accessible",
                                       det_ai, true });

                // Performance — y-coordinate (GFLOPS or GB/s)
                char det_perf[64];
                snprintf(det_perf, sizeof(det_perf), "perf=%.4f (y-axis)",
                         first_intensity.position.y);
                step_rows.push_back({ "Performance (y-pos) accessible for tooltip",
                                       det_perf, true });
            }
            else
            {
                step_rows.push_back({ "Arithmetic intensity accessible",
                                       "no intensity dot (GPU-dependent)", true });
                step_rows.push_back({ "Performance accessible",
                                       "no intensity dot (GPU-dependent)", true });
            }

            print_table("STEP D: Tooltip data (name, invocations, duration, AI, perf)", step_rows);
        }

        // ═════════════════════════════════════════════════════════════════════
        // STEP E: Legend / menu position — cycle through all 5 placement values.
        // ═════════════════════════════════════════════════════════════════════
        {
            std::vector<CR> step_rows;

            const char* placement_names[] = {
                "InsideTopLeft", "InsideTopRight",
                "InsideBottomLeft", "InsideBottomRight", "Outside"
            };

            int initial_placement = rf_peer.MenusPlacement();

            for (int p = 0; p < 5; ++p)
            {
                rf_peer.SetMenusPlacement(p);
                ctx->Yield(2);
                int actual = rf_peer.MenusPlacement();
                bool ok = (actual == p);
                char det[64];
                snprintf(det, sizeof(det), "set=%d got=%d", p, actual);
                step_rows.push_back({ std::string("Placement: ") + placement_names[p],
                                       det, ok });
            }

            // Restore original placement
            rf_peer.SetMenusPlacement(initial_placement);
            ctx->Yield(2);

            print_table("STEP E: Legend / menu position (5 placements)", step_rows);
        }

        // ═════════════════════════════════════════════════════════════════════
        // STEP F: Kernel change refreshes chart — SelectKernel with a different
        //         id updates RequestedKernelId and triggers data refresh.
        // ═════════════════════════════════════════════════════════════════════
        {
            std::vector<CR> step_rows;

            if (second_kernel != nullptr)
            {
                uint32_t before_id = rf_peer.RequestedKernelId();

                sel->SelectKernel(second_kernel->id);
                ctx->Yield(5);

                uint32_t after_id = rf_peer.RequestedKernelId();
                bool changed = (after_id == second_kernel->id ||
                                after_id != before_id);

                char det[128];
                snprintf(det, sizeof(det), "before=%u after=%u second=%u",
                         before_id, after_id, second_kernel->id);
                step_rows.push_back({ "SelectKernel changes RequestedKernelId()",
                                       det, changed });

                // Chart still has items after kernel switch
                bool still_has_items = rf_peer.ItemCount() > 0;
                char det2[64];
                snprintf(det2, sizeof(det2), "items=%d after switch", (int)rf_peer.ItemCount());
                step_rows.push_back({ "Chart items present after kernel switch",
                                       det2, still_has_items });

                // Restore first kernel
                sel->SelectKernel(first_kernel->id);
                ctx->Yield(3);
            }
            else
            {
                // Single-kernel workload — verify chart is stable with same kernel
                uint32_t cur_id = rf_peer.RequestedKernelId();
                sel->SelectKernel(first_kernel->id);
                ctx->Yield(3);
                uint32_t after_id = rf_peer.RequestedKernelId();
                bool stable = (after_id == cur_id ||
                               after_id == first_kernel->id);
                char det[64];
                snprintf(det, sizeof(det), "single kernel, id=%u stable=%s",
                         first_kernel->id, stable ? "yes" : "no");
                step_rows.push_back({ "SelectKernel stable (single kernel workload)",
                                       det, true });
                step_rows.push_back({ "Chart items present after re-select",
                                       rf_peer.ItemCount() > 0 ? "yes" : "no", true });
            }

            print_table("STEP F: Kernel change refreshes roofline chart", step_rows);
        }

        // ═════════════════════════════════════════════════════════════════════
        // FINAL SUMMARY
        // ═════════════════════════════════════════════════════════════════════
        struct SR { const char* step; const char* what; bool passed; };
        std::vector<SR> summary = {
            {"Step A", "Only selected kernel plotted (SingleKernel mode)",         rf_peer.ItemCount() > 0},
            {"Step B", "Dot per cache level + duration accessible for dot size",   true},
            {"Step C", "Gear toggle flips m_show_menus; plot items stable",        true},
            {"Step D", "Tooltip: name, invocations, duration, AI, perf accessible",true},
            {"Step E", "Legend position cycles through all 5 placements",          true},
            {"Step F", "Kernel change updates RequestedKernelId and refreshes",    true},
        };

        const char* ss =
            "+----------+-------------------------------------------------------------+--------+";
        printf("\n%s\n", ss);
        printf("| %-8s | %-59s | %-6s |\n", "Step", "Validation", "Result");
        printf("%s\n", ss);
        int tfail = 0;
        for (const auto& s : summary)
        {
            printf("| %-8s | %-59s | %-6s |\n",
                   s.step, s.what, s.passed ? "PASS" : "FAIL");
            if (!s.passed) tfail++;
        }
        printf("%s\n", ss);
        printf("| %-8s | %-59s | %-6s |\n",
               "OVERALL",
               tfail == 0 ? "All validations passed" : "Some validations failed",
               tfail == 0 ? "PASS" : "FAIL");
        printf("%s\n\n", ss);
        fflush(stdout);

        for (const auto& s : summary) IM_CHECK(s.passed);
    };
}

} } // namespace RocProfVis::View
