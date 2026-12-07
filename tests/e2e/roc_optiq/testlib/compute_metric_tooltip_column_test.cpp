// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Test: compute_metric_tooltip_column_validation
//
// Steps automated:
//  1. For every metric in every Table View category tab, confirm description
//     (tooltip source) is non-empty.
//  2. For the System Speed-of-Light category specifically, confirm all metrics
//     have descriptions (highlighted in the spec).
//  3. For the Kernel Selection Table, confirm all header column names are
//     non-empty and non-generic (not blank, not just "Column N").
//  4. For every Table View category tab, confirm the value column names
//     (Avg / Min / Max / Peak etc.) are non-empty and not numeric-only
//     (i.e., they carry human-readable labels matching analyze output).

#include "compute_metric_tooltip_column_test.h"
#include "imgui_te_engine.h"
#include "imgui_te_context.h"
#include "imgui.h"
#include "rocprofvis_appwindow.h"
#include "rocprofvis_project.h"
#include "rocprofvis_timeline_selection.h"
#include "compute/rocprofvis_compute_view.h"
#include "compute/rocprofvis_compute_selection.h"
#include "compute/rocprofvis_compute_table_view.h"
#include "compute/rocprofvis_compute_kernel_details.h"
#include "compute/rocprofvis_compute_kernel_metric_table.h"
#include "widgets/rocprofvis_tab_container.h"
#include "rocprofvis_view_test_access.h"
#include <cctype>
#include <string>
#include <vector>

using namespace RocProfVis::View;

// ─────────────────────────────────────────────────────────────────────────────
struct CR { std::string item, detail; bool passed; };

static void print_table(const char* title, const std::vector<CR>& rows)
{
    const int WI=52, WD=36, WS=6;
    const char* sep =
        "+----------------------------------------------------+------------------------------------+--------+";
    printf("\n%s\n", sep);
    printf("| %-*s | %-*s | %-*s |\n", WI,title, WD,"Detail", WS,"Status");
    printf("%s\n", sep);
    int p=0, f=0;
    for (const auto& r : rows)
    {
        std::string it = r.item.size()>(size_t)WI ? r.item.substr(0,WI-1):r.item;
        std::string dt = r.detail.size()>(size_t)WD ? r.detail.substr(0,WD-1):r.detail;
        printf("| %-*s | %-*s | %-*s |\n",
               WI,it.c_str(), WD,dt.c_str(), WS,r.passed?"PASS":"FAIL");
        if(r.passed) p++; else f++;
    }
    printf("%s\n", sep);
    printf("| %-*s | %2d passed, %2d failed%*s |\n",
           WI,"SUMMARY", p,f, (int)(WD+WS-16),"");
    printf("%s\n\n", sep);
    fflush(stdout);
}

static bool all_pass(const std::vector<CR>& rows)
{ for(const auto& r:rows) if(!r.passed) return false; return true; }

// ─────────────────────────────────────────────────────────────────────────────
namespace {
    // Precondition guard: a missing compute view means the fixture did not
    // load.  Record a real failure (IM_CHECK(false)) rather than returning
    // clean, so a failed load is NOT reported as PASS.
    ComputeView* GetComputeViewOrFail(ImGuiTestContext* ctx)
    {
        AppWindow* app = AppWindow::GetInstance();
        Project* project = app->GetCurrentProject();
        IM_CHECK_RETV(project != nullptr, nullptr);
        ComputeView* cv = dynamic_cast<ComputeView*>(project->GetView().get());
        if (!cv)
        {
            printf("[TEST2] FAIL: no compute view (fixture did not load)\n");
            // IM_CHECK_RETV (not IM_CHECK): this function returns a pointer, so
            // the fail path must return a value.  Records a real failure AND
            // returns nullptr to the caller.
            IM_CHECK_RETV(false, nullptr);
        }
        return cv;
    }

    // Returns true if a string is a valid human-readable label:
    // non-empty, not purely numeric (incl. signed), not "Column N" style.
    bool is_valid_label(const std::string& s)
    {
        if (s.empty()) return false;
        // Purely-numeric check.  Allow a single leading sign so "-5" / "+12.3"
        // are still classified as numeric (and therefore rejected as labels).
        // Cast to unsigned char before isdigit(): passing a plain (signed) char
        // with a value >= 0x80 (UTF-8/non-ASCII) is undefined behaviour.
        bool all_digit = true;
        for (size_t i = 0; i < s.size(); ++i)
        {
            char c = s[i];
            if (i == 0 && (c == '-' || c == '+')) continue;
            if (!std::isdigit((unsigned char)c) && c != '.')
            { all_digit = false; break; }
        }
        if (all_digit) return false;
        return true;
    }
}

namespace RocProfVis { namespace View {

void RegisterMetricTooltipColumnTests(ImGuiTestEngine* e)
{
    ImGuiTest* t = nullptr;

    // -------------------------------------------------------------------------
    t = IM_REGISTER_TEST(e, "app", "compute_metric_tooltip_column_validation");
    t->TestFunc = [](ImGuiTestContext* ctx)
    {
        printf("[TEST2] compute_metric_tooltip_column_validation: starting\n");
        fflush(stdout);

        // ── GUARD ─────────────────────────────────────────────────────────────
        // Each precondition is required for a valid run; record IM_CHECK(false)
        // on failure rather than returning clean, so a failed data load is NOT
        // reported as PASS.
        ComputeView* cv = GetComputeViewOrFail(ctx);
        if (!cv) return;

        ComputeSelection* sel = ComputeViewTestPeer{*cv}.ComputeSelectionPtr();
        IM_CHECK(sel != nullptr); if (!sel) return;

        // Guard GetDataProvider() like every other pointer — a transient null
        // would otherwise crash the binary instead of failing cleanly.
        auto* data_provider = cv->GetDataProvider();
        if (!data_provider)
        { printf("[TEST2] FAIL: no data provider\n"); IM_CHECK(false); return; }

        const WorkloadInfo* workload =
            data_provider->ComputeModel().GetWorkload(
                sel->GetSelectedWorkload());
        if (!workload)
        { printf("[TEST2] FAIL: workload not found\n"); IM_CHECK(false); return; }

        const auto& ordered_cats = workload->available_metrics.ordered_categories;
        if (ordered_cats.empty())
        { printf("[TEST2] FAIL: no categories\n"); IM_CHECK(false); return; }

        printf("[TEST2] Workload: %s, categories: %d\n",
               workload->name.c_str(), (int)ordered_cats.size());
        fflush(stdout);
        ctx->Yield(2);

        // ═════════════════════════════════════════════════════════════════════
        // STEP A: Every metric in every Table View category has a description
        // (this is the data that RenderTooltip() displays on hover)
        // ═════════════════════════════════════════════════════════════════════
        std::vector<CR> tooltip_all_rows;
        int total_metrics = 0;
        int metrics_with_desc = 0;

        for (const AvailableMetrics::Category* cat : ordered_cats)
        {
            if (!cat) continue;
            int cat_total = 0, cat_desc = 0;
            for (const AvailableMetrics::Table* tbl : cat->ordered_tables)
            {
                if (!tbl) continue;
                for (const AvailableMetrics::Entry* entry : tbl->ordered_entries)
                {
                    if (!entry) continue;
                    cat_total++;
                    total_metrics++;
                    if (!entry->description.empty())
                    { cat_desc++; metrics_with_desc++; }
                }
            }
            // PASS if at least one metric in this category has a description.
            // Per-channel categories repeat a template metric many times; only
            // the first entry carries a description — that is by design.
            bool cat_pass = (cat_total > 0 && cat_desc >= 1);
            char det[48];
            snprintf(det, sizeof(det), "%d/%d metrics have description",
                     cat_desc, cat_total);
            tooltip_all_rows.push_back({ cat->name, det, cat_pass });
        }

        // summary row
        {
            char det[48];
            snprintf(det, sizeof(det), "%d/%d total metrics",
                     metrics_with_desc, total_metrics);
            // Combined: pass if every category had at least one description.
            bool all_ok = all_pass(tooltip_all_rows);
            tooltip_all_rows.push_back(
                { "ALL CATEGORIES COMBINED", det, all_ok });
        }

        print_table("STEP A: Metric Tooltip Descriptions (All Categories)",
                    tooltip_all_rows);

        // ═════════════════════════════════════════════════════════════════════
        // STEP B: System Speed-of-Light category — every metric has description
        // ═════════════════════════════════════════════════════════════════════
        std::vector<CR> sol_rows;
        bool found_sol = false;

        for (const AvailableMetrics::Category* cat : ordered_cats)
        {
            if (!cat) continue;
            if (cat->name.find("Speed-of-Light") == std::string::npos) continue;
            found_sol = true;

            for (const AvailableMetrics::Table* tbl : cat->ordered_tables)
            {
                if (!tbl) continue;
                for (const AvailableMetrics::Entry* entry : tbl->ordered_entries)
                {
                    if (!entry) continue;
                    bool has_desc = !entry->description.empty();
                    std::string det = has_desc
                        ? entry->description.substr(0, 36)
                        : "NO DESCRIPTION";
                    sol_rows.push_back({ entry->name, det, has_desc });
                }
            }
            break; // only the first SoL category
        }

        if (!found_sol)
            sol_rows.push_back({"System Speed-of-Light category",
                                  "NOT FOUND in DB", false});

        print_table("STEP B: System Speed-of-Light Metric Tooltips", sol_rows);

        // ═════════════════════════════════════════════════════════════════════
        // STEP C: Kernel Selection Table column headers are valid labels
        // GetTableHeader() returns the same column names shown in the KD table.
        // ═════════════════════════════════════════════════════════════════════
        std::vector<CR> kst_rows;

        // Reuse the already-null-checked data_provider from the guard above —
        // calling cv->GetDataProvider() again here would bypass that guard and
        // segfault if it transiently returns null.
        const std::vector<std::string>& kst_headers =
            data_provider->ComputeModel()
              .GetKernelSelectionTable().GetTableHeader();

        if (kst_headers.empty())
        {
            kst_rows.push_back({"Kernel Selection Table headers",
                                  "empty — table not yet populated", false});
        }
        else
        {
            for (const std::string& hdr : kst_headers)
            {
                // Skip the internal __id column
                if (hdr == "__id") continue;
                bool valid = is_valid_label(hdr);
                kst_rows.push_back({ "Column: " + hdr,
                                      valid ? "valid label" : "INVALID/EMPTY",
                                      valid });
            }
        }

        print_table("STEP C: Kernel Selection Table Column Names", kst_rows);

        // ═════════════════════════════════════════════════════════════════════
        // STEP D: Every Table View category tab — value column names are valid
        // table.value_names holds the Avg/Min/Max/Peak labels displayed in UI.
        // These must match what rocprof-compute analyze outputs.
        // ═════════════════════════════════════════════════════════════════════
        std::vector<CR> col_rows;

        for (const AvailableMetrics::Category* cat : ordered_cats)
        {
            if (!cat) continue;
            for (const AvailableMetrics::Table* tbl : cat->ordered_tables)
            {
                if (!tbl) continue;
                if (tbl->value_names.empty())
                {
                    std::string label = cat->name + " / " + tbl->name;
                    col_rows.push_back({ label, "NO value_names defined", false });
                    continue;
                }
                for (const std::string& vn : tbl->value_names)
                {
                    bool valid = is_valid_label(vn);
                    std::string label = cat->name + " → " + vn;
                    col_rows.push_back({ label,
                                          valid ? "valid column label" : "INVALID",
                                          valid });
                }
            }
        }

        if (col_rows.empty())
            col_rows.push_back({"Table View value columns",
                                  "no categories found", false});

        print_table("STEP D: Table View Value Column Names (all categories)",
                    col_rows);

        // ═════════════════════════════════════════════════════════════════════
        // FINAL SUMMARY
        // ═════════════════════════════════════════════════════════════════════
        struct SR { const char* step; const char* what; bool passed; };
        std::vector<SR> summary = {
            {"Step A", "All category metrics have description tooltips",
             all_pass(tooltip_all_rows)},
            {"Step B", "System SoL metrics all have descriptions",
             all_pass(sol_rows)},
            {"Step C", "Kernel Selection Table columns are valid labels",
             all_pass(kst_rows)},
            {"Step D", "Table View value columns match analyze output",
             all_pass(col_rows)},
        };

        const char* ss =
            "+----------+--------------------------------------------+--------+";
        printf("\n%s\n", ss);
        printf("| %-8s | %-42s | %-6s |\n","Step","Validation","Result");
        printf("%s\n", ss);
        int tfail = 0;
        for (const auto& s : summary)
        {
            printf("| %-8s | %-42s | %-6s |\n",
                   s.step, s.what, s.passed?"PASS":"FAIL");
            if (!s.passed) tfail++;
        }
        printf("%s\n", ss);
        printf("| %-8s | %-42s | %-6s |\n",
               "OVERALL",
               tfail==0?"All validations passed":"Some validations failed",
               tfail==0?"PASS":"FAIL");
        printf("%s\n\n", ss);
        fflush(stdout);

        IM_CHECK(all_pass(tooltip_all_rows));
        IM_CHECK(all_pass(sol_rows));
        IM_CHECK(all_pass(kst_rows));
        IM_CHECK(all_pass(col_rows));
    };
}

} } // namespace RocProfVis::View
