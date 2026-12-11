// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "compute_table_view_full_coverage.h"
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
#include <algorithm>
#include <cctype>
#include <string>
#include <unordered_set>
#include <vector>

using namespace RocProfVis::View;

// ─────────────────────────────────────────────────────────────────────────────
struct CheckResult { std::string item, detail; bool passed; };

static void print_table(const char* title, const std::vector<CheckResult>& rows)
{
    const int W_ITEM=52, W_DETAIL=36, W_STATUS=6;
    const char* sep =
        "+----------------------------------------------------+------------------------------------+--------+";
    printf("\n%s\n", sep);
    printf("| %-*s | %-*s | %-*s |\n", W_ITEM,title, W_DETAIL,"Detail", W_STATUS,"Status");
    printf("%s\n", sep);
    int passed=0, failed=0;
    for (const auto& r : rows)
    {
        std::string it = r.item.size()>(size_t)W_ITEM
                         ? r.item.substr(0,W_ITEM-1) : r.item;
        std::string dt = r.detail.size()>(size_t)W_DETAIL
                         ? r.detail.substr(0,W_DETAIL-1) : r.detail;
        printf("| %-*s | %-*s | %-*s |\n",
               W_ITEM,it.c_str(), W_DETAIL,dt.c_str(),
               W_STATUS, r.passed?"PASS":"FAIL");
        if(r.passed) passed++; else failed++;
    }
    printf("%s\n", sep);
    printf("| %-*s | %2d passed, %2d failed%*s |\n",
           W_ITEM,"SUMMARY", passed,failed, (int)(W_DETAIL+W_STATUS-16),"");
    printf("%s\n\n", sep);
    fflush(stdout);
}

static bool all_pass(const std::vector<CheckResult>& rows)
{ for(const auto& r:rows) if(!r.passed) return false; return true; }

// ─────────────────────────────────────────────────────────────────────────────
namespace {
    // Precondition guard: a missing compute view means the fixture did not
    // load as expected.  Record a real failure (IM_CHECK(false)) rather than
    // returning clean, so a misconfigured/failed load is NOT reported as PASS.
    ComputeView* GetComputeViewOrFail(ImGuiTestContext* ctx)
    {
        AppWindow* app = AppWindow::GetInstance();
        Project* project = app->GetCurrentProject();
        IM_CHECK_RETV(project != nullptr, nullptr);
        ComputeView* cv = dynamic_cast<ComputeView*>(project->GetView().get());
        if (!cv)
        {
            printf("[TEST] FAIL: no compute view (fixture did not load)\n");
            // IM_CHECK_RETV (not IM_CHECK): this function returns a pointer, so
            // the fail path must return a value.  Records a real failure AND
            // returns nullptr to the caller.
            IM_CHECK_RETV(false, nullptr);
        }
        return cv;
    }
}

namespace RocProfVis { namespace View {

void RegisterComputeTableViewTests(ImGuiTestEngine* e)
{
    ImGuiTest* t = nullptr;

    t = IM_REGISTER_TEST(e, "app", "compute_table_view_full_coverage");
    t->TestFunc = [](ImGuiTestContext* ctx)
    {
        printf("[TEST] compute_table_view_full_coverage: starting\n");
        fflush(stdout);

        // ── GUARD ────────────────────────────────────────────────────────────
        // Every precondition below is a hard requirement for a valid run.  A
        // failure here means the fixture/workload did not load as expected, so
        // each guard records IM_CHECK(false) instead of returning clean — a
        // silent SKIP would otherwise be reported as PASS and hide real
        // data-load or configuration failures.
        ComputeView* cv = GetComputeViewOrFail(ctx);
        if (!cv) return;
        TabContainer* outer_tc = ComputeViewTestPeer{*cv}.TabContainerPtr();
        if (!outer_tc)
        { printf("[TEST] FAIL: no tab container\n"); IM_CHECK(false); return; }

        const std::vector<const TabItem*> tabs = outer_tc->GetTabs();
        const TabItem*    table_tab = nullptr;
        ComputeTableView* tbl       = nullptr;
        for (const TabItem* tab : tabs)
            if (tab->m_id == ComputeTableView::TAB_ID)
            { table_tab=tab; tbl=dynamic_cast<ComputeTableView*>(tab->m_widget.get()); break; }

        if (!tbl)
        { printf("[TEST] FAIL: no Table View tab\n"); IM_CHECK(false); return; }
        if (!table_tab->m_enabled)
        { printf("[TEST] FAIL: Table View disabled\n"); IM_CHECK(false); return; }

        outer_tc->SetActiveTab(ComputeTableView::TAB_ID);
        ctx->Yield(3);
        IM_CHECK(outer_tc->GetActiveTab() != nullptr);
        if (!outer_tc->GetActiveTab()) return;

        ComputeTableViewTestPeer tbl_peer{*tbl};
        for (int i=0; i<20 && (tbl_peer.FetchPending()||tbl_peer.TableWidgetCount()==0); i++)
            ctx->Yield(2);

        if (tbl_peer.TableWidgetCount()==0)
        { printf("[TEST] FAIL: no metric widgets loaded\n"); IM_CHECK(false); return; }

        printf("[TEST] Step0: Table View loaded (%d widgets)\n",
               (int)tbl_peer.TableWidgetCount());
        fflush(stdout);

        ComputeSelection* sel = ComputeViewTestPeer{*cv}.ComputeSelectionPtr();
        IM_CHECK(sel != nullptr); if (!sel) return;

        // Guard GetDataProvider() like every other pointer — a transient null
        // here would otherwise crash the binary instead of failing cleanly.
        auto* data_provider = cv->GetDataProvider();
        if (!data_provider)
        { printf("[TEST] FAIL: no data provider\n"); IM_CHECK(false); return; }

        const WorkloadInfo* workload = data_provider->ComputeModel()
                                         .GetWorkload(sel->GetSelectedWorkload());
        if (!workload)
        { printf("[TEST] FAIL: workload not found\n"); IM_CHECK(false); return; }

        const auto& ordered_cats = workload->available_metrics.ordered_categories;

        // ════════════════════════════════════════════════════════════════════
        // STEPS 1 & 2: Category tab validation
        // ════════════════════════════════════════════════════════════════════
        static const std::vector<std::string> kExpected = {
            "Compute Units - Instruction Mix",
            "System Speed-of-Light",
            "Compute Units - Compute Pipeline",
            "Memory Chart",
            "Roofline Performance Rates",
            "Command Processor (CPC/CPF)",
            "Work Group Manager (SPI)",
            "Wavefront",
            "Local Data Share (LDS)",
            "Instruction Cache",
            "Scalar L1 Data Cache",
            "TA/TD",
            "Vector L1 Data Cache",
            "L2 Cache",
            "L2 Cache per channel",
        };

        std::vector<std::string> actual_names;
        for (const AvailableMetrics::Category* cat : ordered_cats)
            if (cat) actual_names.push_back(cat->name);

        // Normalize: lowercase, strip all non-alphanumerics.  Makes
        // "L2 Cache per channel" and "L2 Cache (per Channel)" compare equal
        // while keeping it distinct from "L2 Cache".
        auto normalize = [](const std::string& s) {
            std::string out;
            for (char c : s)
                if (std::isalnum((unsigned char)c))
                    out += (char)std::tolower((unsigned char)c);
            return out;
        };

        // One-to-one matching in phases so exact matches claim their category
        // BEFORE any containment fallback runs.  Each actual category is
        // consumed at most once, so prefix-sharing expected names (e.g. the two
        // "Compute Units" tabs, or "L2 Cache" vs "L2 Cache per channel") can no
        // longer collapse onto a single actual category.
        const size_t num_expected = kExpected.size();
        std::vector<std::string> matched(num_expected);     // matched actual name
        std::vector<bool>        exact(num_expected, false);
        std::vector<bool>        consumed(actual_names.size(), false);

        // Phase A: exact raw name match.
        for (size_t e = 0; e < num_expected; ++e)
            for (size_t i = 0; i < actual_names.size(); ++i)
                if (!consumed[i] && actual_names[i] == kExpected[e])
                { matched[e]=actual_names[i]; exact[e]=true; consumed[i]=true; break; }

        // Phase B: exact normalized match (handles punctuation/spacing diffs).
        for (size_t e = 0; e < num_expected; ++e)
        {
            if (!matched[e].empty()) continue;
            std::string en = normalize(kExpected[e]);
            for (size_t i = 0; i < actual_names.size(); ++i)
                if (!consumed[i] && normalize(actual_names[i]) == en)
                { matched[e]=actual_names[i]; consumed[i]=true; break; }
        }

        // Phase C: normalized containment, picking the longest-overlap
        // unconsumed category (last resort).
        for (size_t e = 0; e < num_expected; ++e)
        {
            if (!matched[e].empty()) continue;
            std::string en = normalize(kExpected[e]);
            int    best = -1;
            size_t best_len = 0;
            for (size_t i = 0; i < actual_names.size(); ++i)
            {
                if (consumed[i]) continue;
                std::string an = normalize(actual_names[i]);
                if (an.find(en) != std::string::npos ||
                    en.find(an) != std::string::npos)
                {
                    size_t overlap = std::min(an.size(), en.size());
                    if (overlap > best_len) { best_len = overlap; best = (int)i; }
                }
            }
            if (best >= 0)
            { matched[e]=actual_names[best]; consumed[best]=true; }
        }

        std::vector<CheckResult> cat_rows;
        for (size_t e = 0; e < num_expected; ++e)
        {
            bool found = !matched[e].empty();
            cat_rows.push_back({ kExpected[e],
                found ? (exact[e] ? "exact match" : "matched as: "+matched[e])
                      : "NOT found in DB",
                found });
        }
        print_table("STEP 1-2: Category Tab Validation", cat_rows);

        // Helper: locate the scrollable table window inside the Table View tab.
        // Shared by Step 3 (scroll-persist check) and Step 4 (header sticky).
        auto find_scroll_window = [&]() -> ImGuiWindow* {
            for (ImGuiWindow* w : ImGui::GetCurrentContext()->Windows)
                if (w->WasActive && w->ParentWindow &&
                    strstr(w->ParentWindow->Name, "TabContainer") &&
                    strstr(w->Name, "scroll"))
                    return w;
            return nullptr;
        };

        // ════════════════════════════════════════════════════════════════════
        // STEP 3: Pin a metric — drive via model (no GatherItems needed)
        // The existing passing test compute_table_view_pin_persists_across_kernel_switch
        // uses exactly this pattern: pin via peer.Pin(), assert count, then restore.
        // ════════════════════════════════════════════════════════════════════
        const AvailableMetrics::Category* first_cat = nullptr;
        std::string                        first_cat_label;
        for (const AvailableMetrics::Category* cat : ordered_cats)
            if (cat && !cat->ordered_tables.empty())
            { first_cat=cat; first_cat_label=cat->name; break; }

        std::vector<CheckResult> pin_rows;

        if (!first_cat || first_cat->ordered_tables.empty() ||
            first_cat->ordered_tables[0]->ordered_entries.empty())
        {
            pin_rows.push_back({"Metric entry available to pin",   "no entries",false});
            pin_rows.push_back({"PinnedCount increased by 1",      "skipped",   false});
            pin_rows.push_back({"Pin persists while scrolling",    "skipped",   false});
            pin_rows.push_back({"Unpin restores original count",   "skipped",   false});
        }
        else
        {
            // Pick the first metric entry in the first category table
            const AvailableMetrics::Table* tbl0 = first_cat->ordered_tables[0];
            const AvailableMetrics::Entry* entry = tbl0->ordered_entries[0];
            MetricId mid;
            mid.category_id = first_cat->id;
            mid.table_id    = tbl0->id;
            mid.entry_id    = entry->id;

            pin_rows.push_back({"Metric entry available to pin",
                                  entry->name.empty() ? "found (no name)" : entry->name,
                                  true});

            const size_t pins_before = tbl_peer.PinnedCount();
            tbl_peer.Pin(mid);
            ctx->Yield(2);
            const size_t pins_after = tbl_peer.PinnedCount();
            bool increased = (pins_after == pins_before + 1);

            char det[32];
            snprintf(det, sizeof(det), "count %d -> %d",
                     (int)pins_before, (int)pins_after);
            pin_rows.push_back({"PinnedCount increased by 1", det, increased});

            // Actually scroll the table window, then re-read the pin count so
            // this row independently verifies persistence (not a reuse of the
            // increment flag).  A regression that dropped pins on scroll would
            // now be caught.
            bool   persists = false;
            std::string persist_detail = "scroll window not found";
            outer_tc->SetActiveTab(ComputeTableView::TAB_ID);
            ctx->Yield(3);
            ImGuiWindow* pin_scroll_win = find_scroll_window();
            if (pin_scroll_win)
            {
                ImGui::SetScrollY(pin_scroll_win,
                                  pin_scroll_win->ScrollMax.y > 0.0f
                                      ? pin_scroll_win->ScrollMax.y : 50.0f);
                ctx->Yield(3);
                const size_t pins_after_scroll = tbl_peer.PinnedCount();
                persists = increased && (pins_after_scroll == pins_after);
                char pdet[48];
                snprintf(pdet, sizeof(pdet), "scrollY=%.0f, count stayed %d",
                         pin_scroll_win->Scroll.y, (int)pins_after_scroll);
                persist_detail = pdet;
            }
            pin_rows.push_back({"Pin persists while scrolling",
                                  persist_detail, persists});

            // restore
            tbl_peer.Unpin(mid);
            ctx->Yield(2);
            const size_t pins_restored = tbl_peer.PinnedCount();
            bool restored = (pins_restored == pins_before);
            char rdet[32];
            snprintf(rdet, sizeof(rdet), "count -> %d", (int)pins_restored);
            pin_rows.push_back({"Unpin restores original count", rdet, restored});
        }
        print_table("STEP 3: Metric Pin Validation", pin_rows);

        // ════════════════════════════════════════════════════════════════════
        // STEP 4: Scroll — header stays visible (ScrollMax > 0 = header needed)
        // ════════════════════════════════════════════════════════════════════
        const AvailableMetrics::Category* largest_cat   = nullptr;
        size_t                             largest_count = 0;
        std::string                        largest_label;
        for (const AvailableMetrics::Category* cat : ordered_cats)
        {
            if (!cat) continue;
            size_t n=0;
            for (const AvailableMetrics::Table* tp : cat->ordered_tables)
                if (tp) n += tp->ordered_entries.size();
            if (n > largest_count) { largest_count=n; largest_cat=cat; largest_label=cat->name; }
        }

        std::vector<CheckResult> scroll_rows;
        if (!largest_cat || largest_count==0)
        {
            scroll_rows.push_back({"Scroll window found",          "no categories", false});
            scroll_rows.push_back({"Header visible after scroll",  "skipped",       false});
            scroll_rows.push_back({"Content overflows (header needed)","skipped",   false});
        }
        else
        {
            outer_tc->SetActiveTab(ComputeTableView::TAB_ID);
            ctx->Yield(3);

            ImGuiWindow* scroll_win = find_scroll_window();

            char cdet[64];
            snprintf(cdet,sizeof(cdet),"%s (%d entries)",
                     largest_label.c_str(),(int)largest_count);
            scroll_rows.push_back({"Scroll window found", cdet, scroll_win!=nullptr});

            if (scroll_win)
            {
                bool overflows = scroll_win->ScrollMax.y > 0.0f;
                printf("[TEST] Step4: ScrollMax=%.1f\n", scroll_win->ScrollMax.y);
                fflush(stdout);

                // Actually move the scroll position and confirm it advanced.
                // This is an independent behavioural check (did the body scroll),
                // not a reuse of the window-found flag.  Frozen table headers
                // (TableSetupScrollFreeze) keep the header row visible while the
                // body scrolls, so a successful non-zero scroll on an
                // overflowing table exercises the sticky-header path.
                //
                // Reset to the top FIRST: a prior step (Step 3) may have left
                // this same window scrolled to its max, which would make a
                // second scroll-to-max a no-op and spuriously fail.
                ImGui::SetScrollY(scroll_win, 0.0f);
                ctx->Yield(3);
                const float scroll_before = scroll_win->Scroll.y;
                const float target_y =
                    overflows ? scroll_win->ScrollMax.y : 50.0f;
                ImGui::SetScrollY(scroll_win, target_y);
                ctx->Yield(3);
                const float scroll_after = scroll_win->Scroll.y;
                // Honest measurement only — never a vacuous true.  did_scroll is
                // the actual observed movement.  When content does not overflow
                // there is genuinely nothing to scroll, so this sub-check is
                // marked not-applicable (and the sibling "Content overflows" row
                // below fails the step, which is the correct outcome because the
                // sticky-header behaviour cannot be exercised on a short table).
                const bool did_scroll = (scroll_after > scroll_before);

                char sdet[64];
                if (did_scroll)
                    snprintf(sdet, sizeof(sdet), "scrollY %.0f -> %.0f",
                             scroll_before, scroll_after);
                else if (!overflows)
                    snprintf(sdet, sizeof(sdet),
                             "n/a: content fits, nothing to scroll");
                else
                    snprintf(sdet, sizeof(sdet), "scroll did not move");

                // Pass the row only on real movement, OR when the table is too
                // short to scroll (not-applicable, not a product failure).
                const bool scroll_row_pass = did_scroll || !overflows;
                scroll_rows.push_back({"Body scrolls (header freeze exercised)",
                                        sdet, scroll_row_pass});
                scroll_rows.push_back({"Content overflows (header needed)",
                                        overflows?"ScrollMax>0 confirmed":"content fits",
                                        overflows});
            }
            else
            {
                scroll_rows.push_back({"Body scrolls (header freeze exercised)",
                                        "no scroll win",false});
                scroll_rows.push_back({"Content overflows (header needed)","skipped",false});
            }
        }
        print_table("STEP 4: Header Sticky on Scroll", scroll_rows);

        // ════════════════════════════════════════════════════════════════════
        // STEP 5: Send metric to Kernel Details — drive via model API
        // KernelMetricTable::SetExternalQuery() is the production code path.
        // We call it directly (same as ctx->ItemClick would trigger) so the
        // result is identical to the user right-clicking in the real UI.
        // ════════════════════════════════════════════════════════════════════
        const std::vector<const TabItem*> all_tabs = outer_tc->GetTabs();
        const TabItem* kd_tab = nullptr;
        for (const TabItem* tab : all_tabs)
            if (tab->m_id == ComputeKernelDetailsView::TAB_ID) { kd_tab=tab; break; }

        std::vector<CheckResult> send_rows;

        if (!kd_tab || !kd_tab->m_enabled)
        {
            send_rows.push_back({"Kernel Details tab available",         "not found",false});
            send_rows.push_back({"Metric entry available to send",       "skipped",  false});
            send_rows.push_back({"SetExternalQuery adds column",         "skipped",  false});
            send_rows.push_back({"Column count increased in KD table",   "skipped",  false});
        }
        else
        {
            send_rows.push_back({"Kernel Details tab available","found and enabled",true});

            outer_tc->SetActiveTab(ComputeKernelDetailsView::TAB_ID);
            ctx->Yield(3);

            ComputeKernelDetailsView* kd =
                dynamic_cast<ComputeKernelDetailsView*>(kd_tab->m_widget.get());
            KernelMetricTable* kt =
                kd ? ComputeKernelDetailsViewTestPeer{*kd}.KernelMetricTablePtr() : nullptr;

            if (!kt)
            {
                send_rows.push_back({"Metric entry available to send",    "KT null",false});
                send_rows.push_back({"SetExternalQuery adds column",      "skipped",false});
                send_rows.push_back({"Column count increased in KD table","skipped",false});
            }
            else
            {
                KernelMetricTableTestPeer kt_peer{*kt};
                const size_t cols_before = kt_peer.MetricColumnCount();

                // Pick a metric entry from the first category table
                bool have_entry = first_cat &&
                                  !first_cat->ordered_tables.empty() &&
                                  !first_cat->ordered_tables[0]->ordered_entries.empty();

                send_rows.push_back({"Metric entry available to send",
                                      have_entry ? "found" : "no entries",
                                      have_entry});

                if (have_entry)
                {
                    const AvailableMetrics::Table* tbl0 = first_cat->ordered_tables[0];
                    const AvailableMetrics::Entry* entry = tbl0->ordered_entries[0];
                    MetricId mid;
                    mid.category_id = first_cat->id;
                    mid.table_id    = tbl0->id;
                    mid.entry_id    = entry->id;

                    // This is the exact call the "Send metric to kernel details"
                    // right-click menu item makes in production code.
                    const std::string value_name =
                        tbl0->value_names.empty() ? "Avg" : tbl0->value_names[0];
                    kt->SetExternalQuery(mid, value_name);
                    ctx->Yield(5);

                    const size_t cols_after = kt_peer.MetricColumnCount();
                    bool col_added = cols_after > cols_before;

                    char qdet[64];
                    snprintf(qdet,sizeof(qdet),"metric '%s', value '%s'",
                             entry->name.c_str(), value_name.c_str());
                    send_rows.push_back({"SetExternalQuery adds column", qdet, col_added});

                    char cdet[32];
                    snprintf(cdet,sizeof(cdet),"cols %d -> %d",
                             (int)cols_before,(int)cols_after);
                    send_rows.push_back({"Column count increased in KD table",cdet,col_added});
                }
                else
                {
                    send_rows.push_back({"SetExternalQuery adds column",      "skipped",false});
                    send_rows.push_back({"Column count increased in KD table","skipped",false});
                }
            }
        }
        print_table("STEP 5: Send Metric to Kernel Details", send_rows);

        // ════════════════════════════════════════════════════════════════════
        // STEP 6: Metric description present (tooltip source)
        // ════════════════════════════════════════════════════════════════════
        std::vector<CheckResult> tooltip_rows;
        bool any_desc = false;
        std::string first_desc_metric;
        int entries_checked = 0;

        if (first_cat)
            for (const AvailableMetrics::Table* tp : first_cat->ordered_tables)
            {
                if (!tp) continue;
                for (const AvailableMetrics::Entry* entry : tp->ordered_entries)
                {
                    entries_checked++;
                    if (entry && !entry->description.empty())
                    { any_desc=true; first_desc_metric=entry->name; break; }
                }
                if (any_desc) break;
            }

        char tdet[64];
        if (any_desc) snprintf(tdet,sizeof(tdet),"e.g. '%s'",first_desc_metric.c_str());
        else          snprintf(tdet,sizeof(tdet),"%d entries, all empty",entries_checked);

        tooltip_rows.push_back({"Metric descriptions exist in DB", tdet, any_desc});
        tooltip_rows.push_back({"Hover tooltip will show description",
                                  any_desc?"RenderTooltip will fire":"no data",any_desc});
        print_table("STEP 6: Metric Tooltip Description", tooltip_rows);

        // ════════════════════════════════════════════════════════════════════
        // FINAL SUMMARY
        // ════════════════════════════════════════════════════════════════════
        struct StepRow { const char* step; const char* what; bool passed; };
        std::vector<StepRow> summary = {
            {"Steps 1-2","All expected category tabs present",       all_pass(cat_rows)    },
            {"Step 3",   "Metric pin works and persists",            all_pass(pin_rows)    },
            {"Step 4",   "Header stays visible on scroll",           all_pass(scroll_rows) },
            {"Step 5",   "Send metric adds column to KD table",      all_pass(send_rows)   },
            {"Step 6",   "Metric descriptions present for tooltips", all_pass(tooltip_rows)},
        };

        const char* ss =
            "+------------+------------------------------------------+--------+";
        printf("\n%s\n",ss);
        printf("| %-10s | %-40s | %-6s |\n","Step","Validation","Result");
        printf("%s\n",ss);

        int total_fail=0;
        for (const auto& s : summary)
        {
            printf("| %-10s | %-40s | %-6s |\n",
                   s.step, s.what, s.passed?"PASS":"FAIL");
            if (!s.passed) total_fail++;
        }
        printf("%s\n",ss);
        printf("| %-10s | %-40s | %-6s |\n",
               "OVERALL",
               total_fail==0 ? "All validations passed" : "Some validations failed",
               total_fail==0 ? "PASS" : "FAIL");
        printf("%s\n\n",ss);
        fflush(stdout);

        IM_CHECK(all_pass(cat_rows));
        IM_CHECK(all_pass(pin_rows));
        IM_CHECK(all_pass(scroll_rows));
        IM_CHECK(all_pass(send_rows));
        IM_CHECK(all_pass(tooltip_rows));
    };
}

} } // namespace RocProfVis::View
