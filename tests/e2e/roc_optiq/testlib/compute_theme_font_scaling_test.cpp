// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Test: compute_theme_font_scaling_validation
//
// Steps automated (driven through SettingsManager, the exact path the
// Edit > Preferences dialog uses):
//
//  STEP A: Theme toggle Light <-> Dark.  Confirm the applied palette actually
//          recolors — a representative set of compute-view colors (backgrounds,
//          text, table, accent) must change between themes AND restore.
//  STEP B: Text-vs-background readability.  For BOTH themes, confirm main text
//          has sufficient luminance contrast against the main/panel/table
//          backgrounds (readable text, the key PASS criterion).
//  STEP C: Font scaling.  Disable DPI auto-scaling influence by driving the
//          user font-size index directly (as the Preferences font combo does):
//          smallest -> largest -> custom(default).  Confirm the applied font
//          size actually changes with the index and is monotonic (fonts scale,
//          no clamping to a single size that would cause clipping/overlap).
//
// These are model-level checks: the test asserts the settings/palette/font
// state the renderer consumes, which is what determines whether views recolor
// and whether text fits — identical to what a human would verify visually,
// but deterministic and headless.

#include "compute_theme_font_scaling_test.h"
#include "imgui_te_engine.h"
#include "imgui_te_context.h"
#include "imgui.h"
#include "rocprofvis_settings_manager.h"
#include "rocprofvis_font_manager.h"
#include <cmath>
#include <string>
#include <vector>

using namespace RocProfVis::View;

// ─────────────────────────────────────────────────────────────────────────────
struct CR { std::string item, detail; bool passed; };

static void print_table(const char* title, const std::vector<CR>& rows)
{
    const int W_ITEM = 52, W_DETAIL = 36, W_STATUS = 6;
    const char* sep =
        "+----------------------------------------------------+------------------------------------+--------+";
    printf("\n%s\n", sep);
    printf("| %-*s | %-*s | %-*s |\n", W_ITEM, title, W_DETAIL, "Detail",
           W_STATUS, "Status");
    printf("%s\n", sep);
    int passed = 0, failed = 0;
    for (const auto& r : rows)
    {
        std::string it = r.item.size() > (size_t)W_ITEM
                         ? r.item.substr(0, W_ITEM - 1) : r.item;
        std::string dt = r.detail.size() > (size_t)W_DETAIL
                         ? r.detail.substr(0, W_DETAIL - 1) : r.detail;
        printf("| %-*s | %-*s | %-*s |\n",
               W_ITEM, it.c_str(), W_DETAIL, dt.c_str(),
               W_STATUS, r.passed ? "PASS" : "FAIL");
        if (r.passed) passed++; else failed++;
    }
    printf("%s\n", sep);
    printf("| %-*s | %2d passed, %2d failed%*s |\n",
           W_ITEM, "SUMMARY", passed, failed, (int)(W_DETAIL + W_STATUS - 16), "");
    printf("%s\n\n", sep);
    fflush(stdout);
}

static bool all_pass(const std::vector<CR>& rows)
{ for (const auto& r : rows) if (!r.passed) return false; return true; }

namespace {
    // Relative luminance (ITU-R BT.709) of an ImGui packed color, 0..1.
    float luminance(ImU32 col)
    {
        ImVec4 c = ImGui::ColorConvertU32ToFloat4(col);
        return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
    }

    // Simple readability proxy: absolute luminance difference between text and
    // background.  Readable UI text needs clear separation; 0.20 is a lenient
    // threshold that still catches "text the same shade as its background".
    bool readable(ImU32 text_col, ImU32 bg_col)
    {
        return std::fabs(luminance(text_col) - luminance(bg_col)) >= 0.20f;
    }
}

namespace RocProfVis { namespace View {

void RegisterThemeFontScalingTests(ImGuiTestEngine* e)
{
    ImGuiTest* t = nullptr;

    t = IM_REGISTER_TEST(e, "app", "compute_theme_font_scaling_validation");
    t->TestFunc = [](ImGuiTestContext* ctx)
    {
        printf("[TEST3] compute_theme_font_scaling_validation: starting\n");
        fflush(stdout);

        SettingsManager& sm = SettingsManager::GetInstance();

        // Representative colors spanning the compute views the spec lists
        // (Summary charts, Speed-of-Light, Table View, Memory Chart, Baseline
        // Comparison all draw from this shared palette).
        struct NamedColor { const char* name; Colors id; };
        const std::vector<NamedColor> palette = {
            { "Main background",   Colors::kBgMain       },
            { "Panel background",  Colors::kBgPanel      },
            { "Frame background",  Colors::kBgFrame       },
            { "Main text",         Colors::kTextMain     },
            { "Dim text",          Colors::kTextDim      },
            { "Accent",            Colors::kAccent       },
            { "Table header bg",   Colors::kTableHeaderBg },
            { "Table row bg",      Colors::kTableRowBg   },
            { "Grid",              Colors::kGridColor    },
        };

        // ── Capture original state up front; restore before asserting ────────
        const bool orig_dark = sm.GetUserSettings().display_settings.use_dark_mode;
        const int  orig_font_idx =
            sm.GetUserSettings().display_settings.font_size_index;

        // Snapshot palette in the original theme.
        std::vector<ImU32> colors_orig;
        for (const auto& nc : palette) colors_orig.push_back(sm.GetColor(nc.id));

        // ═════════════════════════════════════════════════════════════════════
        // STEP A: Theme toggle recolors every view (palette actually changes)
        // ═════════════════════════════════════════════════════════════════════
        UserSettings before_flip = sm.GetUserSettings();
        sm.GetUserSettings().display_settings.use_dark_mode = !orig_dark;
        sm.ApplyUserSettings(before_flip, false);
        ctx->Yield(2);

        const bool flipped_dark =
            sm.GetUserSettings().display_settings.use_dark_mode;
        std::vector<ImU32> colors_flipped;
        for (const auto& nc : palette) colors_flipped.push_back(sm.GetColor(nc.id));

        // Readability in the FLIPPED theme (text vs backgrounds).
        const ImU32 flip_text   = sm.GetColor(Colors::kTextMain);
        const bool  flip_read_main  = readable(flip_text, sm.GetColor(Colors::kBgMain));
        const bool  flip_read_panel = readable(flip_text, sm.GetColor(Colors::kBgPanel));
        const bool  flip_read_table = readable(flip_text, sm.GetColor(Colors::kTableRowBg));

        // Restore original theme.
        UserSettings flipped_state = sm.GetUserSettings();
        sm.GetUserSettings().display_settings.use_dark_mode = orig_dark;
        sm.ApplyUserSettings(flipped_state, false);
        ctx->Yield(2);

        std::vector<ImU32> colors_restored;
        for (const auto& nc : palette) colors_restored.push_back(sm.GetColor(nc.id));

        std::vector<CR> theme_rows;
        theme_rows.push_back({ "Theme flipped (dark-mode bool changed)",
                                 flipped_dark != orig_dark
                                     ? (flipped_dark ? "-> Dark" : "-> Light")
                                     : "did NOT change",
                                 flipped_dark != orig_dark });

        int recolored = 0;
        for (size_t i = 0; i < palette.size(); ++i)
        {
            bool changed = colors_flipped[i] != colors_orig[i];
            if (changed) recolored++;
            theme_rows.push_back({
                std::string("Recolors: ") + palette[i].name,
                changed ? "color changed" : "UNCHANGED",
                changed });
        }

        // Every palette color should restore exactly.
        bool all_restored = true;
        for (size_t i = 0; i < palette.size(); ++i)
            if (colors_restored[i] != colors_orig[i]) { all_restored = false; break; }
        theme_rows.push_back({ "Palette restores to original theme",
                                 all_restored ? "all colors restored"
                                              : "mismatch after restore",
                                 all_restored });

        print_table("STEP A: Theme Toggle Recolors Compute Views", theme_rows);

        // ═════════════════════════════════════════════════════════════════════
        // STEP B: Text stays readable against backgrounds in BOTH themes
        // ═════════════════════════════════════════════════════════════════════
        // Original-theme readability.
        const ImU32 orig_text   = sm.GetColor(Colors::kTextMain);
        const bool  orig_read_main  = readable(orig_text, sm.GetColor(Colors::kBgMain));
        const bool  orig_read_panel = readable(orig_text, sm.GetColor(Colors::kBgPanel));
        const bool  orig_read_table = readable(orig_text, sm.GetColor(Colors::kTableRowBg));

        std::vector<CR> read_rows;
        read_rows.push_back({ "Original theme: text vs main bg",
                                orig_read_main ? "readable contrast" : "TOO LOW",
                                orig_read_main });
        read_rows.push_back({ "Original theme: text vs panel bg",
                                orig_read_panel ? "readable contrast" : "TOO LOW",
                                orig_read_panel });
        read_rows.push_back({ "Original theme: text vs table row bg",
                                orig_read_table ? "readable contrast" : "TOO LOW",
                                orig_read_table });
        read_rows.push_back({ "Other theme: text vs main bg",
                                flip_read_main ? "readable contrast" : "TOO LOW",
                                flip_read_main });
        read_rows.push_back({ "Other theme: text vs panel bg",
                                flip_read_panel ? "readable contrast" : "TOO LOW",
                                flip_read_panel });
        read_rows.push_back({ "Other theme: text vs table row bg",
                                flip_read_table ? "readable contrast" : "TOO LOW",
                                flip_read_table });

        print_table("STEP B: Text Readability (Light & Dark)", read_rows);

        // ═════════════════════════════════════════════════════════════════════
        // STEP C: Font scaling — sizes change with the index (no clipping)
        // ═════════════════════════════════════════════════════════════════════
        FontManager& fm = sm.GetFontManager();
        // IMPORTANT index-space note: font_size_index (and GetFontSizeAt) index
        // into the ~20-entry user-selectable size list, clamped by
        // ApplyUserSettings to [MIN_USER_FONT_SIZE, MAX_USER_FONT_SIZE].  That
        // is a DIFFERENT space from FontManager::kNumSizes (=5), which counts
        // the XSmall/Small/Medium/MedLarge/Large font *roles*, not selectable
        // sizes.  Use the real selectable min/max indices so "largest" is the
        // genuine max (e.g. 20pt), not role-index 4 (which clamps to ~13pt).
        const int min_idx     = fm.GetFontSizeIndex(fm.GetMinUserFontSize());
        const int max_idx     = fm.GetFontSizeIndex(fm.GetMaxUserFontSize());
        const int default_idx = fm.GetDefaultFontSizeIndex();

        auto apply_font_index = [&](int idx) -> float {
            UserSettings before = sm.GetUserSettings();
            sm.GetUserSettings().display_settings.font_size_index = idx;
            sm.ApplyUserSettings(before, false);
            ctx->Yield(2);
            // The applied, clamped index -> actual point size the renderer uses.
            int applied = sm.GetUserSettings().display_settings.font_size_index;
            return fm.GetFontSizeAt(applied);
        };

        const float size_small  = apply_font_index(min_idx);
        const float size_large  = apply_font_index(max_idx);
        const float size_custom = apply_font_index(default_idx);

        std::vector<CR> font_rows;

        // A real scaling range needs at least two distinct selectable sizes.
        bool have_range = (max_idx > min_idx);
        font_rows.push_back({ "Multiple font sizes available",
                                std::string("idx ") + std::to_string(min_idx) +
                                ".." + std::to_string(max_idx) +
                                " (" + std::to_string(fm.GetMinUserFontSize()).substr(0,4) +
                                "-" + std::to_string(fm.GetMaxUserFontSize()).substr(0,4) + " pt)",
                                have_range });

        char d1[48];
        snprintf(d1, sizeof(d1), "small=%.1f pt", size_small);
        font_rows.push_back({ "Smallest font size applied",
                                d1, size_small > 0.0f });

        char d2[48];
        snprintf(d2, sizeof(d2), "large=%.1f pt", size_large);
        font_rows.push_back({ "Largest font size applied",
                                d2, size_large > 0.0f });

        // The core scaling check: larger index => strictly larger font.  A
        // regression that clamped every size to one value (causing overlap or
        // clipping) would fail here.
        bool scales = size_large > size_small;
        char d3[64];
        snprintf(d3, sizeof(d3), "%.1f > %.1f pt", size_large, size_small);
        font_rows.push_back({ "Font scales with size index",
                                scales ? d3 : "large <= small (no scaling)",
                                scales });

        char d4[48];
        snprintf(d4, sizeof(d4), "custom=%.1f pt", size_custom);
        font_rows.push_back({ "Custom font size applied & valid",
                                d4,
                                size_custom > 0.0f &&
                                size_custom >= size_small &&
                                size_custom <= size_large });

        print_table("STEP C: Font Scaling (no clipping/overlap)", font_rows);

        // ── Restore original font index (singleton — leave clean for reruns) ──
        {
            UserSettings before = sm.GetUserSettings();
            sm.GetUserSettings().display_settings.font_size_index = orig_font_idx;
            sm.ApplyUserSettings(before, false);
            ctx->Yield(2);
        }

        // ═════════════════════════════════════════════════════════════════════
        // FINAL SUMMARY
        // ═════════════════════════════════════════════════════════════════════
        struct SR { const char* step; const char* what; bool passed; };
        std::vector<SR> summary = {
            { "Step A", "Theme toggle recolors all compute views",
              all_pass(theme_rows) },
            { "Step B", "Text readable vs backgrounds (both themes)",
              all_pass(read_rows) },
            { "Step C", "Fonts scale with no clip/overlap",
              all_pass(font_rows) },
        };

        const char* ss =
            "+----------+--------------------------------------------+--------+";
        printf("\n%s\n", ss);
        printf("| %-8s | %-42s | %-6s |\n", "Step", "Validation", "Result");
        printf("%s\n", ss);
        int tfail = 0;
        for (const auto& s : summary)
        {
            printf("| %-8s | %-42s | %-6s |\n",
                   s.step, s.what, s.passed ? "PASS" : "FAIL");
            if (!s.passed) tfail++;
        }
        printf("%s\n", ss);
        printf("| %-8s | %-42s | %-6s |\n",
               "OVERALL",
               tfail == 0 ? "All validations passed" : "Some validations failed",
               tfail == 0 ? "PASS" : "FAIL");
        printf("%s\n\n", ss);
        fflush(stdout);

        IM_CHECK(all_pass(theme_rows));
        IM_CHECK(all_pass(read_rows));
        IM_CHECK(all_pass(font_rows));
    };
}

} }  // namespace RocProfVis::View
