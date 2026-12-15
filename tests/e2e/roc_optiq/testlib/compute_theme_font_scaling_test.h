// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Test: compute_theme_font_scaling_validation
//
// Registers the theme (Light/Dark) and font-scaling validation UI test.

#pragma once

struct ImGuiTestEngine;

namespace RocProfVis { namespace View {

void RegisterThemeFontScalingTests(ImGuiTestEngine* e);

} }  // namespace RocProfVis::View
