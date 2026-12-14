// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Test: compute_summary_sol_table_validation
//
// Registers the Summary View System Speed-of-Light table validation UI test.

#pragma once

struct ImGuiTestEngine;

namespace RocProfVis { namespace View {

void RegisterSummarySolTableTests(ImGuiTestEngine* e);

} }  // namespace RocProfVis::View
