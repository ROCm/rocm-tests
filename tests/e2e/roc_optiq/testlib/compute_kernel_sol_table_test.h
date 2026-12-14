// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Test: compute_kernel_sol_table_validation
//
// Registers the Kernel Details kernel-level System Speed-of-Light table
// validation UI test.

#pragma once

struct ImGuiTestEngine;

namespace RocProfVis { namespace View {

void RegisterKernelSolTableTests(ImGuiTestEngine* e);

} }  // namespace RocProfVis::View
