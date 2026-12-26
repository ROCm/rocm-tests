// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

// Per-GPU process entry. The orchestrator re-execs this binary with --worker.
int run_worker(int argc, char** argv);
