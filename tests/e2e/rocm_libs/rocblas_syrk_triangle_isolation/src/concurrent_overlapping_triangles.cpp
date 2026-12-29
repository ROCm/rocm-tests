// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
concurrent_overlapping_triangles.cpp -- Lower and upper SYRK on one shared matrix.

Runs both operations from the same input on separate streams, in each launch
order, and checks every element of the shared result.
*/

#include "syrk_common.h"

int main() {
    const char* name = "concurrent_overlapping_triangles";
    log_test_start(name, "Concurrent lower and upper SYRK on a shared matrix");

    const Handle lower(true);
    const Handle upper(true);
    int errors = run_concurrent_triangles("lower-first", lower, upper, 42, 42, true);
    errors += run_concurrent_triangles("upper-first", lower, upper, 42, 42, false);
    return finish_test(name, errors);
}
