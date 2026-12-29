// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
concurrent_triangles_stress.cpp -- Repeated concurrent SYRK on a shared matrix.

Alternates the launch order and gives each triangle its own input, so data
written by one operation into the other's triangle is always a mismatch.
Usage: concurrent_triangles_stress [--iterations N]
*/

#include "syrk_common.h"

int main(int argc, char** argv) {
    const char* name = "concurrent_triangles_stress";
    log_test_start(name, "Repeated concurrent lower and upper SYRK with alternating launch order");

    int iterations = 100;
    if (argc == 3 && std::string(argv[1]) == "--iterations") iterations = std::atoi(argv[2]);
    if (iterations <= 0) {
        fprintf(stderr, "--iterations must be a positive integer\n");
        return 2;
    }

    const Handle lower(true);
    const Handle upper(true);
    int errors = 0;
    int failed_lower_first = 0;
    int failed_upper_first = 0;
    for (int i = 0; i < iterations; i++) {
        const bool lower_first = i % 2 == 0;
        const std::string label = "iteration " + std::to_string(i) + (lower_first ? " lower-first" : " upper-first");
        const int bad = run_concurrent_triangles(label, lower, upper, 1000 + i, 500000 + i, lower_first);
        errors += bad;
        if (bad > 0) (lower_first ? failed_lower_first : failed_upper_first)++;
    }
    printf("Iterations: %d, failed lower-first: %d, failed upper-first: %d\n", iterations, failed_lower_first,
           failed_upper_first);
    return finish_test(name, errors);
}
