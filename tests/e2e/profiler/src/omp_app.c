// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// OpenMP offload with known counts, for --ompt-trace.
// OpenMP falls back to the host when no usable device image is found; a[0] records where the region ran (no extra
// target region or mapping, so the counts stay 10 target regions and 1 data region). Prints
// "EXPECT target_regions=10 data_regions=1 a1=<value> offloaded=<0|1>"; exits 3 when the regions ran on the host.
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

int main(void)
{
    int n = 1 << 20;
    float* a = malloc(n * sizeof(float));
    if (!a) return 1;
    for (int i = 0; i < n; ++i) a[i] = (float) i;
#pragma omp target data map(tofrom : a[0:n])
    for (int r = 0; r < 10; ++r) {
#pragma omp target teams distribute parallel for
        for (int i = 0; i < n; ++i) a[i] = (i == 0 && omp_is_initial_device()) ? -1.0f : a[i] * 0.5f + 1.0f;
    }
    int offloaded = a[0] != -1.0f;
    printf("EXPECT target_regions=10 data_regions=1 a1=%f offloaded=%d\n", a[1], offloaded);
    free(a);
    return offloaded ? 0 : 3;
}
