// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// HIP graph with kernel, memcpy, memset and event-record nodes, replayed REPLAYS times; between replays
// the kernel node's argument is updated with hipGraphExecKernelNodeSetParams.
//   graph_nodes [replays=100]
// Prints EXPECT with the records a complete trace holds, and CHECK with the final buffer value.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("HIP error %s at %d\n", hipGetErrorString(e), __LINE__); return 1; } } while (0)

__global__ void k_node(float* p, float add) { p[threadIdx.x] += add; }

int main(int argc, char** argv)
{
    int replays = argc > 1 ? atoi(argv[1]) : 100;
    const size_t n = 256, bytes = n * sizeof(float);
    float *d = nullptr, *d2 = nullptr, *h = nullptr;
    CHECK(hipMalloc(&d, bytes));
    CHECK(hipMalloc(&d2, bytes));
    CHECK(hipHostMalloc(&h, bytes));
    CHECK(hipMemset(d, 0, bytes));
    hipStream_t s;
    CHECK(hipStreamCreate(&s));
    hipEvent_t ev;
    CHECK(hipEventCreate(&ev));

    hipGraph_t g;
    CHECK(hipGraphCreate(&g, 0));
    hipGraphNode_t n_set, n_k, n_cpy, n_ev;
    hipMemsetParams ms = {};
    ms.dst = d2; ms.value = 0; ms.elementSize = 4; ms.width = n; ms.height = 1;
    CHECK(hipGraphAddMemsetNode(&n_set, g, nullptr, 0, &ms));
    float add = 1.0f;
    void* args[] = {&d, &add};
    hipKernelNodeParams kp = {};
    kp.func = (void*) k_node; kp.gridDim = dim3(1); kp.blockDim = dim3(n); kp.kernelParams = args;
    CHECK(hipGraphAddKernelNode(&n_k, g, &n_set, 1, &kp));
    CHECK(hipGraphAddMemcpyNode1D(&n_cpy, g, &n_k, 1, d2, d, bytes, hipMemcpyDeviceToDevice));
    CHECK(hipGraphAddEventRecordNode(&n_ev, g, &n_cpy, 1, ev));
    hipGraphExec_t ge;
    CHECK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    float expect = 0;
    for (int r = 0; r < replays; ++r) {
        add = (r % 2) ? 2.0f : 1.0f;
        void* a2[] = {&d, &add};
        kp.kernelParams = a2;
        CHECK(hipGraphExecKernelNodeSetParams(ge, n_k, &kp));
        CHECK(hipGraphLaunch(ge, s));
        expect += add;
    }
    CHECK(hipStreamSynchronize(s));
    CHECK(hipMemcpy(h, d2, bytes, hipMemcpyDeviceToHost));
    printf("CHECK value=%.1f expected=%.1f\n", h[0], expect);
    printf("EXPECT replays=%d kernels=%d memcpy_nodes=%d memset_nodes=%d event_nodes=%d\n", replays, replays, replays, replays, replays);
    const bool same = h[0] == expect;
    CHECK(hipGraphExecDestroy(ge));
    CHECK(hipGraphDestroy(g));
    CHECK(hipEventDestroy(ev));
    CHECK(hipStreamDestroy(s));
    CHECK(hipHostFree(h));
    CHECK(hipFree(d2));
    CHECK(hipFree(d));
    return same ? 0 : 3;
}
