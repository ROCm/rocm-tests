// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Modes:
//   cumask   time a CU-bound kernel on a full stream and on a stream masked to MASK_CUS CUs
//   envmask  same kernel on a plain stream only (mask comes from HSA_CU_MASK / ROC_GLOBAL_CU_MASK); GRID_CUS sets the
//            grid to 8 blocks per CU of that many CUs (HIP reports only the masked CUs under ROC_GLOBAL_CU_MASK)
//   filter   many short kernels on 4 streams plus a few "target_kernel" launches (for --pmc filters)
#include <hip/hip_runtime.h>
#include <hip/hip_ext.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(x)                                                                                   \
    do {                                                                                           \
        hipError_t e_ = (x);                                                                       \
        if(e_ != hipSuccess) {                                                                     \
            fprintf(stderr, "%s failed: %s\n", #x, hipGetErrorString(e_));                         \
            exit(1);                                                                               \
        }                                                                                          \
    } while(0)

__global__ void busy_kernel(float* out, int iters) {
    float a = threadIdx.x * 0.001f, b = 1.0001f;
    for(int i = 0; i < iters; ++i) a = a * b + 0.0001f;
    if(a == -1.0f) out[blockIdx.x] = a;
}

__global__ void other_kernel(float* out, int iters) {
    float a = threadIdx.x * 0.001f, b = 1.0001f;
    for(int i = 0; i < iters; ++i) a = a * b + 0.0001f;
    if(a == -1.0f) out[blockIdx.x] = a;
}

__global__ void target_kernel(float* out, int iters) {
    float a = threadIdx.x * 0.001f, b = 1.0001f;
    for(int i = 0; i < iters; ++i) a = a * b + 0.0001f;
    if(a == -1.0f) out[blockIdx.x] = a;
}

static double time_stream(hipStream_t s, float* buf, int blocks, int iters, int reps) {
    hipEvent_t e0, e1;
    CHECK(hipEventCreate(&e0));
    CHECK(hipEventCreate(&e1));
    for(int i = 0; i < 3; ++i) busy_kernel<<<blocks, 256, 0, s>>>(buf, iters);
    CHECK(hipGetLastError());
    CHECK(hipStreamSynchronize(s));
    CHECK(hipEventRecord(e0, s));
    for(int i = 0; i < reps; ++i) busy_kernel<<<blocks, 256, 0, s>>>(buf, iters);
    CHECK(hipGetLastError());
    CHECK(hipEventRecord(e1, s));
    CHECK(hipEventSynchronize(e1));
    float ms = 0;
    CHECK(hipEventElapsedTime(&ms, e0, e1));
    CHECK(hipEventDestroy(e0));
    CHECK(hipEventDestroy(e1));
    return ms / reps;
}

int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "cumask";
    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    const int cus = prop.multiProcessorCount;
    float* buf;
    CHECK(hipMalloc(&buf, 1 << 20));
    const int blocks = (getenv("GRID_CUS") ? atoi(getenv("GRID_CUS")) : cus) * 8, iters = 200000, reps = 10;

    if(!strcmp(mode, "cumask") || !strcmp(mode, "envmask")) {
        hipStream_t full;
        CHECK(hipStreamCreate(&full));
        double t_full = time_stream(full, buf, blocks, iters, reps);
        printf("cus=%d full_stream_ms=%.3f\n", cus, t_full);
        if(!strcmp(mode, "cumask")) {
            int mask_cus = getenv("MASK_CUS") ? atoi(getenv("MASK_CUS")) : 16;
            if(mask_cus > cus) mask_cus = cus;  // the mask vector holds cus bits
            if(mask_cus < 1) mask_cus = 1;
            std::vector<uint32_t> mask((cus + 31) / 32, 0);
            for(int i = 0; i < mask_cus; ++i) mask[i / 32] |= 1u << (i % 32);
            hipStream_t masked;
            CHECK(hipExtStreamCreateWithCUMask(&masked, mask.size(), mask.data()));
            std::vector<uint32_t> got(mask.size(), 0);
            CHECK(hipExtStreamGetCUMask(masked, got.size(), got.data()));
            int got_cus = 0;
            for(auto w : got) got_cus += __builtin_popcount(w);
            double t_masked = time_stream(masked, buf, blocks, iters, reps);
            printf("mask_cus=%d reported_mask_cus=%d masked_stream_ms=%.3f ratio=%.2f\n", mask_cus,
                   got_cus, t_masked, t_masked / t_full);
            CHECK(hipStreamDestroy(masked));
        }
        // destroyed after the last stream was created: no stream is created after one is destroyed
        CHECK(hipStreamDestroy(full));
        CHECK(hipFree(buf));
        return 0;
    }

    if(!strcmp(mode, "filter")) {
        const int nstreams = 4, launches = getenv("LAUNCHES") ? atoi(getenv("LAUNCHES")) : 2000;
        std::vector<hipStream_t> s(nstreams);
        for(auto& x : s) CHECK(hipStreamCreate(&x));
        for(int i = 0; i < 20; ++i) other_kernel<<<8, 256, 0, s[i % nstreams]>>>(buf, 20000);
        CHECK(hipGetLastError());
        CHECK(hipDeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();
        for(int i = 0; i < launches; ++i) {
            if(i % 500 == 0)
                target_kernel<<<8, 256, 0, s[i % nstreams]>>>(buf, 20000);
            else
                other_kernel<<<8, 256, 0, s[i % nstreams]>>>(buf, 20000);
        }
        CHECK(hipGetLastError());
        CHECK(hipDeviceSynchronize());
        double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        printf("launches=%d streams=%d total_ms=%.1f per_launch_us=%.2f\n", launches, nstreams, ms,
               ms * 1000.0 / launches);
        for(auto& x : s) CHECK(hipStreamDestroy(x));
        CHECK(hipFree(buf));
        return 0;
    }
    fprintf(stderr, "unknown mode %s\n", mode);
    return 1;
}
