// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Device-memory pressure helper.
//   vram_evict hog <GiB> <seconds>          allocate and touch GiB of VRAM in 1 GiB chunks, hold, exit
//   vram_evict victim <GiB> <seconds>       allocate and touch GiB, then launch kernels over it for seconds
// Running a victim and then a hog on one GPU makes the driver evict the victim's buffers (TTM), which
// evicts and later restores its queues.
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

__global__ void touch(float* p, size_t n)
{
    for(size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        p[i] += 1.f;
}

int main(int argc, char** argv)
{
    if(argc < 4) return 2;
    const bool victim = !strcmp(argv[1], "victim");
    const int  gib = atoi(argv[2]), secs = atoi(argv[3]);
    std::vector<float*> bufs;
    for(int i = 0; i < gib; ++i)
    {
        float* p = nullptr;
        if(hipMalloc(&p, 1ull << 30) != hipSuccess)
        {
            printf("ALLOC stopped at %d GiB\n", i);
            break;
        }
        if(hipMemset(p, 0, 1ull << 30) != hipSuccess) return 1;
        bufs.push_back(p);
    }
    if(hipDeviceSynchronize() != hipSuccess) return 1;
    printf("READY %s GiB=%zu\n", argv[1], bufs.size());
    fflush(stdout);
    auto end = std::chrono::steady_clock::now() + std::chrono::seconds(secs);
    long launches = 0;
    while(std::chrono::steady_clock::now() < end)
    {
        if(victim)
        {
            for(auto* p : bufs)
                hipLaunchKernelGGL(touch, dim3(1024), dim3(256), 0, 0, p, (1ull << 30) / sizeof(float));
            if(hipGetLastError() != hipSuccess || hipDeviceSynchronize() != hipSuccess) return 1;
            launches += bufs.size();
        }
        else
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    printf("DONE %s launches=%ld\n", argv[1], launches);
    for(auto* p : bufs)
        (void) hipFree(p);
    return 0;
}
