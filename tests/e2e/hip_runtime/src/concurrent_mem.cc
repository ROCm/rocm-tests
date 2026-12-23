// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// concurrent_mem: concurrent hipMalloc/hipMemset/hipFree soak.
// Several host threads call hipMalloc, hipMemset, and hipFree on one device
// for a fixed time. The run then checks that free VRAM returned and that a
// small kernel still executes.
//
// Usage: concurrent_mem [seconds=60] [threads=4] [chunk-bytes=5242880]
//
// The binary is built with --offload-arch for the device under test, so a wrong
// architecture surfaces as a HIP error or a failed final kernel check.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#define HIP_CHECK(cmd)                                                                 \
    do {                                                                               \
        const hipError_t error = (cmd);                                                \
        if (error != hipSuccess) {                                                     \
            std::fprintf(stderr, "HIP error %s\n", hipGetErrorString(error));         \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

__global__ void bump_byte(unsigned char* value) { *value = static_cast<unsigned char>(*value + 1); }

struct WorkerArgs {
    std::atomic<bool>* stop;
    std::atomic<int>* errors;
    std::size_t bytes;
    int id;
};

static void worker(WorkerArgs args) {
    if (hipSetDevice(0) != hipSuccess) {
        std::fprintf(stderr, "HIP error hipSetDevice\n");
        args.errors->fetch_add(1);
        return;
    }
    while (!args.stop->load()) {
        void* ptr = nullptr;
        hipError_t err = hipMalloc(&ptr, args.bytes);
        if (err != hipSuccess) {
            std::fprintf(stderr, "HIP error hipMalloc %s\n", hipGetErrorString(err));
            args.errors->fetch_add(1);
            return;
        }
        err = hipMemset(ptr, args.id & 0xff, args.bytes);
        if (err != hipSuccess) {
            std::fprintf(stderr, "HIP error hipMemset %s\n", hipGetErrorString(err));
            hipFree(ptr);
            args.errors->fetch_add(1);
            return;
        }
        err = hipFree(ptr);
        if (err != hipSuccess) {
            std::fprintf(stderr, "HIP error hipFree %s\n", hipGetErrorString(err));
            args.errors->fetch_add(1);
            return;
        }
    }
}

static int kernel_still_runs() {
    unsigned char* device = nullptr;
    unsigned char host = 7;
    HIP_CHECK(hipMalloc(&device, 1));
    HIP_CHECK(hipMemcpy(device, &host, 1, hipMemcpyHostToDevice));
    bump_byte<<<1, 1>>>(device);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(&host, device, 1, hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(device));
    if (host != 8) {
        std::fprintf(stderr, "kernel check failed\n");
        return 1;
    }
    return 0;
}

int main(int argc, char** argv) {
    int seconds = 60;
    int threads = 4;
    std::size_t bytes = 5ull * 1024ull * 1024ull;
    if (argc > 1) {
        seconds = std::atoi(argv[1]);
    }
    if (argc > 2) {
        threads = std::atoi(argv[2]);
    }
    if (argc > 3) {
        bytes = static_cast<std::size_t>(std::strtoull(argv[3], nullptr, 10));
    }
    if (seconds <= 0 || threads < 1 || bytes == 0) {
        std::fprintf(stderr, "usage: concurrent_mem <seconds> <threads> <chunk-bytes>\n");
        return 1;
    }

    HIP_CHECK(hipSetDevice(0));

    std::size_t free_before = 0;
    std::size_t total = 0;
    HIP_CHECK(hipMemGetInfo(&free_before, &total));

    std::atomic<bool> stop{false};
    std::atomic<int> errors{0};
    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(threads));
    for (int i = 0; i < threads; ++i) {
        pool.emplace_back(worker, WorkerArgs{&stop, &errors, bytes, i});
    }

    const auto start = std::chrono::steady_clock::now();
    while (errors.load() == 0 &&
           std::chrono::steady_clock::now() - start < std::chrono::seconds(seconds)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    stop.store(true);
    for (auto& thread : pool) {
        thread.join();
    }
    if (errors.load() != 0) {
        return 1;
    }

    // Allowed shortfall: 256 MiB, or 4x the peak in-flight allocation (threads * chunk), whichever is
    // larger. hipMemGetInfo reports device-wide free memory, so the floor must sit above its run-to-run
    // noise: the measured shortfall varied by roughly +/-170 MiB between runs, independent of thread
    // count, chunk size and duration. A smaller limit therefore fails on noise. This check only
    // catches large leaks; it cannot see a few MiB.
    // Freed memory may also be returned asynchronously, so poll for up to ~5 s instead of sampling once.
    const std::size_t peak = static_cast<std::size_t>(threads) * bytes;
    const std::size_t slack = std::max<std::size_t>(256ull * 1024ull * 1024ull, 4ull * peak);
    std::size_t free_after = 0;
    for (int attempt = 0; attempt < 10; ++attempt) {
        HIP_CHECK(hipMemGetInfo(&free_after, &total));
        if (free_before <= free_after || (free_before - free_after) <= slack) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
    if (free_before > free_after && (free_before - free_after) > slack) {
        std::fprintf(stderr, "memory leak: %zu bytes not reclaimed\n", free_before - free_after);
        return 1;
    }
    if (kernel_still_runs() != 0) {
        return 1;
    }

    const auto elapsed = std::chrono::steady_clock::now() - start;
    const auto millis = std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count();
    std::printf("concurrent_mem completed after %lld.%03lld seconds, threads=%d, chunk=%zu, "
                "free_before=%zu, free_after=%zu\n",
                static_cast<long long>(millis / 1000), static_cast<long long>(millis % 1000), threads, bytes,
                free_before, free_after);
    return 0;
}
