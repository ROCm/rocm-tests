// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// gpu_load - keep every visible GPU busy for a fixed time.
//
//   gpu_load --seconds N [--mb M]
//
// One thread per HIP device repeats two kernels until the deadline: a
// floating-point loop that keeps the compute units busy, and a strided copy
// over an M MiB buffer that keeps memory traffic going. The output is only a
// load for telemetry checks; the values are not verified.
//
// Prints GPU_LOAD_RUNNING once every device has completed a first pass and
// GPU_LOAD_DONE at the end. Exit code 0 on a clean finish, 1 on a HIP error.

#include <hip/hip_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

__global__ void compute_kernel(float* data, size_t n, int iterations) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float x = data[i];
    for (int k = 0; k < iterations; ++k) {
        x = x * 0.999f + 0.5f;
    }
    data[i] = x;
}

__global__ void copy_kernel(const float* src, float* dst, size_t n, size_t stride) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = src[(i * stride) % n] + 1.0f;
}

static std::atomic<int> g_failed{0};
static std::atomic<int> g_started{0};

static bool ok(hipError_t error, int device, const char* what) {
    if (error == hipSuccess) {
        return true;
    }
    fprintf(stderr, "gpu_load: device %d: %s failed: %s\n", device, what, hipGetErrorString(error));
    g_failed.store(1);
    return false;
}

static void run_device(int device, double seconds, size_t megabytes, std::atomic<long>* launches) {
    const size_t n = megabytes * 1024 * 1024 / sizeof(float);
    const unsigned threads = 256;
    const unsigned blocks = static_cast<unsigned>((n + threads - 1) / threads);
    float* a = nullptr;
    float* b = nullptr;
    if (!ok(hipSetDevice(device), device, "hipSetDevice") ||
        !ok(hipMalloc(&a, n * sizeof(float)), device, "hipMalloc") ||
        !ok(hipMalloc(&b, n * sizeof(float)), device, "hipMalloc") ||
        !ok(hipMemset(a, 0, n * sizeof(float)), device, "hipMemset") ||
        !ok(hipMemset(b, 0, n * sizeof(float)), device, "hipMemset")) {
        // The other devices keep running until the deadline, so give back
        // whatever was allocated. hipFree(nullptr) is a no-op.
        hipFree(a);
        hipFree(b);
        return;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    bool first = true;
    while (std::chrono::steady_clock::now() < deadline && !g_failed.load()) {
        hipLaunchKernelGGL(compute_kernel, dim3(blocks), dim3(threads), 0, 0, a, n, 2000);
        if (!ok(hipGetLastError(), device, "compute_kernel launch")) {
            break;
        }
        hipLaunchKernelGGL(copy_kernel, dim3(blocks), dim3(threads), 0, 0, a, b, n, static_cast<size_t>(4099));
        if (!ok(hipGetLastError(), device, "copy_kernel a->b launch")) {
            break;
        }
        hipLaunchKernelGGL(copy_kernel, dim3(blocks), dim3(threads), 0, 0, b, a, n, static_cast<size_t>(8191));
        if (!ok(hipGetLastError(), device, "copy_kernel b->a launch") ||
            !ok(hipDeviceSynchronize(), device, "hipDeviceSynchronize")) {
            break;
        }
        launches->fetch_add(3);
        if (first) {
            first = false;
            g_started.fetch_add(1);
        }
    }
    ok(hipFree(a), device, "hipFree");
    ok(hipFree(b), device, "hipFree");
}

int main(int argc, char** argv) {
    double seconds = 60.0;
    size_t megabytes = 1024;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--seconds")) {
            seconds = atof(argv[i + 1]);
        } else if (!strcmp(argv[i], "--mb")) {
            megabytes = strtoull(argv[i + 1], nullptr, 10);
        } else {
            fprintf(stderr, "usage: %s [--seconds N] [--mb M]\n", argv[0]);
            return 2;
        }
    }
    if (seconds <= 0.0 || megabytes == 0) {
        fprintf(stderr, "gpu_load: --seconds and --mb must be positive\n");
        return 2;
    }
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices < 1) {
        fprintf(stderr, "gpu_load: no HIP device is visible\n");
        return 1;
    }
    std::vector<std::atomic<long>> launches(devices);
    std::vector<std::thread> workers;
    for (int device = 0; device < devices; ++device) {
        launches[device].store(0);
        workers.emplace_back(run_device, device, seconds, megabytes, &launches[device]);
    }
    bool announced = false;
    const auto start = std::chrono::steady_clock::now();
    while (!announced && !g_failed.load() &&
           std::chrono::steady_clock::now() - start < std::chrono::duration<double>(seconds)) {
        if (g_started.load() == devices) {
            printf("GPU_LOAD_RUNNING devices=%d seconds=%.0f mb=%zu\n", devices, seconds, megabytes);
            fflush(stdout);
            announced = true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    for (auto& worker : workers) {
        worker.join();
    }
    long total = 0;
    for (int device = 0; device < devices; ++device) {
        total += launches[device].load();
    }
    if (g_failed.load()) {
        printf("GPU_LOAD_FAILED devices=%d launches=%ld\n", devices, total);
        return 1;
    }
    printf("GPU_LOAD_DONE devices=%d launches=%ld\n", devices, total);
    return 0;
}
