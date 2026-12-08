// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// hip_ipc_test.cpp — HIP IPC cross-process GPU memory sharing test.
//
// Single binary, two roles:
//   --role producer  (Process A): allocate, fill pattern, export IPC handle
//   --role consumer  (Process B): import handle, verify pattern, write back
//
// Coordination via files on a shared directory (--shared-dir).
//
// Flow:
//   1. Producer: hipMalloc → fill pattern A → hipIpcGetMemHandle → write handle
//   2. Consumer: read handle → hipIpcOpenMemHandle → verify pattern A → write pattern B
//   3. Producer: verify pattern B → hipFree
//
// This validates that HIP IPC memory handles allow one process to read and
// write GPU memory allocated by another process, with correct data transfer
// in both directions.

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <thread>

#define HIP_CHECK(call)                                                      \
    do {                                                                     \
        hipError_t err = (call);                                             \
        if (err != hipSuccess) {                                             \
            std::fprintf(stderr, "[%s] HIP error %d (%s) at %s:%d\n",       \
                         role_name, (int)err, hipGetErrorString(err),        \
                         __FILE__, __LINE__);                                \
            return 1;                                                        \
        }                                                                    \
    } while (0)

static const char* role_name = "unknown";

// Pattern A: 0xA0A0A0A0 ^ index  (written by producer)
// Pattern B: 0xB1B1B1B1 ^ index  (written by consumer)

static __global__ void fill_pattern_A(unsigned int* buf, size_t count) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) buf[idx] = 0xA0A0A0A0u ^ (unsigned int)idx;
}

static __global__ void fill_pattern_B(unsigned int* buf, size_t count) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) buf[idx] = 0xB1B1B1B1u ^ (unsigned int)idx;
}

static __global__ void verify_pattern_A(const unsigned int* buf, size_t count,
                                         unsigned int* error_count) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        unsigned int expected = 0xA0A0A0A0u ^ (unsigned int)idx;
        if (buf[idx] != expected) atomicAdd(error_count, 1u);
    }
}

static __global__ void verify_pattern_B(const unsigned int* buf, size_t count,
                                         unsigned int* error_count) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        unsigned int expected = 0xB1B1B1B1u ^ (unsigned int)idx;
        if (buf[idx] != expected) atomicAdd(error_count, 1u);
    }
}

// ---- file-based synchronization on shared directory ----

static bool wait_for_file(const char* path, int timeout_sec) {
    auto deadline = std::chrono::steady_clock::now() +
                    std::chrono::seconds(timeout_sec);
    while (std::chrono::steady_clock::now() < deadline) {
        FILE* f = std::fopen(path, "r");
        if (f) { std::fclose(f); return true; }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return false;
}

static bool signal_file(const char* path) {
    FILE* f = std::fopen(path, "w");
    if (!f) {
        std::fprintf(stderr, "[%s] Cannot create signal file: %s\n", role_name, path);
        return false;
    }

    bool ok = std::fprintf(f, "1\n") >= 0;
    if (std::fclose(f) != 0) ok = false;
    if (!ok) std::fprintf(stderr, "[%s] Failed writing signal file: %s\n", role_name, path);
    return ok;
}

// ---- main ----

int main(int argc, char** argv) {
    const char* role = nullptr;
    const char* shared_dir = "/shared";
    size_t buf_mb = 64;
    int timeout_sec = 60;
    int device = 0;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--role") == 0 && i + 1 < argc)
            role = argv[++i];
        else if (std::strcmp(argv[i], "--shared-dir") == 0 && i + 1 < argc)
            shared_dir = argv[++i];
        else if (std::strcmp(argv[i], "--buf-mb") == 0 && i + 1 < argc)
            buf_mb = (size_t)std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--timeout") == 0 && i + 1 < argc)
            timeout_sec = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc)
            device = std::atoi(argv[++i]);
    }

    if (!role || (std::strcmp(role, "producer") != 0 &&
                  std::strcmp(role, "consumer") != 0)) {
        std::fprintf(stderr, "usage: %s --role producer|consumer "
                     "[--shared-dir DIR] [--buf-mb N] [--timeout SEC] "
                     "[--device N]\n", argv[0]);
        return 2;
    }

    role_name = role;
    const bool is_producer = (std::strcmp(role, "producer") == 0);

    // Paths for coordination.
    char handle_path[512], ready_path[512], done_path[512];
    std::snprintf(handle_path,   sizeof(handle_path),   "%s/ipc_handle.bin",    shared_dir);
    std::snprintf(ready_path,    sizeof(ready_path),    "%s/producer_ready",     shared_dir);
    std::snprintf(done_path,     sizeof(done_path),     "%s/consumer_done",      shared_dir);

    HIP_CHECK(hipSetDevice(device));

    hipDeviceProp_t props;
    HIP_CHECK(hipGetDeviceProperties(&props, device));
    std::printf("[%s] GPU %d: %s\n", role_name, device, props.name);

    const size_t count = (buf_mb * 1024 * 1024) / sizeof(unsigned int);
    const size_t bytes = count * sizeof(unsigned int);
    const int threads = 256;
    const int blocks  = (int)((count + threads - 1) / threads);

    // Error counter on device.
    unsigned int* d_errors = nullptr;
    HIP_CHECK(hipMalloc(&d_errors, sizeof(unsigned int)));

    if (is_producer) {
        // ---- PRODUCER (Process A) ----
        std::printf("[producer] Allocating %zu MiB on GPU %d\n", buf_mb, device);

        void* d_buf = nullptr;
        HIP_CHECK(hipMalloc(&d_buf, bytes));
        std::printf("[producer] Buffer at device ptr %p (%zu bytes)\n", d_buf, bytes);

        // Step 1: Fill with pattern A.
        fill_pattern_A<<<blocks, threads>>>((unsigned int*)d_buf, count);
        HIP_CHECK(hipDeviceSynchronize());
        std::printf("[producer] Filled pattern A (0xA0A0A0A0 ^ idx), %zu elements\n", count);

        // Step 2: Export IPC handle.
        hipIpcMemHandle_t handle;
        HIP_CHECK(hipIpcGetMemHandle(&handle, d_buf));

        // Write handle + buffer size to shared directory.
        FILE* hf = std::fopen(handle_path, "wb");
        if (!hf) {
            std::fprintf(stderr, "[producer] Cannot write handle file: %s\n", handle_path);
            return 1;
        }
        std::fwrite(&handle, sizeof(handle), 1, hf);
        std::fwrite(&bytes, sizeof(bytes), 1, hf);
        std::fclose(hf);

        // Signal: producer ready.
        if (!signal_file(ready_path)) {
            HIP_CHECK(hipFree(d_buf));
            HIP_CHECK(hipFree(d_errors));
            return 1;
        }
        std::printf("[producer] IPC handle exported, waiting for consumer...\n");

        // Step 5: Wait for consumer to finish writing pattern B.
        if (!wait_for_file(done_path, timeout_sec)) {
            std::fprintf(stderr, "[producer] Timeout waiting for consumer (%d sec)\n",
                         timeout_sec);
            HIP_CHECK(hipFree(d_buf));
            HIP_CHECK(hipFree(d_errors));
            return 1;
        }

        // Step 6: Verify consumer wrote pattern B.
        HIP_CHECK(hipMemset(d_errors, 0, sizeof(unsigned int)));
        verify_pattern_B<<<blocks, threads>>>((const unsigned int*)d_buf, count,
                                               d_errors);
        HIP_CHECK(hipDeviceSynchronize());

        unsigned int h_errors = 0;
        HIP_CHECK(hipMemcpy(&h_errors, d_errors, sizeof(unsigned int),
                             hipMemcpyDeviceToHost));

        if (h_errors > 0) {
            std::fprintf(stderr,
                "[producer] FAIL: %u / %zu errors verifying consumer pattern B\n",
                h_errors, count);
            HIP_CHECK(hipFree(d_buf));
            HIP_CHECK(hipFree(d_errors));
            return 1;
        }
        std::printf("[producer] PASS: consumer pattern B verified (%zu elements, 0 errors)\n",
                    count);

        // Step 7: Cleanup.
        HIP_CHECK(hipFree(d_buf));
        HIP_CHECK(hipFree(d_errors));
        std::printf("[producer] Resources released, test complete\n");
        return 0;

    } else {
        // ---- CONSUMER (Process B) ----
        std::printf("[consumer] Waiting for producer IPC handle...\n");

        // Step 3: Wait for producer to be ready.
        if (!wait_for_file(ready_path, timeout_sec)) {
            std::fprintf(stderr, "[consumer] Timeout waiting for producer (%d sec)\n",
                         timeout_sec);
            return 1;
        }

        // Read IPC handle from shared directory.
        FILE* hf = std::fopen(handle_path, "rb");
        if (!hf) {
            std::fprintf(stderr, "[consumer] Cannot read handle file: %s\n", handle_path);
            return 1;
        }
        hipIpcMemHandle_t handle;
        size_t remote_bytes = 0;
        if (std::fread(&handle, sizeof(handle), 1, hf) != 1 ||
            std::fread(&remote_bytes, sizeof(remote_bytes), 1, hf) != 1) {
            std::fprintf(stderr, "[consumer] Truncated or corrupt handle file\n");
            std::fclose(hf);
            HIP_CHECK(hipFree(d_errors));
            return 1;
        }
        std::fclose(hf);

        size_t remote_count = remote_bytes / sizeof(unsigned int);
        int rblocks = (int)((remote_count + threads - 1) / threads);

        // Import IPC handle — map producer's GPU allocation into this process.
        void* d_remote = nullptr;
        HIP_CHECK(hipIpcOpenMemHandle(&d_remote, handle,
                                       hipIpcMemLazyEnablePeerAccess));
        std::printf("[consumer] IPC handle imported, remote ptr %p (%zu MiB)\n",
                    d_remote, remote_bytes / (1024 * 1024));

        // Step 4a: Verify producer's pattern A is readable and correct.
        HIP_CHECK(hipMemset(d_errors, 0, sizeof(unsigned int)));
        verify_pattern_A<<<rblocks, threads>>>((const unsigned int*)d_remote,
                                                remote_count, d_errors);
        HIP_CHECK(hipDeviceSynchronize());

        unsigned int h_errors = 0;
        HIP_CHECK(hipMemcpy(&h_errors, d_errors, sizeof(unsigned int),
                             hipMemcpyDeviceToHost));

        if (h_errors > 0) {
            std::fprintf(stderr,
                "[consumer] FAIL: %u / %zu errors verifying producer pattern A\n",
                h_errors, remote_count);
            HIP_CHECK(hipIpcCloseMemHandle(d_remote));
            HIP_CHECK(hipFree(d_errors));
            return 1;
        }
        std::printf("[consumer] PASS: producer pattern A verified (%zu elements, 0 errors)\n",
                    remote_count);

        // Step 4b: Write pattern B into the shared buffer.
        fill_pattern_B<<<rblocks, threads>>>((unsigned int*)d_remote, remote_count);
        HIP_CHECK(hipDeviceSynchronize());
        std::printf("[consumer] Wrote pattern B into shared buffer\n");

        // Step 4c: Close IPC handle (does NOT free the underlying allocation).
        HIP_CHECK(hipIpcCloseMemHandle(d_remote));
        HIP_CHECK(hipFree(d_errors));

        // Signal: consumer done.
        if (!signal_file(done_path)) return 1;
        std::printf("[consumer] IPC handle closed, signaled producer\n");
        return 0;
    }
}
