// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Single-process check that hipMemPoolImportFromShareableHandle binds the
// imported pool to the caller's active HIP device (not a hardcoded device 0).
//
// For each device d under test (--device N or --sweep over all devices):
//   1. hipSetDevice(d), create a pool, export to a shareable handle.
//   2. Import the handle in-process (no SCM_RIGHTS; fd is still valid here).
//   3. Snapshot hipMemGetInfo free bytes on device 0 and device d, allocate
//      from the imported pool, re-snapshot — free-byte delta must land on d.
//   4. hipMallocFromPoolAsync + kernel write/readback of a known pattern.
//
// Prints RESIDENCY-OK/FAIL and FUNCTIONAL-OK/FAIL per device.
// Exit: 0 = PASS, 1 = FAIL, 2 = SKIP (device not visible / no HIP devices).

#include "test_utils.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

static __global__ void fill_pattern(unsigned int *buf, size_t count, unsigned int seed) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) buf[idx] = seed ^ static_cast<unsigned int>(idx);
}

static __global__ void verify_pattern(const unsigned int *buf, size_t count,
                                       unsigned int seed, unsigned int *errors) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        unsigned int expected = seed ^ static_cast<unsigned int>(idx);
        if (buf[idx] != expected) atomicAdd(errors, 1u);
    }
}

static bool check_device(int device) {
    HIP_CHECK(hipSetDevice(device));

    hipMemPoolProps pool_props{};
    pool_props.allocType = hipMemAllocationTypePinned;
    pool_props.handleTypes = hipMemHandleTypePosixFileDescriptor;
    pool_props.location.type = hipMemLocationTypeDevice;
    pool_props.location.id = device;

    hipMemPool_t export_pool;
    if (hipMemPoolCreate(&export_pool, &pool_props) != hipSuccess) {
        std::printf("RESIDENCY-FAIL device=%d detail=hipMemPoolCreate failed\n", device);
        std::printf("FUNCTIONAL-FAIL device=%d detail=pool not created\n", device);
        return false;
    }

    int fd = -1;
    if (hipMemPoolExportToShareableHandle(&fd, export_pool, hipMemHandleTypePosixFileDescriptor, 0) !=
        hipSuccess) {
        std::printf("RESIDENCY-FAIL device=%d detail=hipMemPoolExportToShareableHandle failed\n", device);
        std::printf("FUNCTIONAL-FAIL device=%d detail=export failed\n", device);
        hipMemPoolDestroy(export_pool);
        return false;
    }

    // POSIX-fd import takes the fd value cast to void*, not &fd (pointer-to-int).
    // Passing &fd makes the runtime treat a stack address as an fd and fails with
    // hipErrorOutOfMemory on current HIP.
    hipMemPool_t imported_pool;
    hipError_t import_err = hipMemPoolImportFromShareableHandle(
        &imported_pool, reinterpret_cast<void *>(static_cast<uintptr_t>(fd)),
        hipMemHandleTypePosixFileDescriptor, 0);
    close(fd);
    if (import_err != hipSuccess) {
        std::printf("RESIDENCY-FAIL device=%d detail=hipMemPoolImportFromShareableHandle failed (%s)\n",
                    device, hipGetErrorString(import_err));
        std::printf("FUNCTIONAL-FAIL device=%d detail=import failed\n", device);
        hipMemPoolDestroy(export_pool);
        return false;
    }

    int orig_device = 0;
    HIP_CHECK(hipGetDevice(&orig_device));

    size_t free0_before = 0, freeD_before = 0, total = 0;
    HIP_CHECK(hipSetDevice(0));
    HIP_CHECK(hipMemGetInfo(&free0_before, &total));
    HIP_CHECK(hipSetDevice(device));
    HIP_CHECK(hipMemGetInfo(&freeD_before, &total));

    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));

    const size_t count = 1u << 20;  // 4 MiB of uint32
    const size_t bytes = count * sizeof(unsigned int);

    void *dptr = nullptr;
    bool functional_ok = false;
    bool residency_ok = false;
    std::string residency_detail;
    std::string functional_detail;

    if (hipMallocFromPoolAsync(&dptr, bytes, imported_pool, stream) != hipSuccess) {
        functional_detail = "hipMallocFromPoolAsync failed";
        residency_detail = "allocation from imported pool failed, cannot assess residency";
    } else {
        unsigned int seed = 0xC0FFEEu ^ static_cast<unsigned int>(device);
        int threads = 256;
        int blocks = static_cast<int>((count + threads - 1) / threads);

        unsigned int *d_errors = nullptr;
        HIP_CHECK(hipMallocAsync(reinterpret_cast<void **>(&d_errors), sizeof(unsigned int), stream));
        HIP_CHECK(hipMemsetAsync(d_errors, 0, sizeof(unsigned int), stream));

        fill_pattern<<<blocks, threads, 0, stream>>>(static_cast<unsigned int *>(dptr), count, seed);
        HIP_CHECK(hipGetLastError());
        verify_pattern<<<blocks, threads, 0, stream>>>(static_cast<const unsigned int *>(dptr), count,
                                                        seed, d_errors);
        HIP_CHECK(hipGetLastError());

        unsigned int h_errors = 0;
        HIP_CHECK(hipMemcpyAsync(&h_errors, d_errors, sizeof(unsigned int), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));

        functional_ok = (h_errors == 0);
        if (!functional_ok)
            functional_detail = "pattern mismatch (" + std::to_string(h_errors) + " errors)";

        size_t free0_after = 0, freeD_after = 0;
        HIP_CHECK(hipSetDevice(0));
        HIP_CHECK(hipMemGetInfo(&free0_after, &total));
        HIP_CHECK(hipSetDevice(device));
        HIP_CHECK(hipMemGetInfo(&freeD_after, &total));

        long long delta0 = static_cast<long long>(free0_before) - static_cast<long long>(free0_after);
        long long deltaD = static_cast<long long>(freeD_before) - static_cast<long long>(freeD_after);

        if (device == 0) {
            residency_ok = (deltaD > 0);
        } else {
            // Consumption must show on device d, not device 0. Allowance of
            // deltaD/4 covers driver bookkeeping without masking a device-0 bind.
            residency_ok = (deltaD > 0) && (delta0 <= deltaD / 4);
        }
        if (!residency_ok) {
            residency_detail = "delta(dev0)=" + std::to_string(delta0) + "B delta(dev" +
                                std::to_string(device) + ")=" + std::to_string(deltaD) +
                                "B (expected consumption on dev" + std::to_string(device) + ")";
        }

        HIP_CHECK(hipFreeAsync(dptr, stream));
        HIP_CHECK(hipFreeAsync(d_errors, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
    }

    HIP_CHECK(hipStreamDestroy(stream));
    HIP_CHECK(hipMemPoolDestroy(imported_pool));
    HIP_CHECK(hipMemPoolDestroy(export_pool));
    HIP_CHECK(hipSetDevice(orig_device));

    if (residency_ok)
        std::printf("RESIDENCY-OK device=%d\n", device);
    else
        std::printf("RESIDENCY-FAIL device=%d detail=%s\n", device, residency_detail.c_str());

    if (functional_ok)
        std::printf("FUNCTIONAL-OK device=%d\n", device);
    else
        std::printf("FUNCTIONAL-FAIL device=%d detail=%s\n", device, functional_detail.c_str());

    return residency_ok && functional_ok;
}

int main(int argc, char **argv) {
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count < 1) {
        std::fprintf(stderr, "SKIP: no HIP devices visible\n");
        return 2;
    }

    bool sweep = arg_flag(argc, argv, "--sweep");
    int target_device = arg_int(argc, argv, "--device", -1);

    std::vector<int> devices_to_test;
    if (sweep) {
        for (int d = 0; d < device_count; ++d) devices_to_test.push_back(d);
    } else {
        if (target_device < 0) target_device = 0;
        if (target_device >= device_count) {
            std::fprintf(stderr, "SKIP: requested device %d but only %d device(s) visible\n",
                         target_device, device_count);
            return 2;
        }
        devices_to_test.push_back(target_device);
    }

    bool any_fail = false;
    for (int d : devices_to_test) {
        if (!check_device(d)) any_fail = true;
    }

    if (any_fail) {
        std::printf("FAIL: one or more devices failed residency/functional check\n");
        return 1;
    }
    std::printf("PASS: all tested device(s) [%zu] correctly resident\n", devices_to_test.size());
    return 0;
}
