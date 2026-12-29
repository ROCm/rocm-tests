// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Cross-process check: export a mempool on device 0 in one process, import it
// in another process whose active device is non-zero. The imported pool must
// bind to the importer's active device, not device 0.
//
// Single binary, two roles, coordinated via files + a UNIX domain socket in
// --coord-dir (SCM_RIGHTS fd pass). prctl(PR_SET_PDEATHSIG, SIGTERM) avoids
// orphaning a waiter if the parent is killed mid-handshake.
//
// Exit: 0 = PASS, 1 = FAIL, 2 = SKIP (device not visible / bad args),
//       3 = setup/timeout (handshake or socket timed out).

#include "test_utils.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#ifdef __linux__
#include <sys/prctl.h>
#include <csignal>
#endif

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

static int run_producer(int device, const std::string &coord_dir, int timeout_sec) {
    HIP_CHECK(hipSetDevice(device));

    hipMemPoolProps pool_props{};
    pool_props.allocType = hipMemAllocationTypePinned;
    pool_props.handleTypes = hipMemHandleTypePosixFileDescriptor;
    pool_props.location.type = hipMemLocationTypeDevice;
    pool_props.location.id = device;

    hipMemPool_t pool;
    if (hipMemPoolCreate(&pool, &pool_props) != hipSuccess) {
        std::fprintf(stderr, "[producer] hipMemPoolCreate failed\n");
        return 1;
    }

    int fd = -1;
    if (hipMemPoolExportToShareableHandle(&fd, pool, hipMemHandleTypePosixFileDescriptor, 0) != hipSuccess) {
        std::fprintf(stderr, "[producer] hipMemPoolExportToShareableHandle failed\n");
        HIP_CHECK(hipMemPoolDestroy(pool));
        return 1;
    }

    std::string sock_path = coord_dir + "/fd.sock";
    int listen_fd = unix_listen(sock_path);
    if (listen_fd < 0) {
        std::fprintf(stderr, "[producer] unix_listen(%s) failed\n", sock_path.c_str());
        close(fd);
        HIP_CHECK(hipMemPoolDestroy(pool));
        return 1;
    }

    // Signal readiness only after the socket is bound+listening.
    signal_file(coord_dir + "/producer_ready");

    int conn_fd = accept_with_timeout(listen_fd, timeout_sec);
    close(listen_fd);
    unlink(sock_path.c_str());

    if (conn_fd < 0) {
        std::fprintf(stderr, "[producer] timeout waiting for consumer to connect\n");
        close(fd);
        HIP_CHECK(hipMemPoolDestroy(pool));
        return 3;
    }

    bool sent = send_fd(conn_fd, fd);
    close(conn_fd);
    close(fd);  // Safe once sendmsg() returns — kernel dup'd for the receiver.

    if (!sent) {
        std::fprintf(stderr, "[producer] send_fd failed\n");
        HIP_CHECK(hipMemPoolDestroy(pool));
        return 1;
    }

    std::printf("[producer] exported pool on device %d, fd handed to consumer\n", device);

    if (!wait_for_file(coord_dir + "/consumer_done", timeout_sec)) {
        std::fprintf(stderr, "[producer] timeout waiting for consumer_done\n");
        HIP_CHECK(hipMemPoolDestroy(pool));
        return 3;
    }

    HIP_CHECK(hipMemPoolDestroy(pool));
    std::printf("[producer] PASS: consumer completed\n");
    return 0;
}

static int run_consumer(int device, const std::string &coord_dir, int timeout_sec,
                        bool check_residency) {
    std::string sock_path = coord_dir + "/fd.sock";

    if (!wait_for_file(coord_dir + "/producer_ready", timeout_sec)) {
        std::fprintf(stderr, "[consumer] timeout waiting for producer_ready\n");
        return 3;
    }

    int conn_fd = unix_connect(sock_path, timeout_sec);
    if (conn_fd < 0) {
        std::fprintf(stderr, "[consumer] could not connect to %s\n", sock_path.c_str());
        return 3;
    }

    int received_fd = recv_fd(conn_fd);
    close(conn_fd);
    if (received_fd < 0) {
        std::fprintf(stderr, "[consumer] recv_fd failed\n");
        signal_file(coord_dir + "/consumer_done");
        return 1;
    }

    HIP_CHECK(hipSetDevice(device));

    // POSIX-fd import takes the fd value cast to void*, not &received_fd.
    hipMemPool_t pool;
    hipError_t import_err = hipMemPoolImportFromShareableHandle(
        &pool, reinterpret_cast<void *>(static_cast<uintptr_t>(received_fd)),
        hipMemHandleTypePosixFileDescriptor, 0);
    close(received_fd);
    if (import_err != hipSuccess) {
        std::fprintf(stderr, "[consumer] hipMemPoolImportFromShareableHandle failed: %s\n",
                     hipGetErrorString(import_err));
        signal_file(coord_dir + "/consumer_done");
        return 1;
    }

    int orig_device = 0;
    HIP_CHECK(hipGetDevice(&orig_device));

    size_t free0_before = 0, freeD_before = 0, total = 0;
    if (check_residency) {
        HIP_CHECK(hipSetDevice(0));
        HIP_CHECK(hipMemGetInfo(&free0_before, &total));
        HIP_CHECK(hipSetDevice(device));
        HIP_CHECK(hipMemGetInfo(&freeD_before, &total));
    }

    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));

    const size_t count = 1u << 20;
    const size_t bytes = count * sizeof(unsigned int);
    void *dptr = nullptr;

    bool fail = false;
    std::string detail;

    if (hipMallocFromPoolAsync(&dptr, bytes, pool, stream) != hipSuccess) {
        fail = true;
        detail = "hipMallocFromPoolAsync failed";
    } else {
        unsigned int seed = 0xD00Du ^ static_cast<unsigned int>(device);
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

        if (h_errors != 0) {
            fail = true;
            detail = "pattern mismatch (" + std::to_string(h_errors) + " errors)";
        }

        if (check_residency) {
            size_t free0_after = 0, freeD_after = 0;
            HIP_CHECK(hipSetDevice(0));
            HIP_CHECK(hipMemGetInfo(&free0_after, &total));
            HIP_CHECK(hipSetDevice(device));
            HIP_CHECK(hipMemGetInfo(&freeD_after, &total));

            long long delta0 = static_cast<long long>(free0_before) - static_cast<long long>(free0_after);
            long long deltaD = static_cast<long long>(freeD_before) - static_cast<long long>(freeD_after);

            bool residency_ok = (deltaD > 0) && (delta0 <= deltaD / 4);
            if (!residency_ok) {
                fail = true;
                if (!detail.empty()) detail += "; ";
                detail += "residency mismatch: delta(dev0)=" + std::to_string(delta0) + "B delta(dev" +
                          std::to_string(device) + ")=" + std::to_string(deltaD) +
                          "B (expected consumption on dev" + std::to_string(device) +
                          ", not dev0 or the producer's device)";
            }
        }

        HIP_CHECK(hipFreeAsync(dptr, stream));
        HIP_CHECK(hipFreeAsync(d_errors, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
    }

    HIP_CHECK(hipStreamDestroy(stream));
    HIP_CHECK(hipMemPoolDestroy(pool));
    HIP_CHECK(hipSetDevice(orig_device));

    signal_file(coord_dir + "/consumer_done");

    if (fail) {
        std::fprintf(stderr, "[consumer] FAIL: %s\n", detail.c_str());
        return 1;
    }
    if (check_residency)
        std::printf("[consumer] PASS: imported pool resident on device %d (not device 0)\n", device);
    else
        std::printf("[consumer] PASS: functional alloc+kernel on device %d (residency not checked)\n",
                    device);
    return 0;
}

int main(int argc, char **argv) {
#ifdef __linux__
    prctl(PR_SET_PDEATHSIG, SIGTERM);
#endif

    const char *role = arg_str(argc, argv, "--role", nullptr);
    const char *coord_dir = arg_str(argc, argv, "--coord-dir", nullptr);
    int device = arg_int(argc, argv, "--device", -1);
    int timeout_sec = arg_int(argc, argv, "--timeout", 30);
    // Concurrent stress (TC-6) skips hipMemGetInfo residency — deltas race across pairs.
    bool check_residency = !arg_flag(argc, argv, "--no-residency-check");

    if (!role || !coord_dir || device < 0 ||
        (std::strcmp(role, "producer") != 0 && std::strcmp(role, "consumer") != 0)) {
        std::fprintf(stderr,
                     "usage: %s --role producer|consumer --device N --coord-dir DIR "
                     "[--timeout SEC] [--no-residency-check]\n",
                     argv[0]);
        return 2;
    }

    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device >= device_count) {
        std::fprintf(stderr, "SKIP: device %d not visible (device_count=%d)\n", device, device_count);
        return 2;
    }

    if (std::strcmp(role, "producer") == 0) return run_producer(device, coord_dir, timeout_sec);
    return run_consumer(device, coord_dir, timeout_sec, check_residency);
}
