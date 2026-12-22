/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.

 * @brief RCCL concurrent collectives: sanity or weekly mode on independent HIP streams
 *        (no ncclGroupStart/End around collectives; grouping only for ncclCommInitRank).
 *
 * Usage:
 *   ./concurrent_collectives sanity   [iterations] [data_size_mb]
 *   ./concurrent_collectives weekly   [iterations] [data_size_mb]
 *   ./concurrent_collectives shm_proxy_pool [world_comms] [split_rounds]
 */

#include "test_utils.hpp"
#include <dirent.h>
#include <sys/stat.h>
#include <sys/statvfs.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <limits>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

struct SanityTestConfig {
    int iterations = 100;
    size_t dataSizeMB = 16;
    int warmupIters = 10;
    bool verbose = true;
};

struct WeeklyTestConfig {
    size_t dataSizeMB = 256;
    int iterations = 1000;
    int warmupIters = 10;
    bool verbose = true;
};

// ============================================================================
// Sanity: AllReduce + AllGather + Broadcast
// ============================================================================

template <typename T>
bool testSanityConcurrent(ncclComm_t commAllReduce, ncclComm_t commAllGather, ncclComm_t commBroadcast,
                          int rank, int numRanks, size_t count, int iterations, int warmupIters,
                          bool verbose) {
    if (rank == 0 && verbose) {
        std::cout << "\n=== Concurrent Collectives (" << typeName<T>() << ") ===" << std::endl;
        std::cout << "Running: AllReduce + AllGather + Broadcast" << std::endl;
    }

    hipStream_t streamAllReduce = nullptr;
    hipStream_t streamAllGather = nullptr;
    hipStream_t streamBroadcast = nullptr;

    T* d_ar_send = nullptr;
    T* d_ar_recv = nullptr;
    T* d_ag_send = nullptr;
    T* d_ag_recv = nullptr;
    T* d_bc_buff = nullptr;

    const ncclDataType_t dtype = ncclType<T>();
    const size_t arBytes = count * sizeof(T);
    const size_t agSendCount = count / numRanks;
    const size_t agRecvCount = count;
    const size_t agSendBytes = agSendCount * sizeof(T);
    const size_t agRecvBytes = agRecvCount * sizeof(T);
    const size_t bcBytes = count * sizeof(T);

    std::vector<T> h_ar_recv(count);
    std::vector<T> h_ag_recv(agRecvCount);
    std::vector<T> h_bc_recv(count);

    bool allPassed = true;
    double totalTime = 0.0;

    try {
        HIP_CHECK(hipStreamCreate(&streamAllReduce));
        HIP_CHECK(hipStreamCreate(&streamAllGather));
        HIP_CHECK(hipStreamCreate(&streamBroadcast));

        HIP_CHECK(hipMalloc(&d_ar_send, arBytes));
        HIP_CHECK(hipMalloc(&d_ar_recv, arBytes));
        HIP_CHECK(hipMalloc(&d_ag_send, agSendBytes));
        HIP_CHECK(hipMalloc(&d_ag_recv, agRecvBytes));
        HIP_CHECK(hipMalloc(&d_bc_buff, bcBytes));

        initDataGPU(d_ar_send, count, rank, streamAllReduce);
        initDataGPU(d_ag_send, agSendCount, rank, streamAllGather);
        initDataGPU(d_bc_buff, count, rank, streamBroadcast);
        HIP_CHECK(hipStreamSynchronize(streamAllReduce));
        HIP_CHECK(hipStreamSynchronize(streamAllGather));
        HIP_CHECK(hipStreamSynchronize(streamBroadcast));

        GpuTimer timer;

        for (int iter = -warmupIters; iter < iterations; iter++) {
            const bool isWarmup = (iter < 0);

            initDataGPU(d_ar_send, count, rank, streamAllReduce);
            initDataGPU(d_ag_send, agSendCount, rank, streamAllGather);
            initDataGPU(d_bc_buff, count, rank, streamBroadcast);
            HIP_CHECK(hipStreamSynchronize(streamAllReduce));
            HIP_CHECK(hipStreamSynchronize(streamAllGather));
            HIP_CHECK(hipStreamSynchronize(streamBroadcast));

            if (!isWarmup) timer.start(streamAllReduce);

            RCCL_CHECK(ncclAllReduce(d_ar_send, d_ar_recv, count, dtype, ncclSum, commAllReduce,
                                     streamAllReduce));
            RCCL_CHECK(ncclAllGather(d_ag_send, d_ag_recv, agSendCount, dtype, commAllGather,
                                     streamAllGather));
            RCCL_CHECK(ncclBroadcast(d_bc_buff, d_bc_buff, count, dtype, 0, commBroadcast,
                                     streamBroadcast));

            HIP_CHECK(hipStreamSynchronize(streamAllReduce));
            HIP_CHECK(hipStreamSynchronize(streamAllGather));
            HIP_CHECK(hipStreamSynchronize(streamBroadcast));

            if (!isWarmup) {
                timer.stop(streamAllReduce);
                totalTime += timer.elapsed();
            }

            if (!isWarmup) {
                HIP_CHECK(hipMemcpy(h_ar_recv.data(), d_ar_recv, arBytes, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(h_ag_recv.data(), d_ag_recv, agRecvBytes, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(h_bc_recv.data(), d_bc_buff, bcBytes, hipMemcpyDeviceToHost));

                auto arResult = verifyAllReduce(h_ar_recv.data(), count, numRanks);
                auto agResult = verifyAllGather(h_ag_recv.data(), agSendCount, numRanks, rank);
                auto bcResult = verifyBroadcast(h_bc_recv.data(), count, 0);

                if (!arResult.passed || !agResult.passed || !bcResult.passed) {
                    allPassed = false;
                    if (rank == 0 && verbose) {
                        std::cout << "  Iteration " << iter << " verification:" << std::endl;
                        arResult.print("AllReduce");
                        agResult.print("AllGather");
                        bcResult.print("Broadcast");
                    }
                }
            }
        }

        if (rank == 0 && verbose) {
            double avgTime = totalTime / iterations;
            std::cout << "  Avg time: " << avgTime << " us" << std::endl;
            std::cout << "  Result: " << (allPassed ? "PASSED" : "FAILED") << std::endl;
        }
    } catch (const std::exception& e) {
        allPassed = false;
        if (rank == 0 && verbose) {
            std::cerr << "  ERROR: " << e.what() << std::endl;
        }
    }

    if (d_ar_send) (void)hipFree(d_ar_send);
    if (d_ar_recv) (void)hipFree(d_ar_recv);
    if (d_ag_send) (void)hipFree(d_ag_send);
    if (d_ag_recv) (void)hipFree(d_ag_recv);
    if (d_bc_buff) (void)hipFree(d_bc_buff);
    if (streamAllReduce) (void)hipStreamDestroy(streamAllReduce);
    if (streamAllGather) (void)hipStreamDestroy(streamAllGather);
    if (streamBroadcast) (void)hipStreamDestroy(streamBroadcast);

    return allPassed;
}

static void sanityWorkerThread(int rank, int numRanks, ncclComm_t commAllReduce,
                               ncclComm_t commAllGather, ncclComm_t commBroadcast,
                               const SanityTestConfig& config, std::atomic<unsigned>& failMask) {
    try {
        HIP_CHECK(hipSetDevice(rank));
        const size_t baseBytes = config.dataSizeMB * 1024 * 1024;

        if (rank == 0 && config.verbose) {
            std::cout << "\nTest Parameters:" << std::endl;
            std::cout << "  GPUs: " << numRanks << std::endl;
            std::cout << "  Data size: " << config.dataSizeMB << " MB" << std::endl;
            std::cout << "  Iterations: " << config.iterations << std::endl;
            std::cout << "  Warmup: " << config.warmupIters << std::endl;
        }

        auto runType = [&](auto tag) {
            using TT = decltype(tag);
            size_t count = baseBytes / sizeof(TT);
            count = (count / static_cast<size_t>(numRanks)) * static_cast<size_t>(numRanks);
            return testSanityConcurrent<TT>(commAllReduce, commAllGather, commBroadcast, rank,
                                            numRanks, count, config.iterations,
                                            config.warmupIters, config.verbose);
        };

        const bool ok_f32 = runType(float{});
        const bool ok_f64 = runType(double{});
        const bool ok_i32 = runType(int{});

        unsigned mask = 0u;
        if (!ok_f32) mask |= 1u << 0;
        if (!ok_f64) mask |= 1u << 1;
        if (!ok_i32) mask |= 1u << 2;
        if (mask) failMask.fetch_or(mask);
    } catch (const std::exception& e) {
        if (rank == 0 && config.verbose) {
            std::cerr << "Worker thread error: " << e.what() << std::endl;
        }
        failMask.fetch_or(0x7u);
    }
}

static int runSanity(int argc, char* argv[], const char* prog) {
    SanityTestConfig config;

    try {
        if (argc > 0) {
            long long iters = std::stoll(std::string(argv[0]));
            if (iters <= 0 || iters > static_cast<long long>(std::numeric_limits<int>::max())) {
                throw std::out_of_range("iterations must be in range [1, INT_MAX]");
            }
            config.iterations = static_cast<int>(iters);
        }
        if (argc > 1) {
            long long mb = std::stoll(std::string(argv[1]));
            if (mb <= 0) {
                throw std::out_of_range("data_size_mb must be >= 1");
            }
            config.dataSizeMB = static_cast<size_t>(mb);
        }
    } catch (const std::exception& e) {
        std::cerr << "Usage: " << prog << " sanity [iterations] [data_size_mb]\n"
                  << "Error: " << e.what() << std::endl;
        return EXIT_FAILURE;
    }

    try {
        int numGpus = 0;
        HIP_CHECK(hipGetDeviceCount(&numGpus));

        if (numGpus < 2) {
            std::cerr << "Error: At least 2 GPUs required for collective operations." << std::endl;
            std::cerr << "Available GPUs: " << numGpus << std::endl;
            return EXIT_FAILURE;
        }

        std::cout << "========================================" << std::endl;
        std::cout << "RCCL Concurrent Collectives - SANITY TEST" << std::endl;
        std::cout << "========================================" << std::endl;
        std::cout << "Testing concurrent collective operations on independent streams" << std::endl;
        std::cout << "without explicit ncclGroupStart/ncclGroupEnd grouping." << std::endl;

        printSystemInfo(numGpus);

        // One communicator set per concurrent stream (AllReduce / AllGather / Broadcast).
        // GroupStart/End below brackets ncclCommInitRank only.
        constexpr int kNumStreams = 3;  // AllReduce, AllGather, Broadcast
        std::vector<std::vector<ncclComm_t>> commsPerStream(
            kNumStreams, std::vector<ncclComm_t>(static_cast<size_t>(numGpus), nullptr));

        for (int s = 0; s < kNumStreams; s++) {
            ncclUniqueId uniqueId;
            RCCL_CHECK(ncclGetUniqueId(&uniqueId));
            RCCL_CHECK(ncclGroupStart());
            for (int rank = 0; rank < numGpus; rank++) {
                HIP_CHECK(hipSetDevice(rank));
                RCCL_CHECK(ncclCommInitRank(&commsPerStream[s][static_cast<size_t>(rank)], numGpus,
                                            uniqueId, rank));
            }
            RCCL_CHECK(ncclGroupEnd());
        }

        std::atomic<unsigned> failMask(0u);

        std::vector<std::thread> threads;
        for (int rank = 0; rank < numGpus; rank++) {
            threads.emplace_back(sanityWorkerThread, rank, numGpus,
                                 commsPerStream[0][static_cast<size_t>(rank)],
                                 commsPerStream[1][static_cast<size_t>(rank)],
                                 commsPerStream[2][static_cast<size_t>(rank)],
                                 std::ref(config), std::ref(failMask));
        }

        for (auto& t : threads) {
            t.join();
        }

        for (auto& commVec : commsPerStream) {
            for (auto& comm : commVec) {
                if (comm) (void)ncclCommDestroy(comm);
            }
        }

        const unsigned mask = failMask.load();
        const int failed = __builtin_popcount(mask & 0x7u);
        const int passed = 3 - failed;

        std::cout << "\n========================================" << std::endl;
        std::cout << "SANITY TEST SUMMARY" << std::endl;
        std::cout << "========================================" << std::endl;
        std::cout << "Passed: " << passed << std::endl;
        std::cout << "Failed: " << failed << std::endl;
        std::cout << "Overall: " << (failed == 0 ? "PASSED" : "FAILED") << std::endl;
        std::cout << "========================================" << std::endl;

        return (failed == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << std::endl;
        return EXIT_FAILURE;
    }
}

// ============================================================================
// Weekly: six collectives
// ============================================================================

template <typename T>
bool testAllCollectivesConcurrent(ncclComm_t comms[6], int rank, int numRanks, size_t count,
                                  int iterations, int warmupIters, bool verbose) {
    if (rank == 0 && verbose) {
        std::cout << "\n=== Concurrent Collectives (" << typeName<T>() << ") ===" << std::endl;
        std::cout << "Running: AllReduce + Reduce + AllGather + Broadcast + ReduceScatter + AllToAll"
                  << std::endl;
    }

    hipStream_t streams[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};

    size_t arCount = count;
    size_t rCount = count;
    size_t agSendCount = count / numRanks;
    size_t agRecvCount = count;
    size_t bcCount = count;
    size_t rsSendCount = count;
    size_t rsRecvCount = count / numRanks;
    size_t a2aChunkSize = count / numRanks;
    size_t a2aTotalCount = a2aChunkSize * numRanks;

    T* d_ar_send = nullptr;
    T* d_ar_recv = nullptr;
    T* d_r_send = nullptr;
    T* d_r_recv = nullptr;
    T* d_ag_send = nullptr;
    T* d_ag_recv = nullptr;
    T* d_bc_buff = nullptr;
    T* d_rs_send = nullptr;
    T* d_rs_recv = nullptr;
    T* d_a2a_send = nullptr;
    T* d_a2a_recv = nullptr;

    std::vector<T> h_ar_recv(arCount);
    std::vector<T> h_r_recv(rCount);
    std::vector<T> h_ag_recv(agRecvCount);
    std::vector<T> h_bc_recv(bcCount);
    std::vector<T> h_rs_recv(rsRecvCount);
    std::vector<T> h_a2a_recv(a2aTotalCount);

    int rootRank = 0;
    GpuTimer timer;
    std::vector<double> times;
    times.reserve(static_cast<size_t>(iterations));
    bool allPassed = true;
    int failedIters = 0;
    const ncclDataType_t dtype = ncclType<T>();

    try {
        for (int i = 0; i < 6; i++) {
            HIP_CHECK(hipStreamCreate(&streams[i]));
        }

        HIP_CHECK(hipMalloc(&d_ar_send, arCount * sizeof(T)));
        HIP_CHECK(hipMalloc(&d_ar_recv, arCount * sizeof(T)));
        HIP_CHECK(hipMalloc(&d_r_send, rCount * sizeof(T)));
        HIP_CHECK(hipMalloc(&d_r_recv, rCount * sizeof(T)));
        HIP_CHECK(hipMalloc(&d_ag_send, agSendCount * sizeof(T)));
        HIP_CHECK(hipMalloc(&d_ag_recv, agRecvCount * sizeof(T)));
        HIP_CHECK(hipMalloc(&d_bc_buff, bcCount * sizeof(T)));
        HIP_CHECK(hipMalloc(&d_rs_send, rsSendCount * sizeof(T)));
        HIP_CHECK(hipMalloc(&d_rs_recv, rsRecvCount * sizeof(T)));
        HIP_CHECK(hipMalloc(&d_a2a_send, a2aTotalCount * sizeof(T)));
        HIP_CHECK(hipMalloc(&d_a2a_recv, a2aTotalCount * sizeof(T)));

        for (int iter = -warmupIters; iter < iterations; iter++) {
            bool isWarmup = (iter < 0);

            initDataGPU(d_ar_send, arCount, rank, streams[0]);
            initDataGPU(d_r_send, rCount, rank, streams[1]);
            initDataGPU(d_ag_send, agSendCount, rank, streams[2]);
            initDataGPU(d_bc_buff, bcCount, rank, streams[3]);
            initDataGPU(d_rs_send, rsSendCount, rank, streams[4]);
            initDataGPU(d_a2a_send, a2aTotalCount, rank, streams[5]);

            for (int i = 0; i < 6; i++) {
                HIP_CHECK(hipStreamSynchronize(streams[i]));
            }

            if (!isWarmup) timer.start(streams[0]);

            RCCL_CHECK(ncclAllReduce(d_ar_send, d_ar_recv, arCount, dtype, ncclSum, comms[0], streams[0]));
            RCCL_CHECK(ncclReduce(d_r_send, d_r_recv, rCount, dtype, ncclSum, rootRank, comms[1], streams[1]));
            RCCL_CHECK(ncclAllGather(d_ag_send, d_ag_recv, agSendCount, dtype, comms[2], streams[2]));
            RCCL_CHECK(ncclBroadcast(d_bc_buff, d_bc_buff, bcCount, dtype, rootRank, comms[3], streams[3]));
            RCCL_CHECK(ncclReduceScatter(d_rs_send, d_rs_recv, rsRecvCount, dtype, ncclSum, comms[4], streams[4]));
            RCCL_CHECK(ncclAlltoAll(d_a2a_send, d_a2a_recv, a2aChunkSize, dtype, comms[5], streams[5]));

            for (int i = 0; i < 6; i++) {
                HIP_CHECK(hipStreamSynchronize(streams[i]));
            }

            if (!isWarmup) {
                timer.stop(streams[0]);
                times.push_back(timer.elapsed());
            }

            if (!isWarmup) {
                HIP_CHECK(hipMemcpy(h_ar_recv.data(), d_ar_recv, arCount * sizeof(T), hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(h_ag_recv.data(), d_ag_recv, agRecvCount * sizeof(T), hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(h_bc_recv.data(), d_bc_buff, bcCount * sizeof(T), hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(h_rs_recv.data(), d_rs_recv, rsRecvCount * sizeof(T), hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(h_a2a_recv.data(), d_a2a_recv, a2aTotalCount * sizeof(T),
                                  hipMemcpyDeviceToHost));
                if (rank == rootRank) {
                    HIP_CHECK(hipMemcpy(h_r_recv.data(), d_r_recv, rCount * sizeof(T), hipMemcpyDeviceToHost));
                }

                auto arResult = verifyAllReduce(h_ar_recv.data(), arCount, numRanks);
                VerificationResult rResult = {true, 0, 0, 0.0f, 0.0f};
                if (rank == rootRank) {
                    rResult = verifyAllReduce(h_r_recv.data(), rCount, numRanks);
                }
                auto agResult = verifyAllGather(h_ag_recv.data(), agSendCount, numRanks, rank);
                auto bcResult = verifyBroadcast(h_bc_recv.data(), bcCount, rootRank);
                auto rsResult = verifyReduceScatter(h_rs_recv.data(), rsRecvCount, numRanks, rank);
                auto a2aResult = verifyAllToAll(h_a2a_recv.data(), a2aChunkSize, numRanks, rank);

                bool iterPassed = arResult.passed && agResult.passed && bcResult.passed && rsResult.passed &&
                                  a2aResult.passed && (rank != rootRank || rResult.passed);

                if (!iterPassed) {
                    allPassed = false;
                    failedIters++;
                    if (rank == 0 && verbose && failedIters <= 3) {
                        std::cout << "  Iteration " << iter << " FAILED:" << std::endl;
                        if (!arResult.passed) arResult.print("AllReduce");
                        if (rank == rootRank && !rResult.passed) rResult.print("Reduce");
                        if (!agResult.passed) agResult.print("AllGather");
                        if (!bcResult.passed) bcResult.print("Broadcast");
                        if (!rsResult.passed) rsResult.print("ReduceScatter");
                        if (!a2aResult.passed) a2aResult.print("AllToAll");
                    }
                }
            }
        }

        if (rank == 0 && verbose) {
            double avgTime =
                times.empty() ? 0.0 : std::accumulate(times.begin(), times.end(), 0.0) / times.size();

            std::cout << "  Statistics over " << iterations << " iterations:" << std::endl;
            std::cout << "    Avg time: " << avgTime << " us" << std::endl;
            std::cout << "    Failed iterations: " << failedIters << "/" << iterations << std::endl;
            std::cout << "  Result: " << (allPassed ? "PASSED" : "FAILED") << std::endl;
        }
    } catch (const std::exception& e) {
        allPassed = false;
        if (rank == 0 && verbose) {
            std::cerr << "  ERROR: " << e.what() << std::endl;
        }
    }

    if (d_ar_send) (void)hipFree(d_ar_send);
    if (d_ar_recv) (void)hipFree(d_ar_recv);
    if (d_r_send) (void)hipFree(d_r_send);
    if (d_r_recv) (void)hipFree(d_r_recv);
    if (d_ag_send) (void)hipFree(d_ag_send);
    if (d_ag_recv) (void)hipFree(d_ag_recv);
    if (d_bc_buff) (void)hipFree(d_bc_buff);
    if (d_rs_send) (void)hipFree(d_rs_send);
    if (d_rs_recv) (void)hipFree(d_rs_recv);
    if (d_a2a_send) (void)hipFree(d_a2a_send);
    if (d_a2a_recv) (void)hipFree(d_a2a_recv);

    for (int i = 0; i < 6; i++) {
        if (streams[i]) (void)hipStreamDestroy(streams[i]);
    }

    return allPassed;
}

static void weeklyWorkerThread(int rank, int numRanks, ncclComm_t comms[6],
                               const WeeklyTestConfig& config, std::atomic<unsigned>& failMask) {
    try {
        HIP_CHECK(hipSetDevice(rank));

        const size_t baseBytes = config.dataSizeMB * 1024 * 1024;

        if (rank == 0 && config.verbose) {
            std::cout << "\nWeekly Test Parameters:" << std::endl;
            std::cout << "  GPUs: " << numRanks << std::endl;
            std::cout << "  Base data size: " << config.dataSizeMB << " MB" << std::endl;
            std::cout << "  Iterations: " << config.iterations << std::endl;
        }

        auto runType = [&](auto tag) {
            using TT = decltype(tag);
            size_t count = baseBytes / sizeof(TT);
            count = (count / static_cast<size_t>(numRanks)) * static_cast<size_t>(numRanks);
            return testAllCollectivesConcurrent<TT>(comms, rank, numRanks, count, config.iterations,
                                                    config.warmupIters, config.verbose);
        };

        const bool ok_f32 = runType(float{});
        const bool ok_f64 = runType(double{});
        const bool ok_i32 = runType(int{});

        unsigned mask = 0u;
        if (!ok_f32) mask |= 1u << 0;
        if (!ok_f64) mask |= 1u << 1;
        if (!ok_i32) mask |= 1u << 2;
        if (mask) failMask.fetch_or(mask);
    } catch (const std::exception& e) {
        if (rank == 0 && config.verbose) {
            std::cerr << "Worker thread error: " << e.what() << std::endl;
        }
        failMask.fetch_or(0x7u);
    }
}

static int runWeekly(int argc, char* argv[], const char* prog) {
    WeeklyTestConfig config;

    try {
        if (argc > 0) {
            long long iters = std::stoll(std::string(argv[0]));
            if (iters <= 0 || iters > static_cast<long long>(std::numeric_limits<int>::max())) {
                throw std::out_of_range("iterations must be in range [1, INT_MAX]");
            }
            config.iterations = static_cast<int>(iters);
        }
        if (argc > 1) {
            long long mb = std::stoll(std::string(argv[1]));
            if (mb <= 0) {
                throw std::out_of_range("data_size_mb must be >= 1");
            }
            config.dataSizeMB = static_cast<size_t>(mb);
        }
    } catch (const std::exception& e) {
        std::cerr << "Usage: " << prog << " weekly [iterations] [data_size_mb]\n"
                  << "Error: " << e.what() << std::endl;
        return EXIT_FAILURE;
    }

    try {
        int numGpus = 0;
        HIP_CHECK(hipGetDeviceCount(&numGpus));

        if (numGpus < 2) {
            std::cerr << "Error: At least 2 GPUs required." << std::endl;
            std::cerr << "Available GPUs: " << numGpus << std::endl;
            return EXIT_FAILURE;
        }

        std::cout << "================================================" << std::endl;
        std::cout << "RCCL Concurrent Collectives - WEEKLY TEST" << std::endl;
        std::cout << "================================================" << std::endl;
        std::cout << "Concurrent collective operations on independent streams" << std::endl;
        std::cout << "without explicit ncclGroupStart/ncclGroupEnd grouping." << std::endl;

        printSystemInfo(numGpus);

        // One communicator set per concurrent stream (6 collectives total).
        // GroupStart/End below brackets ncclCommInitRank only.
        constexpr int kNumStreams = 6;
        std::vector<std::vector<ncclComm_t>> commsPerStream(
            kNumStreams, std::vector<ncclComm_t>(static_cast<size_t>(numGpus), nullptr));

        for (int s = 0; s < kNumStreams; s++) {
            ncclUniqueId uniqueId;
            RCCL_CHECK(ncclGetUniqueId(&uniqueId));
            RCCL_CHECK(ncclGroupStart());
            for (int rank = 0; rank < numGpus; rank++) {
                HIP_CHECK(hipSetDevice(rank));
                RCCL_CHECK(ncclCommInitRank(&commsPerStream[s][static_cast<size_t>(rank)], numGpus,
                                            uniqueId, rank));
            }
            RCCL_CHECK(ncclGroupEnd());
        }

        // Pack per-rank comm pointers into a contiguous array so each worker thread receives
        // the 6 comms it owns (one per stream) without sharing any comm across streams.
        std::vector<std::array<ncclComm_t, 6>> rankComms(static_cast<size_t>(numGpus));
        for (int rank = 0; rank < numGpus; rank++) {
            for (int s = 0; s < kNumStreams; s++) {
                rankComms[static_cast<size_t>(rank)][s] =
                    commsPerStream[s][static_cast<size_t>(rank)];
            }
        }

        std::atomic<unsigned> failMask(0u);

        std::vector<std::thread> threads;
        for (int rank = 0; rank < numGpus; rank++) {
            threads.emplace_back(weeklyWorkerThread, rank, numGpus,
                                 rankComms[static_cast<size_t>(rank)].data(), std::ref(config),
                                 std::ref(failMask));
        }

        for (auto& t : threads) {
            t.join();
        }

        for (auto& commVec : commsPerStream) {
            for (auto& comm : commVec) {
                if (comm) (void)ncclCommDestroy(comm);
            }
        }

        const unsigned mask = failMask.load();
        const int failed = __builtin_popcount(mask & 0x7u);
        const int passed = 3 - failed;

        std::cout << "\n================================================" << std::endl;
        std::cout << "WEEKLY TEST SUMMARY" << std::endl;
        std::cout << "================================================" << std::endl;
        std::cout << "Passed: " << passed << std::endl;
        std::cout << "Failed: " << failed << std::endl;
        std::cout << "Overall: " << (failed == 0 ? "PASSED" : "FAILED") << std::endl;
        std::cout << "================================================" << std::endl;

        return (failed == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << std::endl;
        return EXIT_FAILURE;
    }
}

// ============================================================================
// shm: hold many communicators and 1-rank split children, then check /dev/shm
// ============================================================================

namespace {

constexpr uint64_t kShmMountLoBytes = 9ull << 30;    // 9 GiB
constexpr uint64_t kShmMountHiBytes = 11ull << 30;   // 11 GiB
constexpr uint64_t kLeakSlackBytes = 4ull << 20;     // 4 MiB
// Below a 1-rank proxy-ops pool on either a WARP or a non-WARP build.
// A 0 reading means the measurement missed the reservation.
constexpr uint64_t kMinPerRankBytes = 256ull << 10;  // 256 KiB
// A 1-rank pool is about 0.55–1.1 MiB (ncclProxyOpsPoolSize(1)). 4 MiB sits above that
// and below a child sized for every GPU on the node, or for NCCL_MAX_LOCAL_RANKS.
constexpr uint64_t kSplitPerRankCeilingBytes = 4ull << 20;
constexpr int kDefaultWorldComms = 32;
constexpr int kDefaultSplitRounds = 4;
constexpr size_t kAllreduceCount = 4096;

struct ShmScan {
    uint64_t totalBytes = 0;
    uint64_t maxFile = 0;
    int files = 0;
};

struct RankBarrier {
    explicit RankBarrier(int ranks) : ranks(ranks) {}

    void wait() {
        const int seen = phase.load();
        if (count.fetch_add(1) + 1 == ranks) {
            count.store(0);
            phase.fetch_add(1);
        } else {
            while (phase.load() == seen) {
                std::this_thread::yield();
            }
        }
    }

    int ranks;
    std::atomic<int> count{0};
    std::atomic<int> phase{0};
};

// 2 MiB × GPUs tracks a fixed pool (about 0.55–1.1 MiB per local rank). Cap at 64 MiB so the
// ceiling stays under a pool sized for NCCL_MAX_LOCAL_RANKS (about 83 MiB per rank). Without
// the cap, 2 MiB × GPUs passes that pool once the node has about 40 GPUs.
uint64_t segmentCeilingBytes(int numGpus) {
    const uint64_t floorBytes = 16ull << 20;
    const uint64_t capBytes = 64ull << 20;
    const uint64_t scaled = (2ull << 20) * static_cast<uint64_t>(numGpus);
    return std::min(capBytes, std::max(floorBytes, scaled));
}

ShmScan scanNcclShm() {
    ShmScan scan;
    DIR* dir = opendir("/dev/shm");
    if (!dir) {
        throw std::runtime_error(std::string("failed to open /dev/shm: ") + std::strerror(errno));
    }
    while (dirent* ent = readdir(dir)) {
        const char* name = ent->d_name;
        if (std::strncmp(name, "nccl-", 5) != 0) {
            continue;
        }
        const std::string path = std::string("/dev/shm/") + name;
        struct stat st {};
        if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
            continue;
        }
        const auto bytes = static_cast<uint64_t>(st.st_size);
        scan.totalBytes += bytes;
        scan.maxFile = std::max(scan.maxFile, bytes);
        scan.files++;
    }
    closedir(dir);
    return scan;
}

struct statvfs shmVfs() {
    struct statvfs vfs {};
    if (statvfs("/dev/shm", &vfs) != 0) {
        throw std::runtime_error(std::string("statvfs /dev/shm failed: ") + std::strerror(errno));
    }
    if (vfs.f_frsize == 0 || vfs.f_bfree > vfs.f_blocks) {
        throw std::runtime_error("statvfs /dev/shm returned an unusable block count");
    }
    return vfs;
}

uint64_t shmMountBytes() {
    const struct statvfs vfs = shmVfs();
    return static_cast<uint64_t>(vfs.f_blocks) * static_cast<uint64_t>(vfs.f_frsize);
}

// Bytes reserved on the mount, including segments RCCL has already unlinked.
// The mapping stays charged until the last rank closes it.
uint64_t shmUsedBytes() {
    const struct statvfs vfs = shmVfs();
    return (static_cast<uint64_t>(vfs.f_blocks) - static_cast<uint64_t>(vfs.f_bfree)) *
           static_cast<uint64_t>(vfs.f_frsize);
}

void destroyCommSet(std::vector<std::vector<ncclComm_t>>& comms) {
    for (auto& ranks : comms) {
        for (auto& comm : ranks) {
            if (comm) {
                (void)ncclCommDestroy(comm);
                comm = nullptr;
            }
        }
    }
}

void initWorld(std::vector<ncclComm_t>& rankComms, int numGpus) {
    ncclUniqueId uniqueId;
    RCCL_CHECK(ncclGetUniqueId(&uniqueId));
    RCCL_CHECK(ncclGroupStart());
    for (int rank = 0; rank < numGpus; rank++) {
        HIP_CHECK(hipSetDevice(rank));
        RCCL_CHECK(ncclCommInitRank(&rankComms[static_cast<size_t>(rank)], numGpus, uniqueId, rank));
    }
    RCCL_CHECK(ncclGroupEnd());
}

// True when the mount's used bytes grew by a per-rank amount inside [floor, ceiling].
// Directory names are not the measurement: RCCL unlinks nccl-* after mapping it.
// A visible nccl-* file larger than the ceiling still fails.
bool segmentsWithinCeiling(const char* what, uint64_t usedBefore, int numGpus, uint64_t ceiling,
                           std::string& why) {
    const uint64_t usedNow = shmUsedBytes();
    const uint64_t delta = usedNow > usedBefore ? usedNow - usedBefore : 0;
    const uint64_t perRank = delta / static_cast<uint64_t>(numGpus);
    const ShmScan named = scanNcclShm();
    std::cout << "  " << what << ": used " << (perRank / 1024ull) << " KiB/rank"
              << " (floor " << (kMinPerRankBytes / 1024ull) << " KiB, ceiling "
              << (ceiling / 1024ull) << " KiB), named files " << named.files << std::endl;
    if (perRank < kMinPerRankBytes) {
        std::ostringstream oss;
        oss << what << " reserved " << (perRank / 1024ull)
            << " KiB per rank, below the " << (kMinPerRankBytes / 1024ull)
            << " KiB floor. /dev/shm did not grow by a proxy-ops pool.";
        why = oss.str();
        return false;
    }
    if (perRank > ceiling || named.maxFile > ceiling) {
        std::ostringstream oss;
        oss << what << " reserved " << (perRank / 1024ull)
            << " KiB per rank (largest visible nccl-* file " << (named.maxFile / 1024ull)
            << " KiB), ceiling is " << (ceiling / 1024ull) << " KiB";
        why = oss.str();
        return false;
    }
    return true;
}

void splitRound(const std::vector<ncclComm_t>& parents, std::vector<ncclComm_t>& children, int numGpus) {
    RankBarrier barrier(numGpus);
    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(numGpus));
    for (int rank = 0; rank < numGpus; rank++) {
        threads.emplace_back([&, rank]() {
            try {
                HIP_CHECK(hipSetDevice(rank));
            } catch (const std::exception& e) {
                failures.fetch_add(1);
                std::cerr << "split rank " << rank << ": " << e.what() << std::endl;
            }
            barrier.wait();
            if (failures.load() != 0) {
                return;
            }
            try {
                // color = rank => one rank per child. Every rank must enter together.
                RCCL_CHECK(ncclCommSplit(parents[static_cast<size_t>(rank)], rank, rank,
                                         &children[static_cast<size_t>(rank)], nullptr));
            } catch (const std::exception& e) {
                failures.fetch_add(1);
                std::cerr << "split rank " << rank << ": " << e.what() << std::endl;
            }
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    if (failures.load() != 0) {
        throw std::runtime_error("ncclCommSplit failed");
    }
}

bool checkAllreduce(const std::vector<ncclComm_t>& rankComms, int numGpus) {
    RankBarrier barrier(numGpus);
    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(numGpus));
    for (int rank = 0; rank < numGpus; rank++) {
        threads.emplace_back([&, rank]() {
            float* send = nullptr;
            float* recv = nullptr;
            hipStream_t stream = nullptr;
            bool ready = false;
            try {
                HIP_CHECK(hipSetDevice(rank));
                HIP_CHECK(hipStreamCreate(&stream));
                HIP_CHECK(hipMalloc(&send, kAllreduceCount * sizeof(float)));
                HIP_CHECK(hipMalloc(&recv, kAllreduceCount * sizeof(float)));
                initDataGPU(send, kAllreduceCount, rank, stream);
                HIP_CHECK(hipStreamSynchronize(stream));
                ready = true;
            } catch (const std::exception& e) {
                failures.fetch_add(1);
                std::cerr << "allreduce rank " << rank << ": " << e.what() << std::endl;
            }
            barrier.wait();
            if (ready && failures.load() == 0) {
                try {
                    RCCL_CHECK(ncclAllReduce(send, recv, kAllreduceCount, ncclFloat, ncclSum,
                                             rankComms[static_cast<size_t>(rank)], stream));
                    HIP_CHECK(hipStreamSynchronize(stream));
                    std::vector<float> host(kAllreduceCount);
                    HIP_CHECK(hipMemcpy(host.data(), recv, kAllreduceCount * sizeof(float),
                                        hipMemcpyDeviceToHost));
                    const VerificationResult result = verifyAllReduce(host.data(), kAllreduceCount, numGpus);
                    if (!result.passed) {
                        failures.fetch_add(1);
                        if (rank == 0) {
                            result.print("shm AllReduce");
                        }
                    }
                } catch (const std::exception& e) {
                    failures.fetch_add(1);
                    std::cerr << "allreduce rank " << rank << ": " << e.what() << std::endl;
                }
            }
            if (send) (void)hipFree(send);
            if (recv) (void)hipFree(recv);
            if (stream) (void)hipStreamDestroy(stream);
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    return failures.load() == 0;
}

}  // namespace

static int runShm(int argc, char* argv[], const char* prog) {
    int worldComms = kDefaultWorldComms;
    int splitRounds = kDefaultSplitRounds;
    try {
        if (argc > 0) {
            long long worlds = std::stoll(std::string(argv[0]));
            if (worlds <= 0 || worlds > static_cast<long long>(std::numeric_limits<int>::max())) {
                throw std::out_of_range("world_comms must be in range [1, INT_MAX]");
            }
            worldComms = static_cast<int>(worlds);
        }
        if (argc > 1) {
            long long rounds = std::stoll(std::string(argv[1]));
            if (rounds < 0 || rounds > static_cast<long long>(std::numeric_limits<int>::max())) {
                throw std::out_of_range("split_rounds must be >= 0");
            }
            splitRounds = static_cast<int>(rounds);
        }
    } catch (const std::exception& e) {
        std::cerr << "Usage: " << prog << " shm_proxy_pool [world_comms] [split_rounds]\n"
                  << "Error: " << e.what() << std::endl;
        return EXIT_FAILURE;
    }

    // Children must allocate their own proxy-ops pool. A container env of 1 would hide the bug.
    setenv("NCCL_COMM_SPLIT_SHARE_RESOURCES", "0", 1);

    std::vector<std::vector<ncclComm_t>> worlds;
    std::vector<std::vector<ncclComm_t>> children;
    int rc = EXIT_SUCCESS;
    std::string why;
    uint64_t baseline = 0;
    uint64_t namedBaseline = 0;
    bool baselineCaptured = false;

    try {
        int numGpus = 0;
        HIP_CHECK(hipGetDeviceCount(&numGpus));
        if (numGpus < 2) {
            throw std::runtime_error("at least 2 GPUs are required, visible count is " +
                                     std::to_string(numGpus));
        }

        const uint64_t mountBytes = shmMountBytes();
        const uint64_t ceiling = segmentCeilingBytes(numGpus);
        std::cout << "========================================" << std::endl;
        std::cout << "RCCL COMMUNICATOR SHM HOLD" << std::endl;
        std::cout << "========================================" << std::endl;
        std::cout << "World communicators: " << worldComms << std::endl;
        std::cout << "1-rank split rounds: " << splitRounds << std::endl;
        std::cout << "World ceiling: " << (ceiling / (1024ull * 1024ull)) << " MiB per rank" << std::endl;
        std::cout << "Split ceiling: " << (kSplitPerRankCeilingBytes / (1024ull * 1024ull))
                  << " MiB per rank" << std::endl;
        std::cout << "Segment floor: " << (kMinPerRankBytes / 1024ull) << " KiB per rank" << std::endl;
        std::cout << "/dev/shm mount: " << (mountBytes / (1024ull * 1024ull * 1024ull)) << " GiB" << std::endl;
        std::cout << "NCCL_COMM_SPLIT_SHARE_RESOURCES=0" << std::endl;

        if (mountBytes < kShmMountLoBytes || mountBytes > kShmMountHiBytes) {
            throw std::runtime_error(
                "/dev/shm must be about 10 GiB (docker run --shm-size=10g). Refusing to run on this mount.");
        }

        printSystemInfo(numGpus);
        namedBaseline = scanNcclShm().totalBytes;
        baseline = shmUsedBytes();
        baselineCaptured = true;

        worlds.assign(static_cast<size_t>(worldComms),
                      std::vector<ncclComm_t>(static_cast<size_t>(numGpus), nullptr));
        for (int i = 0; i < worldComms; i++) {
            const uint64_t before = shmUsedBytes();
            initWorld(worlds[static_cast<size_t>(i)], numGpus);
            const std::string label = "world communicator " + std::to_string(i + 1);
            if (!segmentsWithinCeiling(label.c_str(), before, numGpus, ceiling, why)) {
                rc = EXIT_FAILURE;
                break;
            }
        }

        if (rc == EXIT_SUCCESS && splitRounds > 0) {
            children.assign(static_cast<size_t>(splitRounds),
                            std::vector<ncclComm_t>(static_cast<size_t>(numGpus), nullptr));
            for (int round = 0; round < splitRounds; round++) {
                const uint64_t before = shmUsedBytes();
                splitRound(worlds[0], children[static_cast<size_t>(round)], numGpus);
                const std::string label = "split round " + std::to_string(round + 1);
                if (!segmentsWithinCeiling(label.c_str(), before, numGpus, kSplitPerRankCeilingBytes, why)) {
                    rc = EXIT_FAILURE;
                    break;
                }
            }
        }

        if (rc == EXIT_SUCCESS) {
            std::cout << "  allreduce on the last world communicator" << std::endl;
            if (!checkAllreduce(worlds.back(), numGpus)) {
                rc = EXIT_FAILURE;
                why = "allreduce mismatch or runtime error on the last world communicator";
            }
        }
    } catch (const std::exception& e) {
        rc = EXIT_FAILURE;
        why = e.what();
    }

    destroyCommSet(children);
    destroyCommSet(worlds);

    // A failure before the baseline is recorded has nothing to compare. Checking then
    // would treat the rest of the mount as a leak.
    if (baselineCaptured) {
        const uint64_t usedAfter = shmUsedBytes();
        const uint64_t usedLeft = usedAfter > baseline ? usedAfter - baseline : 0;
        const uint64_t namedAfter = scanNcclShm().totalBytes;
        const uint64_t namedLeft = namedAfter > namedBaseline ? namedAfter - namedBaseline : 0;
        std::cout << "  /dev/shm still in use: " << (usedLeft / 1024ull) << " KiB above baseline" << std::endl;
        std::cout << "  nccl-* bytes after destroy: " << (namedLeft / 1024ull) << " KiB above baseline" << std::endl;
        if (usedLeft > kLeakSlackBytes || namedLeft > kLeakSlackBytes) {
            const std::string leak = "shared memory remained in /dev/shm after destroy";
            if (why.empty()) {
                why = leak;
            } else {
                why += "; " + leak;
            }
            rc = EXIT_FAILURE;
        }
    }

    std::cout << "\n========================================" << std::endl;
    std::cout << "SHM HOLD SUMMARY" << std::endl;
    std::cout << "========================================" << std::endl;
    if (rc != EXIT_SUCCESS) {
        std::cout << "Failure: " << why << std::endl;
    }
    std::cout << "Overall: " << (rc == EXIT_SUCCESS ? "PASSED" : "FAILED") << std::endl;
    std::cout << "========================================" << std::endl;
    return rc;
}

static void printUsage(const char* prog) {
    std::cerr
        << "Usage:\n"
        << "  " << prog << " sanity   [iterations] [data_size_mb]   (defaults: 100 iters, 16 MB)\n"
        << "  " << prog << " weekly   [iterations] [data_size_mb]   (defaults: 1000 iters, 256 MB)\n"
        << "  " << prog << " shm_proxy_pool [world_comms] [split_rounds]  (defaults: 32 comms, 4 rounds)\n"
        << "  " << prog << " --help | -h | help\n"
        << "\n"
        << "Model: ncclGroupStart/End only around ncclCommInitRank; collectives use separate HIP\n"
        << "streams with no collective-side grouping. sanity and weekly run float32, float64, int32;\n"
        << "warmup iterations are 10 (fixed).\n"
        << "shm_proxy_pool holds world communicators and 1-rank ncclCommSplit children. A world rank fails\n"
        << "above min(64 MiB, max(16 MiB, 2 MiB * GPUs)); a 1-rank split fails above 4 MiB. After destroy,\n"
        << "including a failed run, /dev/shm used bytes must return to the baseline (4 MiB slack).\n"
        << "Run shm_proxy_pool inside Docker with --shm-size=10g. The host /dev/shm mount is not changed.\n";
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        printUsage(argv[0]);
        return EXIT_FAILURE;
    }

    const std::string mode(argv[1]);
    if (mode == "-h" || mode == "--help" || mode == "help") {
        printUsage(argv[0]);
        return EXIT_SUCCESS;
    }
    if (mode == "sanity" || mode == "--sanity") {
        return runSanity(argc - 2, argv + 2, argv[0]);
    }
    if (mode == "weekly" || mode == "--weekly") {
        return runWeekly(argc - 2, argv + 2, argv[0]);
    }
    if (mode == "shm_proxy_pool" || mode == "--shm_proxy_pool") {
        return runShm(argc - 2, argv + 2, argv[0]);
    }

    std::cerr << "Unknown mode: " << mode << "\n";
    printUsage(argv[0]);
    return EXIT_FAILURE;
}
