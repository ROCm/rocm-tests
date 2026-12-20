// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Long-running HIP target for attach/detach. Each step launches <kernels> short kernels on one stream and synchronizes;
// prints one line per step. Every HIP call is checked.
//   attach_target <seconds> <kernels_per_step> [children]
// With children > 0 the process forks and execs that many copies of itself (children=0), uses no GPU itself, waits for
// them and prints "PARENT child=<pid> exit=<code> signal=<sig>" per child.
// Output per GPU process: "STEP pid=<p> i=<n> t_s=<since start> ms=<step ms> launched=<total>", then
// "DONE pid=<p> launched=<n>"; a failing HIP call prints "HIPFAIL pid=<p> step=<call> error=<name>" and exits 3.
#include <hip/hip_runtime.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CHECK(step, call)                                                                                  \
    do {                                                                                                   \
        hipError_t e_ = (call);                                                                            \
        if (e_ != hipSuccess) {                                                                            \
            printf("HIPFAIL pid=%d step=%s error=%s\n", getpid(), step, hipGetErrorName(e_));              \
            fflush(stdout);                                                                                \
            exit(3);                                                                                       \
        }                                                                                                  \
    } while (0)

__global__ void work(float* p, int iters) {
    float a = threadIdx.x;
    for (int i = 0; i < iters; ++i) a = a * 1.0001f + 0.5f;
    if (a == -1.f) p[blockIdx.x] = a;
}

int main(int argc, char** argv) {
    double secs = argc > 1 ? atof(argv[1]) : 60;
    int kps = argc > 2 ? atoi(argv[2]) : 200;
    int children = argc > 3 ? atoi(argv[3]) : 0;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (children > 0) {
        std::vector<pid_t> pids;
        for (int c = 0; c < children; ++c) {
            pid_t p = fork();
            if (p < 0) {
                perror("fork");
                return 2;
            }
            if (p == 0) {
                std::string s = std::to_string(secs), k = std::to_string(kps);
                execl("/proc/self/exe", argv[0], s.c_str(), k.c_str(), "0", (char*)nullptr);
                _exit(127);
            }
            pids.push_back(p);
        }
        int bad = 0;
        for (auto p : pids) {
            int st = 0;
            if (waitpid(p, &st, 0) != p) {
                perror("waitpid");
                return 2;
            }
            int code = WIFEXITED(st) ? WEXITSTATUS(st) : -1, sig = WIFSIGNALED(st) ? WTERMSIG(st) : 0;
            bad += code != 0;
            printf("PARENT child=%d exit=%d signal=%d\n", p, code, sig);
        }
        return bad ? 1 : 0;
    }
    float* d = nullptr;
    CHECK("hipMalloc", hipMalloc(&d, 1 << 20));
    hipStream_t s;
    CHECK("hipStreamCreate", hipStreamCreate(&s));
    auto t0 = std::chrono::steady_clock::now();
    long launched = 0;
    for (int i = 0;; ++i) {
        auto a = std::chrono::steady_clock::now();
        for (int k = 0; k < kps; ++k) work<<<4, 64, 0, s>>>(d, 2000);
        CHECK("kernel_launch", hipGetLastError());
        CHECK("hipStreamSynchronize", hipStreamSynchronize(s));
        launched += kps;
        auto b = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(b - a).count();
        double ts = std::chrono::duration<double>(b - t0).count();
        printf("STEP pid=%d i=%d t_s=%.3f ms=%.3f launched=%ld\n", getpid(), i, ts, ms, launched);
        if (ts > secs) break;
    }
    CHECK("hipStreamDestroy", hipStreamDestroy(s));
    CHECK("hipFree", hipFree(d));
    printf("DONE pid=%d launched=%ld\n", getpid(), launched);
    return 0;
}
