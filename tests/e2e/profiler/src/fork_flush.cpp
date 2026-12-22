// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// fork() right after a termination signal, in a GPU program that handles the signal itself.
//   fork_flush raise [n_kernels]   raise(SIGTERM) in the program, then fork at once from FORK_THREADS threads (default
//                                  8, 50 children each); without a profiler the program's handler runs and it goes on
//   fork_flush loop  [n_kernels]   keep forking short-lived children until SIGTERM arrives from outside
// Runs n_kernels (default 20000) small kernels first. Each child calls _exit(7) at once. The parent waits up to 10 s
// for each child; a child that has not exited by then is reported as "CHILD_STUCK pid=<pid>" and left alone (the
// runner inspects it). Prints "READY pid=<pid>" before the signal step and "RESULT forks=<n> stuck=<k> handler_ran=<0|1>
// fork_errors=<e>" at the end (forks counts successful forks only; fork_errors > 0 makes the exit status 4).
// Exit 2: a HIP call or kernel launch failed before the fork step.
#include <hip/hip_runtime.h>

#include <errno.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

static volatile sig_atomic_t g_stop = 0;
static std::atomic<long>     g_fork_errors{0};
static void                  on_term(int)
{
    g_stop = 1;
    const char m[] = "HANDLER SIGTERM ran\n";
    (void) !write(1, m, sizeof(m) - 1);
}

__global__ void count(unsigned* c)
{
    if(threadIdx.x == 0) atomicAdd(c, 1u);
}

// fork one child that exits with 7; returns 1 if it did not exit within 10 s, -1 if fork failed
static int fork_one()
{
    pid_t p = fork();
    if(p == 0) _exit(7);
    if(p < 0)
    {
        ++g_fork_errors;
        return -1;
    }
    auto t0 = std::chrono::steady_clock::now();
    int  st = 0;
    pid_t w;
    while((w = waitpid(p, &st, WNOHANG)) == 0 || (w < 0 && errno == EINTR))
    {
        if(std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10))
        {
            printf("CHILD_STUCK pid=%d\n", (int) p);
            return 1;
        }
        usleep(1000);
    }
    return 0;
}

int main(int argc, char** argv)
{
    const char* mode = argc > 1 ? argv[1] : "raise";
    long        n    = argc > 2 ? atol(argv[2]) : 20000;
    setvbuf(stdout, nullptr, _IONBF, 0);
    struct sigaction a{};
    a.sa_handler = on_term;
    sigaction(SIGTERM, &a, nullptr);

    unsigned* c;
    if(hipMalloc(&c, sizeof(unsigned)) != hipSuccess) return 2;
    for(long i = 0; i < n; ++i) hipLaunchKernelGGL(count, dim3(1), dim3(64), 0, 0, c);
    if(hipGetLastError() != hipSuccess || hipDeviceSynchronize() != hipSuccess) return 2;

    long forks = 0, stuck = 0;
    printf("READY pid=%d kernels=%ld mode=%s\n", (int) getpid(), n, mode);
    if(!strcmp(mode, "raise"))
    {
        const int         nthreads = getenv("FORK_THREADS") ? atoi(getenv("FORK_THREADS")) : 8;
        std::atomic<long> n_forks{0}, n_stuck{0};
        raise(SIGTERM);
        printf("STEP raised SIGTERM, forking from %d threads\n", nthreads);
        std::vector<std::thread> th;
        for(int t = 0; t < nthreads; ++t)
            th.emplace_back([&] {
                for(int i = 0; i < 50; ++i)
                {
                    int r = fork_one();
                    if(r < 0) continue;
                    ++n_forks;
                    n_stuck += r;
                }
            });
        for(auto& x : th) x.join();
        forks = n_forks, stuck = n_stuck;
        for(int i = 0; i < 100 && !g_stop; ++i) usleep(100000);
    }
    else
    {
        while(!g_stop)
        {
            int r = fork_one();
            if(r < 0)
            {
                usleep(1000);
                continue;
            }
            stuck += r, ++forks;
        }
    }
    printf("RESULT forks=%ld stuck=%ld handler_ran=%d fork_errors=%ld\n", forks, stuck, (int) g_stop, g_fork_errors.load());
    return g_fork_errors ? 4 : 0;
}
