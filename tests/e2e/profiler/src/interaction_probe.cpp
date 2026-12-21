// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Profiler interaction probe: each case exercises one way a profiler changes how a program runs (queue interception,
// dispatch serialization, completion processing on ROCr's async thread, signal handling, fork and exit hooks, the
// cooperative queue, HIP's stream-to-queue placement, SDMA copy packets under copy profiling) and
// checks its own result. One case per process.
//   interaction_probe <case> [module.hsaco]      interaction_probe list
// Prints "CASE <name> ok=<1|0> key=value ..." and exits 0 (ok), 1 (wrong result) or 3 (watchdog: a stage hung).
// Every HIP call and every launch (hipGetLastError) is checked: a failure prints "CASE <name> ok=0 error=<call>:<error>"
// and exits 1, so a launch that failed is not mistaken for a behaviour change.
// Waits that can hang under a profiler are bounded (kernels and host functions give up after a few seconds) so a
// behaviour change shows as a measured result, not as a stuck process.
#include <hip/hip_ext.h>
#include <hip/hip_cooperative_groups.h>
#include <hip/hip_runtime.h>

#include "attach_gate.h"

#include <dirent.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <thread>
#include <vector>

static const char*              g_case = "?";
static std::atomic<const char*> g_stage{"start"};
static double                   g_ticks_per_s = 1e8;

#define CHECK(x)                                                                                   \
    do                                                                                             \
    {                                                                                              \
        hipError_t e_ = (x);                                                                       \
        if(e_ != hipSuccess)                                                                       \
        {                                                                                          \
            printf("CASE %s ok=0 error=%s:%s\n", g_case, #x, hipGetErrorString(e_));               \
            fflush(stdout);                                                                        \
            _exit(1);                                                                              \
        }                                                                                          \
    } while(0)

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static std::atomic<bool> g_case_done{false};

static void watchdog(double seconds)
{
    std::thread([seconds] {
        std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
        if(g_case_done) return;
        printf("CASE %s ok=0 hang_at=%s watchdog_s=%.0f\n", g_case, g_stage.load(), seconds);
        fflush(stdout);
        _exit(3);
    }).detach();
}

// PROFILER_TEST_ATTACH_GATE: attach before the case body, detach after it (attach_gate.h).
static void attach_gate() { test_attach_gate(); }
static void detach_gate() { test_detach_gate(); }

static int kfd_queues()
{
    char path[128];
    snprintf(path, sizeof(path), "/sys/class/kfd/kfd/proc/%d/queues", getpid());
    DIR* d = opendir(path);
    if(!d) return -1;
    int n = 0;
    while(dirent* e = readdir(d))
        if(e->d_name[0] != '.') ++n;
    closedir(d);
    return n;
}

static double thread_cpu_s()
{
    rusage ru{};
    getrusage(RUSAGE_THREAD, &ru);
    return ru.ru_utime.tv_sec + ru.ru_stime.tv_sec + 1e-6 * (ru.ru_utime.tv_usec + ru.ru_stime.tv_usec);
}

// ------------------------------------------------------------------------------------------------ kernels

__device__ inline int sys_load(int* p) { return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM); }
__device__ inline void sys_store(int* p, int v) { __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM); }

// waits until *flag == want or timeout ticks of the constant-rate wall clock; result 1 = saw the flag, 2 = timed out
__global__ void k_spin_until(int* flag, int want, unsigned long long timeout, int* result)
{
    unsigned long long t0 = wall_clock64();
    while(sys_load(flag) != want)
        if(wall_clock64() - t0 > timeout)
        {
            sys_store(result, 2);
            return;
        }
    sys_store(result, 1);
}

__global__ void k_set(int* flag, int v) { sys_store(flag, v); }

__global__ void k_busy(unsigned long long ticks)
{
    unsigned long long t0 = wall_clock64();
    while(wall_clock64() - t0 < ticks) {}
}

__global__ void k_count(unsigned* c)
{
    if(threadIdx.x == 0) atomicAdd(c, 1u);
}

// thread 0 of every workgroup records where it ran: XCC (gfx94x), shader engine and CU (gfx9) or WGP (gfx10 and later,
// which have HW_ID1 instead of HW_ID)
__global__ void k_where(unsigned* out, unsigned long long ticks)
{
    if(threadIdx.x == 0)
    {
        unsigned hw = 0, xcc = 0, cu = 0, se = 0;
#if defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__)
        asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID1)" : "=s"(hw));
        cu = (((hw >> 16) & 0x1) << 4) | ((hw >> 10) & 0xf);  // shader array, WGP
        se = (hw >> 18) & 0x7;
#else
        asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID)" : "=s"(hw));
        cu = (hw >> 8) & 0xf;
        se = (hw >> 13) & 0x7;
#if defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__) || defined(__gfx950__)
        asm volatile("s_getreg_b32 %0, hwreg(HW_REG_XCC_ID)" : "=s"(xcc));
#endif
#endif
        out[blockIdx.x] = ((xcc & 0xf) << 16) | (se << 8) | cu;
    }
    unsigned long long t0 = wall_clock64();
    while(wall_clock64() - t0 < ticks) {}
}

// one step of a cross-stream chain: the value written by the previous step must be visible
__global__ void k_chain(int* v, int expect, int next, int* bad)
{
    if(*v != expect) atomicAdd(bad, 1);
    *v = next;
}

__global__ void k_check_buf(const int* buf, int n, int want, int* bad)
{
    for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        if(buf[i] != want) atomicAdd(bad, 1);
}

__global__ void k_copy_flag(const int* src, int* flag) { sys_store(flag, src[0]); }

__global__ void k_coop(unsigned* out, int rounds)
{
    namespace cg = cooperative_groups;
    cg::grid_group g = cg::this_grid();
    for(int r = 0; r < rounds; ++r)
    {
        if(threadIdx.x == 0) atomicAdd(out + r, 1u);
        g.sync();
    }
}

__global__ void k_fill(unsigned* p, size_t n, unsigned seed)
{
    for(size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        p[i] = (unsigned) i * 2654435761u + seed;
}

// ------------------------------------------------------------------------------------------------ cases

static unsigned long long ticks(double s) { return (unsigned long long)(s * g_ticks_per_s); }

// 1. A kernel on stream 1 waits for a flag that a kernel on stream 2 sets: needs both kernels resident at once.
static int case_xstream_spin()
{
    int *flag, *result;
    CHECK(hipHostMalloc(&flag, sizeof(int), hipHostMallocCoherent));
    CHECK(hipHostMalloc(&result, sizeof(int), hipHostMallocCoherent));
    *flag = 0, *result = 0;
    hipStream_t s1, s2;
    CHECK(hipStreamCreateWithFlags(&s1, hipStreamNonBlocking));
    CHECK(hipStreamCreateWithFlags(&s2, hipStreamNonBlocking));
    double t0 = now_s();
    g_stage = "spin_and_set";
    hipLaunchKernelGGL(k_spin_until, dim3(1), dim3(1), 0, s1, flag, 1, ticks(5.0), result);
    hipLaunchKernelGGL(k_set, dim3(1), dim3(1), 0, s2, flag, 1);
    CHECK(hipGetLastError());
    CHECK(hipStreamSynchronize(s2));
    CHECK(hipStreamSynchronize(s1));
    double ms = 1e3 * (now_s() - t0);
    printf("CASE %s ok=%d concurrent=%d wait_ms=%.1f\n", g_case, *result == 1, *result == 1, ms);
    return *result == 1 ? 0 : 1;
}

struct host_wait
{
    int*   flag;
    int    seen;
    double waited_ms;
};

static void host_wait_fn(void* p)
{
    auto*  w  = static_cast<host_wait*>(p);
    double t0 = now_s();
    while(__atomic_load_n(w->flag, __ATOMIC_ACQUIRE) != 1 && now_s() - t0 < 8.0)
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    w->seen      = __atomic_load_n(w->flag, __ATOMIC_ACQUIRE) == 1;
    w->waited_ms = 1e3 * (now_s() - t0);
}

// 2/3. A host function on stream 1 waits for work on stream 2 (a kernel, or a copy followed by a kernel). Without a
// profiler the GPU work runs on its own; when the profiler needs the thread that runs host functions to process
// completions, the work on stream 2 can only finish after the host function gives up.
static int case_hostfunc(bool with_copy)
{
    int *flag, *src, *dev;
    CHECK(hipHostMalloc(&flag, sizeof(int), hipHostMallocCoherent));
    const size_t n = (4u << 20) / sizeof(int);
    CHECK(hipHostMalloc(&src, n * sizeof(int)));
    CHECK(hipMalloc(&dev, n * sizeof(int)));
    for(size_t i = 0; i < n; ++i) src[i] = 1;
    *flag = 0;
    hipStream_t s1, s2;
    CHECK(hipStreamCreateWithFlags(&s1, hipStreamNonBlocking));
    CHECK(hipStreamCreateWithFlags(&s2, hipStreamNonBlocking));
    hipLaunchKernelGGL(k_busy, dim3(1), dim3(64), 0, s1, ticks(0.001));
    host_wait w{flag, 0, 0};
    g_stage = "host_function_waits";
    CHECK(hipLaunchHostFunc(s1, host_wait_fn, &w));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    hipLaunchKernelGGL(k_busy, dim3(1), dim3(64), 0, s2, ticks(0.001));
    if(with_copy)
    {
        CHECK(hipMemcpyAsync(dev, src, n * sizeof(int), hipMemcpyHostToDevice, s2));
        hipLaunchKernelGGL(k_copy_flag, dim3(1), dim3(1), 0, s2, dev, flag);
    }
    else
        hipLaunchKernelGGL(k_set, dim3(1), dim3(1), 0, s2, flag, 1);
    CHECK(hipGetLastError());
    CHECK(hipStreamSynchronize(s1));
    CHECK(hipStreamSynchronize(s2));
    printf("CASE %s ok=%d independent=%d host_wait_ms=%.1f\n", g_case, w.seen, w.seen, w.waited_ms);
    return w.seen ? 0 : 1;
}

static void sleep_fn(void*) { std::this_thread::sleep_for(std::chrono::milliseconds(2)); }

// 4. Streams created while a host callback is pending, then destroyed (the pattern of a known stream create/destroy deadlock); KFD queues before/after.
static int case_stream_churn()
{
    hipStream_t warm;
    CHECK(hipStreamCreate(&warm));
    unsigned* c;
    CHECK(hipMalloc(&c, sizeof(unsigned)));
    hipLaunchKernelGGL(k_count, dim3(1), dim3(64), 0, warm, c);
    CHECK(hipGetLastError());
    CHECK(hipStreamSynchronize(warm));
    int    q0 = kfd_queues(), qmax = q0;
    double worst_destroy = 0;
    for(int i = 0; i < 40; ++i)
    {
        g_stage = "create_while_callback_pending";
        hipStream_t a, b;
        CHECK(hipStreamCreate(&a));
        hipLaunchKernelGGL(k_count, dim3(1), dim3(64), 0, a, c);
        CHECK(hipLaunchHostFunc(a, sleep_fn, nullptr));
        CHECK(hipStreamCreate(&b));
        hipLaunchKernelGGL(k_count, dim3(1), dim3(64), 0, b, c);
        CHECK(hipGetLastError());
        qmax = std::max(qmax, kfd_queues());
        g_stage = "destroy";
        double t0 = now_s();
        CHECK(hipStreamDestroy(a));
        CHECK(hipStreamDestroy(b));
        worst_destroy = std::max(worst_destroy, now_s() - t0);
    }
    CHECK(hipDeviceSynchronize());
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    unsigned h = 0;
    CHECK(hipMemcpy(&h, c, sizeof(h), hipMemcpyDeviceToHost));
    int q1 = kfd_queues();
    printf("CASE %s ok=%d launches=%u/81 kfd_queues_before=%d kfd_queues_max=%d kfd_queues_after=%d worst_destroy_ms=%.1f\n",
           g_case, h == 81, h, q0, qmax, q1, 1e3 * worst_destroy);
    return h == 81 ? 0 : 1;
}

// 5. A stream limited to 8 CUs (KFD mask bits 0-7: CU 0 of shader engine 0 on each die): where its workgroups ran.
static int case_cumask()
{
    const int nb = 2048;
    unsigned *out_m, *out_f;
    CHECK(hipMalloc(&out_m, nb * sizeof(unsigned)));
    CHECK(hipMalloc(&out_f, nb * sizeof(unsigned)));
    std::vector<uint32_t> mask = {0xFFu};
    hipStream_t sm, sf;
    CHECK(hipExtStreamCreateWithCUMask(&sm, (uint32_t) mask.size(), mask.data()));
    CHECK(hipStreamCreate(&sf));
    g_stage = "masked_and_full";
    hipLaunchKernelGGL(k_where, dim3(nb), dim3(64), 0, sm, out_m, ticks(0.0002));
    hipLaunchKernelGGL(k_where, dim3(nb), dim3(64), 0, sf, out_f, ticks(0.0002));
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    std::vector<unsigned> hm(nb), hf(nb);
    CHECK(hipMemcpy(hm.data(), out_m, nb * sizeof(unsigned), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(hf.data(), out_f, nb * sizeof(unsigned), hipMemcpyDeviceToHost));
    std::set<unsigned> cm(hm.begin(), hm.end()), cf(hf.begin(), hf.end());
    // the mask allows 8 CUs; the full stream must reach more of them (on a GPU with more than 8 CUs)
    int cus = 0;
    CHECK(hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, 0));
    bool ok = !cm.empty() && cm.size() <= 8 && (cus <= 8 || cf.size() > cm.size());
    printf("CASE %s ok=%d masked_cus=%zu full_cus=%zu mask_honoured=%d\n", g_case, ok, cm.size(), cf.size(), cm.size() <= 8);
    return ok ? 0 : 1;
}

// 7. A chain across 6 streams with event dependencies: every step must see the previous step's write.
static int case_event_chain()
{
    const int ns = 6, rounds = 400;
    int *v, *bad;
    CHECK(hipMalloc(&v, sizeof(int)));
    CHECK(hipMalloc(&bad, sizeof(int)));
    CHECK(hipMemset(v, 0, sizeof(int)));
    CHECK(hipMemset(bad, 0, sizeof(int)));
    std::vector<hipStream_t> s(ns);
    std::vector<hipEvent_t>  e(ns);
    for(int i = 0; i < ns; ++i)
    {
        CHECK(hipStreamCreateWithFlags(&s[i], hipStreamNonBlocking));
        CHECK(hipEventCreateWithFlags(&e[i], hipEventDisableTiming));
    }
    g_stage = "chain";
    double t0 = now_s();
    int    val = 0;
    for(int r = 0; r < rounds; ++r)
        for(int i = 0; i < ns; ++i)
        {
            int prev = (i + ns - 1) % ns;
            if(r || i) CHECK(hipStreamWaitEvent(s[i], e[prev], 0));
            hipLaunchKernelGGL(k_chain, dim3(1), dim3(1), 0, s[i], v, val, val + 1, bad);
            ++val;
            CHECK(hipEventRecord(e[i], s[i]));
        }
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    double us = 1e6 * (now_s() - t0) / (rounds * ns);
    int    hb = 0;
    CHECK(hipMemcpy(&hb, bad, sizeof(int), hipMemcpyDeviceToHost));
    printf("CASE %s ok=%d out_of_order=%d us_per_hop=%.1f\n", g_case, hb == 0, hb, us);
    return hb == 0 ? 0 : 1;
}

// 8. A copy on one stream feeds a kernel on another stream through an event: the kernel must see the copied data.
static int case_copy_event()
{
    const int n = 1 << 20, rounds = 100;
    int *src, *dev, *bad;
    CHECK(hipHostMalloc(&src, n * sizeof(int)));
    CHECK(hipMalloc(&dev, n * sizeof(int)));
    CHECK(hipMalloc(&bad, sizeof(int)));
    CHECK(hipMemset(bad, 0, sizeof(int)));
    hipStream_t a, b;
    hipEvent_t  e;
    CHECK(hipStreamCreateWithFlags(&a, hipStreamNonBlocking));
    CHECK(hipStreamCreateWithFlags(&b, hipStreamNonBlocking));
    CHECK(hipEventCreateWithFlags(&e, hipEventDisableTiming));
    g_stage = "copy_then_check";
    double t0 = now_s();
    for(int r = 0; r < rounds; ++r)
    {
        CHECK(hipStreamSynchronize(a));
        for(int i = 0; i < n; ++i) src[i] = r;
        CHECK(hipMemcpyAsync(dev, src, n * sizeof(int), hipMemcpyHostToDevice, a));
        CHECK(hipEventRecord(e, a));
        CHECK(hipStreamWaitEvent(b, e, 0));
        hipLaunchKernelGGL(k_check_buf, dim3(256), dim3(256), 0, b, dev, n, r, bad);
        CHECK(hipGetLastError());
        CHECK(hipStreamSynchronize(b));
    }
    double ms = 1e3 * (now_s() - t0) / rounds;
    int    hb = 0;
    CHECK(hipMemcpy(&hb, bad, sizeof(int), hipMemcpyDeviceToHost));
    printf("CASE %s ok=%d stale_elements=%d ms_per_round=%.2f\n", g_case, hb == 0, hb, ms);
    return hb == 0 ? 0 : 1;
}

// 9. hipDeviceScheduleBlockingSync: the waiting thread should sleep, not spin, while a 1 s kernel runs.
static int case_blocking_sync()
{
    CHECK(hipSetDeviceFlags(hipDeviceScheduleBlockingSync));
    int khz = 0;
    CHECK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0));
    g_ticks_per_s = 1e3 * khz;
    hipLaunchKernelGGL(k_busy, dim3(1), dim3(64), 0, 0, ticks(0.001));
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    attach_gate();
    g_stage = "blocking_wait";
    hipLaunchKernelGGL(k_busy, dim3(1), dim3(64), 0, 0, ticks(1.0));
    CHECK(hipGetLastError());
    double c0 = thread_cpu_s(), t0 = now_s();
    CHECK(hipDeviceSynchronize());
    double cpu = thread_cpu_s() - c0, wall = now_s() - t0;
    printf("CASE %s ok=1 wait_cpu_fraction=%.3f wait_s=%.2f\n", g_case, cpu / wall, wall);
    return 0;
}

// 10. 30,000 kernels on one stream without a sync: queue wrap-around and overflow handling; every launch must run.
static int case_ring_full()
{
    const unsigned n = 30000;
    unsigned*      c;
    CHECK(hipMalloc(&c, sizeof(unsigned)));
    CHECK(hipMemset(c, 0, sizeof(unsigned)));
    hipStream_t s;
    CHECK(hipStreamCreate(&s));
    g_stage = "flood";
    double t0 = now_s();
    for(unsigned i = 0; i < n; ++i) hipLaunchKernelGGL(k_count, dim3(1), dim3(64), 0, s, c);
    double tl = now_s() - t0;
    CHECK(hipGetLastError());
    CHECK(hipStreamSynchronize(s));
    double   tt = now_s() - t0;
    unsigned h  = 0;
    CHECK(hipMemcpy(&h, c, sizeof(h), hipMemcpyDeviceToHost));
    printf("CASE %s ok=%d executed=%u/%u us_per_launch=%.2f total_s=%.2f\n", g_case, h == n, h, n, 1e6 * tl / n, tt);
    return h == n ? 0 : 1;
}

// 11. 16 threads launch on their own streams and on one shared stream at the same time: every launch must run.
static int case_threads()
{
    const int T = 16, per = 1000;
    unsigned *own, *shared;
    CHECK(hipMalloc(&own, T * sizeof(unsigned)));
    CHECK(hipMalloc(&shared, sizeof(unsigned)));
    CHECK(hipMemset(own, 0, T * sizeof(unsigned)));
    CHECK(hipMemset(shared, 0, sizeof(unsigned)));
    hipStream_t ss;
    CHECK(hipStreamCreate(&ss));
    std::vector<hipStream_t> st(T);
    for(auto& s : st) CHECK(hipStreamCreate(&s));
    g_stage = "threads_launch";
    double                   t0 = now_s();
    std::vector<std::thread> th;
    std::atomic<int>         launch_errors{0};  // hipGetLastError is per thread
    for(int t = 0; t < T; ++t)
        th.emplace_back([&, t] {
            for(int i = 0; i < per; ++i)
            {
                hipLaunchKernelGGL(k_count, dim3(1), dim3(64), 0, st[t], own + t);
                hipLaunchKernelGGL(k_count, dim3(1), dim3(64), 0, ss, shared);
            }
            if(hipGetLastError() != hipSuccess) ++launch_errors;
        });
    for(auto& x : th) x.join();
    if(launch_errors)
    {
        printf("CASE %s ok=0 error=hipLaunchKernel_failed_in_%d_threads\n", g_case, launch_errors.load());
        fflush(stdout);
        _exit(1);
    }
    CHECK(hipDeviceSynchronize());
    double                us = 1e6 * (now_s() - t0) / (2.0 * T * per);
    std::vector<unsigned> h(T);
    unsigned              hs = 0;
    CHECK(hipMemcpy(h.data(), own, T * sizeof(unsigned), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(&hs, shared, sizeof(unsigned), hipMemcpyDeviceToHost));
    int lost = (int) (T * per - hs);
    for(unsigned x : h) lost += per - (int) x;
    printf("CASE %s ok=%d lost_launches=%d us_per_launch=%.2f\n", g_case, lost == 0, lost, us);
    return lost == 0 ? 0 : 1;
}

// 12. A module is loaded, used and unloaded while an unrelated 2 s kernel runs on another stream.
static int case_module_unload(const char* path)
{
    if(!path)
    {
        printf("CASE %s ok=0 error=no_module_path\n", g_case);
        return 1;
    }
    hipStream_t sl, sm;
    CHECK(hipStreamCreateWithFlags(&sl, hipStreamNonBlocking));
    CHECK(hipStreamCreateWithFlags(&sm, hipStreamNonBlocking));
    unsigned* c;  // allocated before the long kernel starts: hipMalloc and hipFree synchronize the device
    CHECK(hipMalloc(&c, sizeof(unsigned)));
    hipLaunchKernelGGL(k_busy, dim3(1), dim3(64), 0, sl, ticks(0.001));
    CHECK(hipGetLastError());
    CHECK(hipStreamSynchronize(sl));
    hipLaunchKernelGGL(k_busy, dim3(1), dim3(64), 0, sl, ticks(2.0));
    CHECK(hipGetLastError());
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    double worst = 0, sum = 0, worst_load = 0;
    for(int i = 0; i < 5; ++i)
    {
        g_stage = "module_load_use_unload";
        hipModule_t   m;
        hipFunction_t f;
        double        tl = now_s();
        CHECK(hipModuleLoad(&m, path));
        worst_load = std::max(worst_load, now_s() - tl);
        CHECK(hipModuleGetFunction(&f, m, "probe_module_kernel"));
        void* args[] = {&c};
        CHECK(hipModuleLaunchKernel(f, 1, 1, 1, 64, 1, 1, 0, sm, args, nullptr));
        CHECK(hipStreamSynchronize(sm));
        double t0 = now_s();
        CHECK(hipModuleUnload(m));
        double dt = now_s() - t0;
        worst = std::max(worst, dt), sum += dt;
    }
    int busy = hipStreamQuery(sl) == hipErrorNotReady;
    CHECK(hipStreamSynchronize(sl));
    printf("CASE %s ok=1 worst_load_ms=%.1f worst_unload_ms=%.1f mean_unload_ms=%.1f other_kernel_still_running=%d\n", g_case,
           1e3 * worst_load, 1e3 * worst, 1e3 * sum / 5, busy);
    return 0;
}

// 13. fork without exec after the GPU was used; the child exits normally (atexit handlers run).
static int case_fork_exit()
{
    unsigned* c;
    CHECK(hipMalloc(&c, sizeof(unsigned)));
    hipLaunchKernelGGL(k_count, dim3(1), dim3(64), 0, 0, c);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    g_stage = "fork";
    fflush(stdout);
    pid_t p = fork();
    if(p == 0) exit(0);
    double t0 = now_s();
    int    st = 0, done = 0;
    while(now_s() - t0 < 20.0)
    {
        if(waitpid(p, &st, WNOHANG) == p)
        {
            done = 1;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if(!done) kill(p, SIGKILL), waitpid(p, &st, 0);
    printf("CASE %s ok=%d child_exited=%d child_exit_ms=%.1f\n", g_case, done, done, 1e3 * (now_s() - t0));
    return done ? 0 : 1;
}

// 14. Signal semantics the application relies on: sigaction's old action, the latest handler is the one that runs,
// SA_RESETHAND, and the exit status of a child reaped by the application after a signal.
static volatile sig_atomic_t g_hit = 0;
static void                  h1(int) { g_hit = 1; }
static void                  h2(int) { g_hit = 2; }
static void                  h3(int) { g_hit = 3; }
static pid_t                 g_child = -1;
static volatile int          g_child_status = -1;
static void                  h_reap(int)
{
    int st = 0;
    if(waitpid(g_child, &st, 0) == g_child && WIFEXITED(st)) g_child_status = WEXITSTATUS(st);
}

static void sub(const char* k, int v)
{
    printf("SUB %s %s=%d\n", g_case, k, v);
    fflush(stdout);
}

static int case_signals()
{
    unsigned* c;
    CHECK(hipMalloc(&c, sizeof(unsigned)));
    hipLaunchKernelGGL(k_count, dim3(1), dim3(64), 0, 0, c);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    g_stage = "signals";
    // sub-checks are printed one by one: a profiler that terminates the process on a signal leaves the earlier ones
    struct sigaction a{}, old{};
    a.sa_handler = h1;
    sigaction(SIGTERM, &a, nullptr);
    a.sa_handler = h2;
    sigaction(SIGTERM, &a, &old);
    int oldact_ok = old.sa_handler == h1;
    sub("oldact_is_previous_handler", oldact_ok);
    struct sigaction r{}, q{};
    r.sa_handler = h3;
    r.sa_flags   = SA_RESETHAND;
    sigaction(SIGQUIT, &r, nullptr);
    g_hit = 0;
    raise(SIGQUIT);
    sigaction(SIGQUIT, nullptr, &q);
    int quit_ran     = g_hit == 3;
    int resethand_ok = quit_ran && q.sa_handler == SIG_DFL;
    sub("sigquit_handler_runs", quit_ran);
    sub("resethand", resethand_ok);
    struct sigaction w{};
    w.sa_handler = h_reap;
    sigaction(SIGINT, &w, nullptr);
    fflush(stdout);
    g_child = fork();
    if(g_child == 0)
    {
        usleep(200000);
        _exit(7);
    }
    raise(SIGINT);
    int child_ok = g_child_status == 7;
    sub("sigint_child_status_seen", child_ok);
    g_hit = 0;
    raise(SIGTERM);
    int latest_ok = g_hit == 2;
    sub("sigterm_latest_handler_runs", latest_ok);
    int ok = oldact_ok && quit_ran && latest_ok && resethand_ok && child_ok;
    printf("CASE %s ok=%d oldact_is_previous_handler=%d sigquit_handler_runs=%d resethand=%d sigint_child_status_seen=%d "
           "sigterm_latest_handler_runs=%d\n", g_case, ok, oldact_ok, quit_ran, resethand_ok, child_ok, latest_ok);
    return ok ? 0 : 1;
}

// 15. Return from main while a 2 s kernel is still running (the harness measures how long the process takes to end).
static int case_exit_pending()
{
    hipLaunchKernelGGL(k_busy, dim3(1), dim3(64), 0, 0, ticks(2.0));
    CHECK(hipGetLastError());
    printf("CASE %s ok=1 returned_with_kernel_pending=1\n", g_case);
    fflush(stdout);
    return 0;
}

// 16. Cooperative launches (grid-wide sync) twice, then a normal exit: the cooperative queue is created and torn down.
static int case_cooperative()
{
    int dev = 0, coop = 0, cus = 0;
    CHECK(hipDeviceGetAttribute(&coop, hipDeviceAttributeCooperativeLaunch, dev));
    CHECK(hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, dev));
    if(!coop)
    {
        printf("CASE %s ok=1 supported=0\n", g_case);
        return 0;
    }
    const int rounds = 16;
    unsigned* out;
    CHECK(hipMalloc(&out, rounds * sizeof(unsigned)));
    int bad = 0;
    for(int rep = 0; rep < 2; ++rep)
    {
        g_stage = "cooperative_launch";
        CHECK(hipMemset(out, 0, rounds * sizeof(unsigned)));
        void* args[] = {&out, (void*) &rounds};
        CHECK(hipLaunchCooperativeKernel((void*) k_coop, dim3(cus), dim3(64), args, 0, 0));
        CHECK(hipDeviceSynchronize());
        std::vector<unsigned> h(rounds);
        CHECK(hipMemcpy(h.data(), out, rounds * sizeof(unsigned), hipMemcpyDeviceToHost));
        for(unsigned x : h) bad += x != (unsigned) cus;
    }
    printf("CASE %s ok=%d supported=1 wrong_rounds=%d blocks=%d\n", g_case, bad == 0, bad, cus);
    return bad == 0 ? 0 : 1;
}

// 17. More streams than HIP's hardware queues (8 streams, GPU_MAX_HW_QUEUES 4): a 1 s kernel on one stream; short
// kernels on the other 7 should finish while it runs (HIP places streams on the least busy queue).
static int case_stream_pool()
{
    const int                ns = 8;
    std::vector<hipStream_t> s(ns);
    for(auto& x : s) CHECK(hipStreamCreateWithFlags(&x, hipStreamNonBlocking));
    for(auto& x : s) hipLaunchKernelGGL(k_busy, dim3(1), dim3(64), 0, x, ticks(0.0001));
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    g_stage = "long_and_short";
    double t0 = now_s();
    hipLaunchKernelGGL(k_busy, dim3(1), dim3(64), 0, s[0], ticks(1.0));
    int early = 0;
    std::vector<double> done(ns, 0);
    for(int i = 1; i < ns; ++i) hipLaunchKernelGGL(k_busy, dim3(1), dim3(64), 0, s[i], ticks(0.001));
    CHECK(hipGetLastError());
    for(int i = 1; i < ns; ++i)
    {
        CHECK(hipStreamSynchronize(s[i]));
        done[i] = now_s() - t0;
        early += done[i] < 0.5;
    }
    CHECK(hipStreamSynchronize(s[0]));
    printf("CASE %s ok=1 short_streams_done_early=%d/%d kfd_queues=%d\n", g_case, early, ns - 1, kfd_queues());
    return 0;
}

// 18. 256 MiB host -> device -> host round trip (many SDMA commands per copy) with every byte checked.
static int case_big_copy()
{
    const size_t n = (256u << 20) / sizeof(unsigned);
    unsigned *   d = nullptr, *h = nullptr, *back = nullptr;
    CHECK(hipMalloc(&d, n * sizeof(unsigned)));
    CHECK(hipHostMalloc(&h, n * sizeof(unsigned)));
    CHECK(hipHostMalloc(&back, n * sizeof(unsigned)));
    long bad = 0;
    double t0 = now_s();
    for(int r = 0; r < 3; ++r)
    {
        g_stage = "big_copy";
        for(size_t i = 0; i < n; ++i) h[i] = (unsigned) i * 2654435761u + r;
        CHECK(hipMemcpyAsync(d, h, n * sizeof(unsigned), hipMemcpyHostToDevice, 0));
        memset(back, 0, n * sizeof(unsigned));
        CHECK(hipMemcpyAsync(back, d, n * sizeof(unsigned), hipMemcpyDeviceToHost, 0));
        CHECK(hipStreamSynchronize(0));
        for(size_t i = 0; i < n; ++i) bad += back[i] != (unsigned) i * 2654435761u + r;
    }
    printf("CASE %s ok=%d wrong_words=%ld ms_per_round=%.1f\n", g_case, bad == 0, bad, 1e3 * (now_s() - t0) / 3);
    return bad == 0 ? 0 : 1;
}

// 19. fork() 40 times while another thread keeps launching bursts of kernels; each child calls _exit(0) at once, so a child that
// does not end is stuck inside fork() itself (fork handlers run in the child before it returns).
static int case_fork_many()
{
    unsigned* c;
    CHECK(hipMalloc(&c, sizeof(unsigned)));
    hipStream_t s;
    CHECK(hipStreamCreate(&s));
    std::atomic<bool> stop{false};
    std::atomic<int>  launcher_errors{0};
    std::thread       launcher([&] {
        while(!stop)  // bursts without a sync keep the profiler's record buffers and flush threads busy
        {
            for(int k = 0; k < 2000 && !stop; ++k) hipLaunchKernelGGL(k_count, dim3(1), dim3(64), 0, s, c);
            if(hipGetLastError() != hipSuccess) ++launcher_errors;
            if(hipStreamSynchronize(s) != hipSuccess) ++launcher_errors;
        }
    });
    int stuck = 0, n = 40;
    for(int i = 0; i < n; ++i)
    {
        g_stage = "fork_many";
        fflush(stdout);
        pid_t p = fork();
        if(p == 0) _exit(0);
        double t0   = now_s();
        int    st   = 0;
        bool   done = false;
        while(now_s() - t0 < 5.0)
        {
            if(waitpid(p, &st, WNOHANG) == p)
            {
                done = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        if(!done)
        {
            ++stuck;
            kill(p, SIGKILL);
            waitpid(p, &st, 0);
        }
    }
    stop = true;
    launcher.join();
    int le = launcher_errors.load();
    printf("CASE %s ok=%d stuck_children=%d/%d launcher_errors=%d\n", g_case, stuck == 0 && le == 0, stuck, n, le);
    return stuck == 0 && le == 0 ? 0 : 1;
}

static int run_case(int argc, char** argv);

int main(int argc, char** argv)
{
    static const char* cases[] = {"xstream_spin", "hostfunc_kernel", "hostfunc_copy", "stream_churn", "cumask",
                                  "event_chain", "copy_event", "blocking_sync", "ring_full", "threads", "module_unload",
                                  "fork_exit", "signals", "exit_pending", "cooperative", "stream_pool", "big_copy", "fork_many"};
    if(argc < 2 || !strcmp(argv[1], "list"))
    {
        for(const char* c : cases) printf("%s\n", c);
        return 0;
    }
    g_case = argv[1];
    if(strcmp(g_case, "blocking_sync"))  // device flags must be set before the first HIP call in that case
    {
        int khz = 0;
        CHECK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0));
        g_ticks_per_s = 1e3 * khz;
    }
    else
        g_ticks_per_s = 1e8;
    if(strcmp(g_case, "blocking_sync")) attach_gate();  // blocking_sync gates after its first HIP call
    watchdog(90.0);
    int rc = run_case(argc, argv);
    g_case_done = true;
    if(strcmp(g_case, "exit_pending")) detach_gate();  // exit_pending must exit with its kernel still running
    return rc;
}

static int run_case(int argc, char** argv)
{
    std::string c = g_case;
    if(c == "xstream_spin") return case_xstream_spin();
    if(c == "hostfunc_kernel") return case_hostfunc(false);
    if(c == "hostfunc_copy") return case_hostfunc(true);
    if(c == "stream_churn") return case_stream_churn();
    if(c == "cumask") return case_cumask();
    if(c == "event_chain") return case_event_chain();
    if(c == "copy_event") return case_copy_event();
    if(c == "blocking_sync") return case_blocking_sync();
    if(c == "ring_full") return case_ring_full();
    if(c == "threads") return case_threads();
    if(c == "module_unload") return case_module_unload(argc > 2 ? argv[2] : nullptr);
    if(c == "fork_exit") return case_fork_exit();
    if(c == "signals") return case_signals();
    if(c == "exit_pending") return case_exit_pending();
    if(c == "cooperative") return case_cooperative();
    if(c == "stream_pool") return case_stream_pool();
    if(c == "big_copy") return case_big_copy();
    if(c == "fork_many") return case_fork_many();
    printf("CASE %s ok=0 error=unknown_case\n", g_case);
    return 2;
}
