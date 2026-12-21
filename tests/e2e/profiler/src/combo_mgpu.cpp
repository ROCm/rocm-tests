// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Workload with known counts on every visible GPU, for rocprofv3 feature combinations.
//   combo_mgpu [blocks=2432] [iters=2000] [regions=0]
// One CPU thread and one HIP stream per visible HIP device, kept in step by a barrier. Each thread, inside one ROCTx
// range "combo_gpu<k>":
//   phase 1: one 1 MiB host-to-device copy, dispatches 1-6
//   phase 2: one host-to-device and one device-to-host copy, dispatches 7-12
//   phase 3: dispatches 13-18, one device-to-host copy
// The 18 dispatches run six kernels in the order A B A V G1 A | B G2 V A B O | G1 A V B G2 O (A alpha_kernel,
// V alpha_kernel_v2, B beta_kernel, G1/G2 gamma_kernel<1>/<2>, O omega_kernel); each fills the GPU (<blocks>
// workgroups of 256 threads = 4 waves each) and adds 1 per workgroup to a device counter, so the counter must end at
// 18 x blocks. Copies are checked byte for byte. With regions=1 the main thread calls roctxProfilerResume(0) between
// phases 1 and 2 and roctxProfilerPause(0) between phases 2 and 3, while the other threads wait.
// Prints one line per GPU and "DONE gpus=<n> ok=<0|1> regions=<0|1> roctx_errors=<n>"; ok=0 when any HIP call, launch,
// count, copy or roctxProfilerResume/Pause return value is wrong. A GPU whose set-up failed launches nothing.
#include <hip/hip_runtime.h>
#include <rocprofiler-sdk-roctx/roctx.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#define BODY(SALT)                                                                                 \
    float x = threadIdx.x * 1e-3f + blockIdx.x + SALT;                                             \
    for(int i = 0; i < iters; ++i) x = x * 1.0001f + 0.5f;                                         \
    if(x == -1.f) out[blockIdx.x] = x;                                                             \
    if(threadIdx.x == 0) atomicAdd(count, 1u);

__global__ void alpha_kernel(float* out, unsigned* count, int iters) { BODY(1) }
__global__ void alpha_kernel_v2(float* out, unsigned* count, int iters) { BODY(2) }
__global__ void beta_kernel(float* out, unsigned* count, int iters) { BODY(3) }
template <int N>
__global__ void gamma_kernel(float* out, unsigned* count, int iters) { BODY(10 + N) }
__global__ void omega_kernel(float* out, unsigned* count, int iters) { BODY(5) }

static const char* kOrder[3][6] = {{"A", "B", "A", "V", "G1", "A"},
                                   {"B", "G2", "V", "A", "B", "O"},
                                   {"G1", "A", "V", "B", "G2", "O"}};

struct Barrier
{
    explicit Barrier(int n)
    : n_(n)
    {}
    void wait()
    {
        int gen = gen_.load();
        if(++count_ == n_)
        {
            count_ = 0;
            ++gen_;
        }
        else
            while(gen_.load() == gen) std::this_thread::yield();
    }
    int              n_;
    std::atomic<int> count_{0}, gen_{0};
};

int main(int argc, char** argv)
{
    int blocks = argc > 1 ? atoi(argv[1]) : 2432, iters = argc > 2 ? atoi(argv[2]) : 2000;
    int regions = argc > 3 ? atoi(argv[3]) : 0, ngpu = 0;
    if(hipGetDeviceCount(&ngpu) != hipSuccess || ngpu < 1) return 1;
    const size_t     bytes = 1 << 20;
    Barrier          bar(ngpu);
    std::vector<int> ok(ngpu, 0);
    std::atomic<int> roctx_errors{0};
    std::vector<std::thread> th;
    for(int g = 0; g < ngpu; ++g)
        th.emplace_back([&, g] {
            bool good = hipSetDevice(g) == hipSuccess;
            char bdf[64] = {0};
            good = hipDeviceGetPCIBusId(bdf, sizeof(bdf), g) == hipSuccess && good;
            hipStream_t s     = nullptr;
            float*      out   = nullptr;
            unsigned*   count = nullptr;
            char*       dbuf  = nullptr;
            good = good && hipStreamCreate(&s) == hipSuccess && hipMalloc(&out, blocks * sizeof(float)) == hipSuccess &&
                   hipMalloc(&count, sizeof(unsigned)) == hipSuccess && hipMalloc(&dbuf, 2 * bytes) == hipSuccess &&
                   hipMemset(count, 0, sizeof(unsigned)) == hipSuccess && hipDeviceSynchronize() == hipSuccess;
            std::vector<char> h_in(2 * bytes), h_out(2 * bytes, 0);
            for(size_t i = 0; i < h_in.size(); ++i) h_in[i] = static_cast<char>((i * 7 + g) & 0xff);
            std::string range = "combo_gpu" + std::to_string(g);
            roctxRangePush(range.c_str());
            for(int phase = 0; phase < 3; ++phase)
            {
                if(phase == 0) good = good && hipMemcpyAsync(dbuf, h_in.data(), bytes, hipMemcpyHostToDevice, s) == hipSuccess;
                if(phase == 1)
                    good = good && hipMemcpyAsync(dbuf + bytes, h_in.data() + bytes, bytes, hipMemcpyHostToDevice, s) == hipSuccess &&
                           hipMemcpyAsync(h_out.data(), dbuf, bytes, hipMemcpyDeviceToHost, s) == hipSuccess;
                dim3 gr(blocks), b(256);
                for(const char* t : kOrder[phase])
                {
                    if(!good) break;
                    if(!strcmp(t, "A")) hipLaunchKernelGGL(alpha_kernel, gr, b, 0, s, out, count, iters);
                    else if(!strcmp(t, "V")) hipLaunchKernelGGL(alpha_kernel_v2, gr, b, 0, s, out, count, iters);
                    else if(!strcmp(t, "B")) hipLaunchKernelGGL(beta_kernel, gr, b, 0, s, out, count, iters);
                    else if(!strcmp(t, "G1")) hipLaunchKernelGGL(gamma_kernel<1>, gr, b, 0, s, out, count, iters);
                    else if(!strcmp(t, "G2")) hipLaunchKernelGGL(gamma_kernel<2>, gr, b, 0, s, out, count, iters);
                    else hipLaunchKernelGGL(omega_kernel, gr, b, 0, s, out, count, iters);
                    good = good && hipGetLastError() == hipSuccess && hipStreamSynchronize(s) == hipSuccess;
                }
                if(phase == 2)
                    good = good && hipMemcpyAsync(h_out.data() + bytes, dbuf + bytes, bytes, hipMemcpyDeviceToHost, s) == hipSuccess;
                good = good && hipStreamSynchronize(s) == hipSuccess;
                bar.wait();
                if(g == 0 && regions && phase == 0) roctx_errors += roctxProfilerResume(0) != 0;
                if(g == 0 && regions && phase == 1) roctx_errors += roctxProfilerPause(0) != 0;
                bar.wait();
            }
            roctxRangePop();
            unsigned c = 0;
            good = good && hipMemcpy(&c, count, sizeof(c), hipMemcpyDeviceToHost) == hipSuccess;
            bool copies = memcmp(h_in.data(), h_out.data(), h_out.size()) == 0;
            // released after every thread's last phase: no stream is created after one is destroyed
            if(s) good = hipStreamDestroy(s) == hipSuccess && good;
            for(void* p : {(void*) out, (void*) count, (void*) dbuf})
                if(p) good = hipFree(p) == hipSuccess && good;
            printf("GPU %d PCI %s workgroups_counted=%u expected=%u copies=%s\n", g, bdf, c, 18u * blocks,
                   copies ? "ok" : "WRONG");
            ok[g] = good && copies && c == 18u * blocks;
        });
    for(auto& t : th) t.join();
    int all = roctx_errors == 0;
    for(int v : ok) all &= v;
    printf("DONE gpus=%d ok=%d regions=%d roctx_errors=%d\n", ngpu, all, regions, roctx_errors.load());
    return all ? 0 : 1;
}
