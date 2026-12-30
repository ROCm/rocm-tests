// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// One CPU thread per visible GPU, each with its own HIP stream on its GPU; all threads wait at a barrier, then each
// launches the same 18 dispatches of 6 kernels at the same time:
//   order: A B A V G1 A B G2 V A B O G1 A V B G2 O
//   A = alpha_kernel, V = alpha_kernel_v2, B = beta_kernel, G1/G2 = gamma_kernel<1>/<2>, O = omega_kernel
//   att_mgpu [blocks=2432] [iters=500] [sync=1] [gpu0_no_beta=0]
//   sync=1: hipStreamSynchronize after each launch; gpu0_no_beta=1: GPU 0 skips its 4 beta_kernel launches (14 dispatches)
#include <hip/hip_runtime.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#define BODY(SALT) float x = threadIdx.x * 1e-3f + blockIdx.x + SALT; for (int i = 0; i < iters; ++i) x = x * 1.0001f + 0.5f; if (x == -1.f) out[blockIdx.x] = x;
__global__ void alpha_kernel(float* out, int iters) { BODY(1) }
__global__ void alpha_kernel_v2(float* out, int iters) { BODY(2) }
__global__ void beta_kernel(float* out, int iters) { BODY(3) }
template <int N> __global__ void gamma_kernel(float* out, int iters) { BODY(10 + N) }
__global__ void omega_kernel(float* out, int iters) { BODY(5) }
static const char* kOrder[] = {"A", "B", "A", "V", "G1", "A", "B", "G2", "V", "A", "B", "O", "G1", "A", "V", "B", "G2", "O"};
#define CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { fprintf(stderr, "gpu %d: %s: %s\n", g, #x, hipGetErrorString(e)); exit(1); } } while (0)
int main(int argc, char** argv) {
  int blocks = argc > 1 ? atoi(argv[1]) : 2432, iters = argc > 2 ? atoi(argv[2]) : 500, sync = argc > 3 ? atoi(argv[3]) : 1, gpu0_no_beta = argc > 4 ? atoi(argv[4]) : 0;
  int ngpu = 0;
  if (hipGetDeviceCount(&ngpu) != hipSuccess || ngpu < 1) return 1;
  std::atomic<int> ready{0};
  std::vector<std::thread> th;
  for (int g = 0; g < ngpu; ++g)
    th.emplace_back([&, g] {
      CHECK(hipSetDevice(g));
      hipStream_t s; CHECK(hipStreamCreate(&s));
      float* out; CHECK(hipMalloc(&out, blocks * sizeof(float)));
      CHECK(hipDeviceSynchronize());
      ready.fetch_add(1);
      while (ready.load() < ngpu) {}
      dim3 gr(blocks), b(256);
      for (const char* t : kOrder) {
        if (g == 0 && gpu0_no_beta && !strcmp(t, "B")) continue;
        if (!strcmp(t, "A")) hipLaunchKernelGGL(alpha_kernel, gr, b, 0, s, out, iters);
        else if (!strcmp(t, "V")) hipLaunchKernelGGL(alpha_kernel_v2, gr, b, 0, s, out, iters);
        else if (!strcmp(t, "B")) hipLaunchKernelGGL(beta_kernel, gr, b, 0, s, out, iters);
        else if (!strcmp(t, "G1")) hipLaunchKernelGGL(gamma_kernel<1>, gr, b, 0, s, out, iters);
        else if (!strcmp(t, "G2")) hipLaunchKernelGGL(gamma_kernel<2>, gr, b, 0, s, out, iters);
        else hipLaunchKernelGGL(omega_kernel, gr, b, 0, s, out, iters);
        CHECK(hipGetLastError());
        if (sync) CHECK(hipStreamSynchronize(s));
      }
      CHECK(hipStreamSynchronize(s));
    });
  for (auto& t : th) t.join();
  printf("DONE gpus=%d dispatches_per_gpu=18 sync=%d gpu0_no_beta=%d\n", ngpu, sync, gpu0_no_beta);
  return 0;
}
