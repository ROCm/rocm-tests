// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Six kernels in a fixed order of 18 dispatches on one stream, one launch at a time:
//   A = alpha_kernel, V = alpha_kernel_v2, B = beta_kernel, G1/G2 = gamma_kernel<1>/<2>, O = omega_kernel
//   order: A B A V G1 A B G2 V A B O G1 A V B G2 O
// Each dispatch fills the GPU (<blocks> workgroups of 256 threads) so every traced dispatch has data on every SE.
//   att_dev [blocks=2432] [iters=2000] [sync=1] [device=0]  (sync=0: launch all 18, synchronize once at the end)
// device: the HIP device the 18 dispatches run on (hipSetDevice); its PCI bus ID is printed first.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#define BODY(SALT) float x = threadIdx.x * 1e-3f + blockIdx.x + SALT; for (int i = 0; i < iters; ++i) x = x * 1.0001f + 0.5f; if (x == -1.f) out[blockIdx.x] = x;
__global__ void alpha_kernel(float* out, int iters) { BODY(1) }
__global__ void alpha_kernel_v2(float* out, int iters) { BODY(2) }
__global__ void beta_kernel(float* out, int iters) { BODY(3) }
template <int N> __global__ void gamma_kernel(float* out, int iters) { BODY(10 + N) }
__global__ void omega_kernel(float* out, int iters) { BODY(5) }
int main(int argc, char** argv) {
  int blocks = argc > 1 ? atoi(argv[1]) : 2432, iters = argc > 2 ? atoi(argv[2]) : 2000, sync = argc > 3 ? atoi(argv[3]) : 1;
  int dev = argc > 4 ? atoi(argv[4]) : 0, ndev = 0;
  char bdf[64] = {0};
  if (hipGetDeviceCount(&ndev) != hipSuccess || dev >= ndev || hipSetDevice(dev) != hipSuccess) { printf("no HIP device %d (count %d)\n", dev, ndev); return 1; }
  if (hipDeviceGetPCIBusId(bdf, sizeof(bdf), dev) != hipSuccess) { printf("no PCI bus id for HIP device %d\n", dev); return 1; }
  printf("running on HIP device %d of %d: PCI %s\n", dev, ndev, bdf);
  float* out = nullptr;
  if (hipMalloc(&out, blocks * sizeof(float)) != hipSuccess) return 1;
  const char* order = "A B A V G1 A B G2 V A B O G1 A V B G2 O";
  int n = 0; char tok[4]; const char* p = order; int len;
  while (sscanf(p, "%3s%n", tok, &len) == 1) {
    p += len; ++n;
    dim3 g(blocks), b(256);
    if (!strcmp(tok, "A")) hipLaunchKernelGGL(alpha_kernel, g, b, 0, 0, out, iters);
    else if (!strcmp(tok, "V")) hipLaunchKernelGGL(alpha_kernel_v2, g, b, 0, 0, out, iters);
    else if (!strcmp(tok, "B")) hipLaunchKernelGGL(beta_kernel, g, b, 0, 0, out, iters);
    else if (!strcmp(tok, "G1")) hipLaunchKernelGGL(gamma_kernel<1>, g, b, 0, 0, out, iters);
    else if (!strcmp(tok, "G2")) hipLaunchKernelGGL(gamma_kernel<2>, g, b, 0, 0, out, iters);
    else if (!strcmp(tok, "O")) hipLaunchKernelGGL(omega_kernel, g, b, 0, 0, out, iters);
    hipError_t le = hipGetLastError();
    if (le != hipSuccess) { printf("launch %d failed: %s\n", n, hipGetErrorName(le)); return 1; }
    if (sync && hipDeviceSynchronize() != hipSuccess) { printf("launch %d failed\n", n); return 1; }
  }
  if (hipDeviceSynchronize() != hipSuccess) { printf("final sync failed\n"); return 1; }
  printf("DONE dispatches=%d sync=%d device=%d order=%s\n", n, sync, dev, order);
  return 0;
}
