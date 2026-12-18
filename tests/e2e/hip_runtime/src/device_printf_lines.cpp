// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// A kernel prints strings of length 0 to 17 with device printf; the host then
// writes the file named by argv[1] (if given) to show that it finished.
#include <hip/hip_runtime.h>

#include <cstdio>

#define P(n, s) printf("[%d:%s]\n", n, s)

__global__ void say() {
  P(0, ""); P(1, "a"); P(2, "ab"); P(3, "abc"); P(4, "abcd"); P(5, "abcde"); P(6, "abcdef"); P(7, "abcdefg");
  P(8, "abcdefgh"); P(9, "abcdefghi"); P(11, "abcdefghijk"); P(12, "abcdefghijkl"); P(13, "abcdefghijklm");
  P(16, "abcdefghijklmnop"); P(17, "abcdefghijklmnopq");
  printf("<%s|%s|%s>\n", "wxyz", "12345678", "q");
  printf("<%s %d %s>\n", "abcd", 42, "efgh");
  printf("done\n");
}

int main(int argc, char** argv) {
  hipLaunchKernelGGL(say, dim3(1), dim3(1), 0, 0);
  hipError_t status = hipDeviceSynchronize();
  std::fflush(stdout);
  if (argc > 1) {
    if (FILE* f = std::fopen(argv[1], "w")) { std::fprintf(f, "finished status=%d\n", status); std::fclose(f); }
  }
  return status == hipSuccess ? 0 : 1;
}
