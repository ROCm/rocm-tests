// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// ncclAllReduce (sum of floats) across every visible GPU for argv[1] rounds
// (default 40), checking the result on each GPU. Exit 0 when every call
// succeeded and every value matched.
#include <hip/hip_runtime.h>
#include <rccl/rccl.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
  const int rounds = argc > 1 ? std::atoi(argv[1]) : 40;
  int nd = 0;
  if (hipGetDeviceCount(&nd) != hipSuccess || nd < 2) { std::printf("FAIL: need at least 2 GPUs, have %d\n", nd); return 2; }
  const size_t n = 4u << 20;
  std::vector<ncclComm_t> comms(nd);
  std::vector<int> devs(nd);
  for (int d = 0; d < nd; ++d) devs[d] = d;
  ncclResult_t nr = ncclCommInitAll(comms.data(), nd, devs.data());
  if (nr != ncclSuccess) { std::printf("FAIL: ncclCommInitAll -> %s\n", ncclGetErrorString(nr)); return 2; }
  std::vector<float*> send(nd), recv(nd);
  std::vector<hipStream_t> streams(nd);
  std::vector<float> host(n), out(n);
  for (int d = 0; d < nd; ++d) {
    hipSetDevice(d);
    if (hipMalloc(&send[d], n * sizeof(float)) != hipSuccess || hipMalloc(&recv[d], n * sizeof(float)) != hipSuccess ||
        hipStreamCreate(&streams[d]) != hipSuccess) { std::printf("FAIL: setup on GPU %d\n", d); return 2; }
  }
  long checks = 0, wrong = 0, api_errors = 0;
  for (int r = 0; r < rounds; ++r) {
    float want = 0;
    for (int d = 0; d < nd; ++d) {
      const float v = static_cast<float>((d + 1) * (r + 1));
      want += v;
      for (auto& x : host) x = v;
      hipSetDevice(d);
      if (hipMemcpy(send[d], host.data(), n * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) ++api_errors;
    }
    ncclGroupStart();
    for (int d = 0; d < nd; ++d) {
      if (ncclAllReduce(send[d], recv[d], n, ncclFloat, ncclSum, comms[d], streams[d]) != ncclSuccess) ++api_errors;
    }
    if (ncclGroupEnd() != ncclSuccess) ++api_errors;
    for (int d = 0; d < nd; ++d) {
      hipSetDevice(d);
      hipError_t e = hipStreamSynchronize(streams[d]);
      if (e == hipSuccess) e = hipMemcpy(out.data(), recv[d], n * sizeof(float), hipMemcpyDeviceToHost);
      ++checks;
      if (e != hipSuccess) { ++api_errors; continue; }
      for (size_t k = 0; k < n; ++k) {
        if (out[k] != want) { ++wrong; break; }
      }
    }
  }
  std::printf("gpus=%d checks=%ld wrong=%ld api_errors=%ld\n", nd, checks, wrong, api_errors);
  std::printf("%s\n", (wrong || api_errors) ? "MISMATCH" : "PASS");
  std::fflush(stdout);
  return (wrong || api_errors) ? 1 : 0;
}
