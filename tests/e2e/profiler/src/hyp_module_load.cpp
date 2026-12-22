// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Does per-module load time grow with the number of modules already loaded when the SDK
// tracks code objects?
//   hyp_module_load <hsaco> <count> -> "LOAD i=<i> us=<us>" every 100 loads, then "LOAD total_s=<s>"
// Every module stays loaded until the timing loop ends (the question is the cost with many modules loaded); then all
// are unloaded ("UNLOAD modules=<n> failed=<k>", exit 1 when one fails).
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 3) { std::printf("usage: %s <hsaco> <count>\n", argv[0]); return 2; }
  std::ifstream f(argv[1], std::ios::binary);
  std::vector<char> img((std::istreambuf_iterator<char>(f)), {});
  if (img.empty()) { std::printf("cannot read %s\n", argv[1]); return 1; }
  int m = std::atoi(argv[2]);
  if (hipFree(nullptr) != hipSuccess) { std::printf("HIP init failed\n"); return 1; }
  std::vector<hipModule_t> mods;
  mods.reserve(m > 0 ? m : 0);
  auto t_all = std::chrono::steady_clock::now();
  for (int i = 0; i < m; ++i) {
    auto t = std::chrono::steady_clock::now();
    hipModule_t mod;
    if (hipModuleLoadData(&mod, img.data()) != hipSuccess) { std::printf("load failed at %d\n", i); return 1; }
    mods.push_back(mod);
    if (i % 100 == 0)
      std::printf("LOAD i=%d us=%.1f\n", i,
                  std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count());
  }
  std::printf("LOAD total_s=%.3f\n",
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count());
  int failed = 0;
  for (auto mod : mods) failed += hipModuleUnload(mod) != hipSuccess;
  std::printf("UNLOAD modules=%zu failed=%d\n", mods.size(), failed);
  return failed ? 1 : 0;
}
