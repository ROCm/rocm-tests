// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// What a HIP application sees with ROC_GLOBAL_CU_MASK: the result of each HIP call, the CU count HIP reports, and the
// compute units the application's kernel actually runs on.
//   cu_mask_check
// The kernel launches many one-wave blocks that each record the hardware ID of the compute unit they run on
// (HW_REG_HW_ID and HW_REG_XCC_ID on Instinct, HW_REG_HW_ID1 on Radeon, where the ID is a work-group processor of
// 2 CUs) and spin for 200 us, so that the dispatcher spreads them over every CU the queue may use.
// Exit 0 when every HIP call succeeded and the kernel wrote the right values, 1 otherwise.
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

static bool call(const char* what, hipError_t e, const char* detail = "") {
    if (e == hipSuccess) {
        printf("%-24s -> hipSuccess%s\n", what, detail);
        return true;
    }
    printf("%-24s -> %s (%s)\n", what, hipGetErrorName(e), hipGetErrorString(e));
    printf("RESULT: the application cannot use the GPU (first failing HIP call: %s)\n", what);
    return false;
}

// CUs the mask asks for, read as a plain hex number (bit n = CU n)
static int requested_cus(const char* m) {
    if (m[0] == '0' && (m[1] == 'x' || m[1] == 'X')) m += 2;
    int n = 0;
    for (; *m; ++m) {
        char c = *m;
        int v = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
        if (v < 0) return -1;
        n += __builtin_popcount(v);
    }
    return n;
}

constexpr unsigned kThreads = 64;  // one wave per block

__global__ void where_am_i(unsigned* id, unsigned* val, unsigned long long ticks) {
    unsigned hw = 0, xcc = 0, cu = 0, se = 0, sh = 0;
#if defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__)
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID1)" : "=s"(hw));
    cu = (hw >> 10) & 0xf;  // work-group processor
    sh = (hw >> 16) & 0x1;  // shader array
    se = (hw >> 18) & 0x7;
#else
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID)" : "=s"(hw));
    cu = (hw >> 8) & 0xf;
    sh = (hw >> 12) & 0x1;
    se = (hw >> 13) & 0x7;
#if defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__) || defined(__gfx950__)
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_XCC_ID)" : "=s"(xcc));
#endif
#endif
    if (threadIdx.x == 0) id[blockIdx.x] = ((xcc & 0xf) << 16) | (se << 8) | (sh << 4) | cu;
    val[blockIdx.x * kThreads + threadIdx.x] = blockIdx.x * kThreads + threadIdx.x;
    unsigned long long t0 = wall_clock64();
    while (wall_clock64() - t0 < ticks) {}
}

int main() {
    const char* mask = getenv("ROC_GLOBAL_CU_MASK");
    if (mask)
        printf("ROC_GLOBAL_CU_MASK=%s (asks for %d CU%s)\n", mask, requested_cus(mask), requested_cus(mask) == 1 ? "" : "s");
    else
        printf("ROC_GLOBAL_CU_MASK not set\n");

    int count = 0;
    char buf[160];
    hipError_t e = hipGetDeviceCount(&count);
    snprintf(buf, sizeof buf, ", %d device(s)", count);
    if (!call("hipGetDeviceCount", e, buf)) return 1;
    hipDeviceProp_t p{};
    e = hipGetDeviceProperties(&p, 0);
    snprintf(buf, sizeof buf, ": %s (%s), multiProcessorCount=%d", p.name, p.gcnArchName, p.multiProcessorCount);
    if (!call("hipGetDeviceProperties", e, buf)) return 1;
    const bool wgp = strncmp(p.gcnArchName, "gfx1", 4) == 0;

    int rate_khz = 0;
    if (!call("hipDeviceGetAttribute", hipDeviceGetAttribute(&rate_khz, hipDeviceAttributeWallClockRate, 0))) return 1;
    const unsigned blocks = 4864;  // 16 per CU on a 304-CU GPU
    unsigned *id = nullptr, *val = nullptr;
    if (!call("hipMalloc", hipMalloc(&id, blocks * sizeof(unsigned)))) return 1;
    if (!call("hipMalloc", hipMalloc(&val, blocks * kThreads * sizeof(unsigned)))) return 1;
    where_am_i<<<blocks, kThreads>>>(id, val, (unsigned long long)rate_khz / 5);  // 200 us
    if (!call("kernel launch", hipGetLastError())) return 1;
    if (!call("hipDeviceSynchronize", hipDeviceSynchronize())) return 1;
    std::vector<unsigned> hid(blocks), hval(blocks * kThreads);
    if (!call("hipMemcpy", hipMemcpy(hid.data(), id, blocks * sizeof(unsigned), hipMemcpyDeviceToHost))) return 1;
    if (!call("hipMemcpy", hipMemcpy(hval.data(), val, hval.size() * sizeof(unsigned), hipMemcpyDeviceToHost))) return 1;
    unsigned bad = 0;
    for (unsigned i = 0; i < hval.size(); ++i) bad += hval[i] != i;

    std::set<unsigned> units(hid.begin(), hid.end());
    std::map<unsigned, int> per_xcc;
    for (unsigned u : units) per_xcc[u >> 16]++;
    std::string xs;
    for (auto& [x, n] : per_xcc) xs += " " + std::to_string(n);
    const int used = wgp ? 2 * (int)units.size() : (int)units.size();
    if (wgp)
        printf("kernel: %u waves ran on %zu work-group processors = %d CUs; results %s\n", blocks, units.size(), used,
               bad ? "WRONG" : "correct");
    else
        printf("kernel: %u waves ran on %d distinct CUs (per XCC:%s); results %s\n", blocks, used, xs.c_str(),
               bad ? "WRONG" : "correct");
    std::string asks = mask ? ", the mask asks for " + std::to_string(requested_cus(mask)) +
                                  (wgp ? " (HIP gives each bit a pair of CUs on this GPU)" : "")
                            : "";
    printf("RESULT: HIP reports multiProcessorCount=%d%s; the kernel ran on %d CUs%s\n", p.multiProcessorCount,
           wgp ? " (work-group processors)" : "", used, asks.c_str());
    return bad ? 1 : 0;
}
