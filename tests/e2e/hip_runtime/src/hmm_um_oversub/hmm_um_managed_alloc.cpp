// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// PyTorch pluggable allocator that returns hipMallocManaged
// memory, so framework_smoke tensors can exceed VRAM through HMM.
//
// HIP is resolved from the runtime PyTorch already loaded. Linking a second
// copy of libamdhip64 into the same process is not safe.

#include <dlfcn.h>
#include <sys/types.h>

#include <cstddef>

namespace {

using MallocManagedFn = int (*)(void**, size_t, unsigned);
using FreeFn = int (*)(void*);
using SetDeviceFn = int (*)(int);

constexpr unsigned kHipMemAttachGlobal = 0x1;

void* hip_symbol(const char* name) {
  if (void* s = dlsym(RTLD_DEFAULT, name))
    return s;
  const char* libs[] = {"libamdhip64.so", "libamdhip64.so.7",
                        "libamdhip64.so.6"};
  for (const char* lib : libs) {
    if (void* h = dlopen(lib, RTLD_NOW | RTLD_NOLOAD)) {
      if (void* s = dlsym(h, name))
        return s;
    }
  }
  return nullptr;
}

struct HipFns {
  MallocManagedFn malloc_managed = nullptr;
  FreeFn free = nullptr;
  SetDeviceFn set_device = nullptr;
};

// Cached only once every symbol resolved; a lookup before PyTorch loaded HIP
// must be retried later.
const HipFns* hip_fns() {
  static HipFns fns;
  static bool ready = false;
  if (!ready) {
    fns.malloc_managed =
        reinterpret_cast<MallocManagedFn>(hip_symbol("hipMallocManaged"));
    fns.free = reinterpret_cast<FreeFn>(hip_symbol("hipFree"));
    fns.set_device = reinterpret_cast<SetDeviceFn>(hip_symbol("hipSetDevice"));
    ready = fns.malloc_managed && fns.free && fns.set_device;
  }
  return ready ? &fns : nullptr;
}

}  // namespace

extern "C" int hmm_um_managed_ready() { return hip_fns() ? 1 : 0; }

extern "C" void* hmm_um_managed_malloc(ssize_t size, int device,
                                       void* /*stream*/) {
  const HipFns* fns = hip_fns();
  if (!fns || size <= 0)
    return nullptr;
  if (fns->set_device(device) != 0)
    return nullptr;
  void* p = nullptr;
  if (fns->malloc_managed(&p, static_cast<size_t>(size), kHipMemAttachGlobal) !=
      0)
    return nullptr;
  return p;
}

extern "C" void hmm_um_managed_free(void* ptr, ssize_t /*size*/,
                                    int /*device*/, void* /*stream*/) {
  const HipFns* fns = hip_fns();
  if (fns && ptr)
    (void)fns->free(ptr);
}
