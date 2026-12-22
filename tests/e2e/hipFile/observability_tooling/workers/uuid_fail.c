// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// LD_PRELOAD shim: make hipDeviceGetUuid fail for chosen devices, so a GPU that cannot report a
// UUID can be emulated. libhipfile calls hipDeviceGetUuid through the PLT, so this definition
// wins for it; a caller that looks the symbol up in libamdhip64 directly still gets the real one.
//
//   HF_UUID_FAIL=all   every device fails
//   HF_UUID_FAIL=N     only device N fails
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char bytes[16];
} hipUUID;
typedef int (*get_uuid_fn)(hipUUID*, int);

enum { hipErrorNotSupported = 801 };

int hipDeviceGetUuid(hipUUID* uuid, int device) {
    const char* fail = getenv("HF_UUID_FAIL");
    if (fail) {
        if (!strcmp(fail, "all"))
            return hipErrorNotSupported;
        char* end = NULL;
        long target = strtol(fail, &end, 10);
        if (end != fail && *end == '\0' && target == device)
            return hipErrorNotSupported;
    }
    static get_uuid_fn real;
    if (!real)
        real = (get_uuid_fn)dlvsym(RTLD_NEXT, "hipDeviceGetUuid", "hip_5.1");
    if (!real)
        real = (get_uuid_fn)dlsym(RTLD_NEXT, "hipDeviceGetUuid");
    return real ? real(uuid, device) : hipErrorNotSupported;
}
