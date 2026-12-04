// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// LD_PRELOAD fault injector for the hipFile fastpath.
//
// libhipfile resolves hipAmdFileRead/hipAmdFileWrite once through
// hipGetProcAddress and enables the fastpath only when both resolve. This shim
// exports an unversioned hipGetProcAddress (which satisfies libhipfile's
// hipGetProcAddress@hip_6.1 reference), forwards to the real runtime, and hands
// back wrappers that inject failures according to HF_FAULT_* variables:
//
//   HF_FAULT_OP     read | write | both (default both)
//   HF_FAULT_MODE   status   - return hipSuccess with status = -HF_FAULT_ERRNO
//                   hiperror - return HF_FAULT_HIPERR (default 999) with status 0
//                   short    - forward with size / 2 (rounded down to 4 KiB)
//                   delay    - sleep HF_FAULT_DELAY_US, then forward
//                   nosym    - report the AIS entry points as missing
//                   off      - forward everything (call counting only)
//   HF_FAULT_ERRNO  errno for mode=status (default 5 = EIO)
//   HF_FAULT_SKIP   calls passed through before injection starts (default 0)
//   HF_FAULT_COUNT  calls to inject, -1 = unlimited (default -1)
//   HF_FAULT_EVERY  inject on every Nth eligible call (default 1)
//   HF_FAULT_LOG    file that receives one JSON summary line at exit

#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef int hipError_t;

typedef struct {
    union {
        void* handle;
        int fd;
        uint8_t pad[8];
    };
} hipAmdFileHandle_t;

typedef hipError_t (*gpa_fn)(const char*, void**, int, uint64_t, int*);
typedef hipError_t (*io_fn)(hipAmdFileHandle_t, void*, uint64_t, int64_t, uint64_t*, int32_t*);

enum { kRead = 0, kWrite = 1 };
enum { kStatus, kHipError, kShort, kDelay, kNoSym, kOff };

static io_fn g_real[2];
static atomic_long g_calls[2];
static atomic_long g_injected[2];
static atomic_long g_eligible;

static int g_mode = kOff;
static int g_ops = 3;
static int g_errno = 5;
static int g_hiperr = 999;
static long g_skip;
static long g_count = -1;
static long g_every = 1;
static long g_delay_us;

static long env_long(const char* name, long def) {
    const char* v = getenv(name);
    return (v && *v) ? strtol(v, NULL, 0) : def;
}

__attribute__((constructor)) static void hf_fault_init(void) {
    const char* mode = getenv("HF_FAULT_MODE");
    const char* op = getenv("HF_FAULT_OP");
    if (mode) {
        if (!strcmp(mode, "status"))
            g_mode = kStatus;
        else if (!strcmp(mode, "hiperror"))
            g_mode = kHipError;
        else if (!strcmp(mode, "short"))
            g_mode = kShort;
        else if (!strcmp(mode, "delay"))
            g_mode = kDelay;
        else if (!strcmp(mode, "nosym"))
            g_mode = kNoSym;
    }
    if (op && !strcmp(op, "read"))
        g_ops = 1;
    else if (op && !strcmp(op, "write"))
        g_ops = 2;
    g_errno = (int)env_long("HF_FAULT_ERRNO", 5);
    g_hiperr = (int)env_long("HF_FAULT_HIPERR", 999);
    g_skip = env_long("HF_FAULT_SKIP", 0);
    g_count = env_long("HF_FAULT_COUNT", -1);
    g_every = env_long("HF_FAULT_EVERY", 1);
    g_delay_us = env_long("HF_FAULT_DELAY_US", 0);
    if (g_every < 1)
        g_every = 1;
}

__attribute__((destructor)) static void hf_fault_fini(void) {
    const char* path = getenv("HF_FAULT_LOG");
    FILE* f;
    if (!path || !*path)
        return;
    f = fopen(path, "a");
    if (!f)
        return;
    fprintf(f,
            "{\"pid\": %d, \"mode\": \"%s\", \"errno\": %d, \"read_calls\": %ld, "
            "\"write_calls\": %ld, \"read_injected\": %ld, \"write_injected\": %ld}\n",
            (int)getpid(), getenv("HF_FAULT_MODE") ? getenv("HF_FAULT_MODE") : "off", g_errno,
            atomic_load(&g_calls[kRead]), atomic_load(&g_calls[kWrite]),
            atomic_load(&g_injected[kRead]), atomic_load(&g_injected[kWrite]));
    fclose(f);
}

static int should_inject(int which) {
    long n;
    if (g_mode == kOff || !(g_ops & (1 << which)))
        return 0;
    n = atomic_fetch_add(&g_eligible, 1);
    if (n < g_skip)
        return 0;
    n -= g_skip;
    if (n % g_every)
        return 0;
    if (g_count >= 0 && n / g_every >= g_count)
        return 0;
    return 1;
}

static hipError_t wrap(int which, hipAmdFileHandle_t h, void* ptr, uint64_t size, int64_t off,
                       uint64_t* copied, int32_t* status) {
    atomic_fetch_add(&g_calls[which], 1);
    if (should_inject(which)) {
        atomic_fetch_add(&g_injected[which], 1);
        switch (g_mode) {
            case kStatus:
                if (copied)
                    *copied = 0;
                if (status)
                    *status = -g_errno;
                return 0;
            case kHipError:
                if (copied)
                    *copied = 0;
                if (status)
                    *status = 0;
                return g_hiperr;
            case kShort:
                if (size > 4096)
                    size = (size / 2) & ~(uint64_t)4095;
                break;
            case kDelay: {
                struct timespec ts = {g_delay_us / 1000000, (g_delay_us % 1000000) * 1000};
                nanosleep(&ts, NULL);
                break;
            }
            default:
                break;
        }
    }
    return g_real[which](h, ptr, size, off, copied, status);
}

static hipError_t fake_read(hipAmdFileHandle_t h, void* ptr, uint64_t size, int64_t off,
                            uint64_t* copied, int32_t* status) {
    return wrap(kRead, h, ptr, size, off, copied, status);
}

static hipError_t fake_write(hipAmdFileHandle_t h, void* ptr, uint64_t size, int64_t off,
                             uint64_t* copied, int32_t* status) {
    return wrap(kWrite, h, ptr, size, off, copied, status);
}

static gpa_fn real_gpa(void) {
    static gpa_fn fn;
    if (!fn) {
        fn = (gpa_fn)dlvsym(RTLD_NEXT, "hipGetProcAddress", "hip_6.1");
        if (!fn)
            fn = (gpa_fn)dlsym(RTLD_NEXT, "hipGetProcAddress");
    }
    return fn;
}

hipError_t hipGetProcAddress(const char* symbol, void** pfn, int version, uint64_t flags,
                             int* symbol_status) {
    gpa_fn real = real_gpa();
    hipError_t rc;
    int which = -1;
    if (!real)
        return 500; /* hipErrorNotFound */
    rc = real(symbol, pfn, version, flags, symbol_status);
    if (symbol && !strcmp(symbol, "hipAmdFileRead"))
        which = kRead;
    else if (symbol && !strcmp(symbol, "hipAmdFileWrite"))
        which = kWrite;
    if (which < 0 || rc != 0 || !pfn || !*pfn)
        return rc;
    if (g_mode == kNoSym) {
        *pfn = NULL;
        if (symbol_status)
            *symbol_status = 1; /* HIP_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND */
        return 500;
    }
    g_real[which] = (io_fn)*pfn;
    *pfn = which == kRead ? (void*)fake_read : (void*)fake_write;
    return rc;
}
