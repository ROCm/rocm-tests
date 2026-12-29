// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// hf_bench: native load generator for the hipFile system tests.
//
//   hf_bench io       --path F --size N --threads T --seconds S [--warmup S]
//                     [--engine hipfile|pread|bounce] [--op read|write] [--pattern rand|seq]
//                     [--handles shared|thread] [--register 0|1] [--host-mem pinned|pageable]
//                     [--span N --offset N] [--lat-cap N] [--barrier FILE --parties P]
//   hf_bench idle     [--size N --threads T --driver 0|1]
//   hf_bench refcount --path F --size N [--threads T --iterations K --trials R --closers C
//                     --refs N]
// Every mode also takes --device D.
//
// io: T threads issue requests of N bytes for S seconds (after --warmup), through hipFile
//     (--engine hipfile), plain O_DIRECT pread/pwrite into host memory (--engine pread), or
//     O_DIRECT pread/pwrite through a host buffer plus a copy to or from the GPU on the thread's
//     own stream (--engine bounce, --host-mem pinned|pageable), as an application without
//     hipFile does. Reports the process CPU time (user, system) of the measured window.
// idle: the io mode's HIP work without the I/O (T device buffers of N bytes, allocated and
//     cleared), optionally with hipFileDriverOpen, then reports memory use: the baseline for
//     the io mode's footprint.
// refcount: hipFileDriverOpen/Close from T threads while the main thread keeps reading through
//     its own reference, then races C threads closing (or opening) the driver at the same moment.
//
// Prints one JSON object on stdout. Exit status 0 when the run completed (I/O errors are counted
// in the result), 2 when it could not complete: a usage or setup error, a failed HIP call, a
// thread or memory allocation failure, or a refcount step that does not finish.

#define _GNU_SOURCE
#define __HIP_PLATFORM_AMD__ 1
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <hip/hip_runtime_api.h>
#include <hipfile.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    const char *mode, *engine, *path, *op, *pattern, *handles, *barrier, *host_mem;
    size_t size;
    long threads, parties, iterations, trials, closers, refs, lat_cap;
    double seconds, warmup;
    uint64_t span, offset;
    int device, reg, driver;
} opts_t;

static opts_t O = {
    .engine = "hipfile",
    .op = "read",
    .pattern = "rand",
    .handles = "shared",
    .host_mem = "pinned",
    .size = 4096,
    .threads = 1,
    .parties = 0,
    .iterations = 1000,
    .trials = 200,
    .closers = 8,
    .refs = 1,
    .lat_cap = 1 << 20,
    .seconds = 5,
    .warmup = 0.5,
    .device = 0,
    .reg = 1,
    .driver = 1,
};

static void die(const char* fmt, ...) __attribute__((format(printf, 1, 2), noreturn));

static void die(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fputs("hf_bench: ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    // Worker threads can call die(): exit() is not thread-safe and would run the HIP and hipFile
    // destructors while other threads are still inside those libraries.
    _exit(2);
}

static void* xcalloc(size_t n, size_t size) {
    void* p = calloc(n ? n : 1, size);
    if (!p)
        die("out of memory (%zu x %zu bytes)", n, size);
    return p;
}

static void start_thread(pthread_t* tid, void* (*fn)(void*), void* arg) {
    int rc = pthread_create(tid, NULL, fn, arg);
    if (rc)
        die("pthread_create: %s", strerror(rc));
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void sleep_s(double s) {
    struct timespec ts = {(time_t)s, (long)((s - (double)(time_t)s) * 1e9)};
    while (nanosleep(&ts, &ts) && errno == EINTR) {
    }
}

static uint64_t parse_size(const char* s) {
    char* end;
    double v = strtod(s, &end), unit = 1;
    if (end == s || !(v >= 0))
        die("bad size '%s'", s);
    switch (*end) {
        case 'k':
        case 'K':
            unit = 1024.0;
            end++;
            break;
        case 'm':
        case 'M':
            unit = 1024.0 * 1024;
            end++;
            break;
        case 'g':
        case 'G':
            unit = 1024.0 * 1024 * 1024;
            end++;
            break;
    }
    if (*end)
        die("bad size '%s'", s);
    return (uint64_t)(v * unit);
}

static long parse_long(const char* k, const char* s) {
    char* end;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno || end == s || *end)
        die("bad value '%s' for --%s", s, k);
    return v;
}

static double parse_double(const char* k, const char* s) {
    char* end;
    errno = 0;
    double v = strtod(s, &end);
    if (errno || end == s || *end || !(v >= 0))
        die("bad value '%s' for --%s", s, k);
    return v;
}

static void parse(int argc, char** argv) {
    if (argc < 2)
        die("usage: hf_bench io|idle|refcount [--option value ...]");
    O.mode = argv[1];
    for (int i = 2; i < argc; i += 2) {
        const char *k = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!v || strncmp(k, "--", 2))
            die("bad argument '%s'", k);
        k += 2;
        if (!strcmp(k, "engine"))
            O.engine = v;
        else if (!strcmp(k, "path"))
            O.path = v;
        else if (!strcmp(k, "op"))
            O.op = v;
        else if (!strcmp(k, "pattern"))
            O.pattern = v;
        else if (!strcmp(k, "handles"))
            O.handles = v;
        else if (!strcmp(k, "barrier"))
            O.barrier = v;
        else if (!strcmp(k, "host-mem"))
            O.host_mem = v;
        else if (!strcmp(k, "size"))
            O.size = parse_size(v);
        else if (!strcmp(k, "span"))
            O.span = parse_size(v);
        else if (!strcmp(k, "offset"))
            O.offset = parse_size(v);
        else if (!strcmp(k, "threads"))
            O.threads = parse_long(k, v);
        else if (!strcmp(k, "parties"))
            O.parties = parse_long(k, v);
        else if (!strcmp(k, "iterations"))
            O.iterations = parse_long(k, v);
        else if (!strcmp(k, "trials"))
            O.trials = parse_long(k, v);
        else if (!strcmp(k, "closers"))
            O.closers = parse_long(k, v);
        else if (!strcmp(k, "refs"))
            O.refs = parse_long(k, v);
        else if (!strcmp(k, "lat-cap"))
            O.lat_cap = parse_long(k, v);
        else if (!strcmp(k, "seconds"))
            O.seconds = parse_double(k, v);
        else if (!strcmp(k, "warmup"))
            O.warmup = parse_double(k, v);
        else if (!strcmp(k, "device"))
            O.device = (int)parse_long(k, v);
        else if (!strcmp(k, "register"))
            O.reg = (int)parse_long(k, v);
        else if (!strcmp(k, "driver"))
            O.driver = (int)parse_long(k, v);
        else
            die("unknown option --%s", k);
    }
    if (O.threads < 1 || O.size == 0)
        die("--threads and --size must be positive");
    if (O.closers < 1 || O.lat_cap < 1 || O.iterations < 0 || O.trials < 0 || O.refs < 0)
        die("--closers and --lat-cap must be positive, --iterations, --trials and --refs not "
            "negative");
    if (strcmp(O.op, "read") && strcmp(O.op, "write"))
        die("--op must be read or write");
    if (strcmp(O.pattern, "rand") && strcmp(O.pattern, "seq"))
        die("--pattern must be rand or seq");
    if (strcmp(O.handles, "shared") && strcmp(O.handles, "thread"))
        die("--handles must be shared or thread");
}

#define HIPCHECK(call)                                                        \
    do {                                                                      \
        hipError_t e_ = (call);                                               \
        if (e_ != hipSuccess)                                                 \
            die("%s failed: %d (%s)", #call, (int)e_, hipGetErrorString(e_)); \
    } while (0)

#define HFCHECK(call)                                                                              \
    do {                                                                                           \
        hipFileError_t e_ = (call);                                                                \
        if (e_.err != hipFileSuccess)                                                              \
            die("%s failed: hipFile err %d, hip err %d", #call, (int)e_.err, (int)e_.hip_drv_err); \
    } while (0)

// ------------------------------------------------------------------ process resource usage

static long status_kib(const char* path, const char* field) {
    FILE* f = fopen(path, "r");
    char line[256];
    size_t n = strlen(field);
    long v = -1;
    if (!f)
        return -1;
    while (fgets(line, sizeof line, f))
        if (!strncmp(line, field, n) && line[n] == ':') {
            v = atol(line + n + 1);
            break;
        }
    fclose(f);
    return v;
}

static long long process_vram(void) {
    char dir[64], path[512];
    long long total = -1;
    snprintf(dir, sizeof dir, "/sys/class/kfd/kfd/proc/%d", (int)getpid());
    DIR* d = opendir(dir);
    if (!d)
        return -1;
    for (struct dirent* e; (e = readdir(d));) {
        if (strncmp(e->d_name, "vram_", 5))
            continue;
        snprintf(path, sizeof path, "%s/%s", dir, e->d_name);
        FILE* f = fopen(path, "r");
        long long v;
        if (f && fscanf(f, "%lld", &v) == 1)
            total = (total < 0 ? 0 : total) + v;
        if (f)
            fclose(f);
    }
    closedir(d);
    return total;
}

static int open_fds(void) {
    int n = 0;
    DIR* d = opendir("/proc/self/fd");
    if (!d)
        return -1;
    for (struct dirent* e; (e = readdir(d));)
        n += e->d_name[0] != '.';
    closedir(d);
    return n - 1;
}

static void print_memory(const char* key) {
    static const char* st[] = {"VmRSS", "VmHWM", "RssAnon", "RssFile", "RssShmem", "Threads"};
    static const char* sm[] = {"Pss", "Pss_Anon", "Pss_File", "Pss_Shmem"};
    printf("\"%s\": {", key);
    for (size_t i = 0; i < sizeof st / sizeof *st; i++)
        printf("\"%s\": %ld, ", st[i], status_kib("/proc/self/status", st[i]));
    for (size_t i = 0; i < sizeof sm / sizeof *sm; i++)
        printf("\"%s\": %ld, ", sm[i], status_kib("/proc/self/smaps_rollup", sm[i]));
    printf("\"vram_bytes\": %lld, \"fds\": %d}", process_vram(), open_fds());
}

static void print_stats(void) {
    hipFileStatsLevel3_t st;
    uint64_t fr = 0, pr = 0, er = 0, fw = 0, pw = 0, ew = 0;
    memset(&st, 0, sizeof st);
    hipFileError_t e = hipFileGetStatsL3(&st);
    if (e.err != hipFileSuccess) {
        printf("\"stats\": {\"error\": %d}", (int)e.err);
        return;
    }
    for (int g = 0; g < HIPFILE_MAX_GPUS; g++) {
        const hipFilePerGpuStats_t* s = &st.per_gpu_stats[g];
        fr += s->n_nvfs_reads, pr += s->n_posix_reads, er += s->n_reads_err;
        fw += s->n_nvfs_writes, pw += s->n_posix_writes, ew += s->n_writes_err;
    }
    printf("\"stats\": {\"fastpath_reads\": %" PRIu64 ", \"fallback_reads\": %" PRIu64
           ", \"read_errors\": %" PRIu64 ", \"fastpath_writes\": %" PRIu64
           ", \"fallback_writes\": %" PRIu64 ", \"write_errors\": %" PRIu64 "}",
           fr, pr, er, fw, pw, ew);
}

// A file-based start barrier shared with other hf_bench processes (and hftest workers).
static void process_barrier(void) {
    if (!O.barrier || O.parties < 2)
        return;
    int fd = open(O.barrier, O_WRONLY | O_APPEND | O_CREAT, 0644);
    char line[32];
    int n = snprintf(line, sizeof line, "%d\n", (int)getpid());
    if (fd < 0 || write(fd, line, (size_t)n) != n)
        die("barrier %s: %s", O.barrier, strerror(errno));
    close(fd);
    for (uint64_t deadline = now_ns() + 300ull * 1000000000ull; now_ns() < deadline;) {
        FILE* f = fopen(O.barrier, "r");
        long lines = 0;
        for (int c; f && (c = fgetc(f)) != EOF;)
            lines += c == '\n';
        if (f)
            fclose(f);
        if (lines >= O.parties)
            return;
        sleep_s(0.002);
    }
    die("barrier %s timed out", O.barrier);
}

// ------------------------------------------------------------------ io mode

enum { PH_WAIT, PH_WARMUP, PH_MEASURE, PH_STOP };
static atomic_int g_phase;

typedef struct {
    pthread_t tid;
    int id, fd;
    hipFileHandle_t fh;
    void *buf, *host;
    hipStream_t stream;
    uint64_t rng, pos, ops, bytes, errors, nlat;
    int64_t first_ret;
    int first_errno;
    uint64_t first_off;
    uint64_t* lat;
} worker_t;

enum { E_HIPFILE, E_PREAD, E_BOUNCE };
static int g_engine;
static int g_fd = -1;
static hipFileHandle_t g_fh;
static uint64_t g_blocks;
static bool g_gpu, g_pinned, g_write;
static pthread_barrier_t g_ready;

static int open_target(void) {
    int fd = open(O.path, (g_write ? O_RDWR : O_RDONLY) | O_DIRECT);
    if (fd < 0)
        die("open %s: %s", O.path, strerror(errno));
    return fd;
}

static hipFileHandle_t register_fd(int fd) {
    hipFileDescr_t d;
    hipFileHandle_t fh;
    memset(&d, 0, sizeof d);
    d.type = hipFileHandleTypeOpaqueFD;
    d.handle.fd = fd;
    HFCHECK(hipFileHandleRegister(&fh, &d));
    return fh;
}

static uint64_t next_offset(worker_t* w) {
    uint64_t block;
    if (!strcmp(O.pattern, "seq")) {
        uint64_t stripe = g_blocks / (uint64_t)O.threads;
        if (stripe == 0)
            stripe = 1;
        block = ((uint64_t)w->id * stripe + w->pos++ % stripe) % g_blocks;
    } else {
        w->rng ^= w->rng << 13, w->rng ^= w->rng >> 7, w->rng ^= w->rng << 17;
        block = w->rng % g_blocks;
    }
    return O.offset + block * O.size;
}

static ssize_t bounce_io(worker_t* w, int fd, uint64_t off) {
    ssize_t r = O.size;
    if (!g_write && (r = pread(fd, w->host, O.size, (off_t)off)) != (ssize_t)O.size)
        return r;
    if (g_write)
        HIPCHECK(hipMemcpyAsync(w->host, w->buf, O.size, hipMemcpyDeviceToHost, w->stream));
    else
        HIPCHECK(hipMemcpyAsync(w->buf, w->host, O.size, hipMemcpyHostToDevice, w->stream));
    HIPCHECK(hipStreamSynchronize(w->stream));
    return g_write ? pwrite(fd, w->host, O.size, (off_t)off) : r;
}

static void* io_thread(void* arg) {
    worker_t* w = arg;
    if (g_gpu)
        HIPCHECK(hipSetDevice(O.device));
    pthread_barrier_wait(&g_ready);
    while (atomic_load_explicit(&g_phase, memory_order_relaxed) == PH_WAIT) {
    }
    int fd = w->fd >= 0 ? w->fd : g_fd;
    hipFileHandle_t fh = w->fd >= 0 ? w->fh : g_fh;
    for (;;) {
        int ph = atomic_load_explicit(&g_phase, memory_order_relaxed);
        if (ph == PH_STOP)
            break;
        uint64_t off = next_offset(w), t0 = now_ns();
        ssize_t r;
        if (g_engine == E_HIPFILE)
            r = g_write ? hipFileWrite(fh, w->buf, O.size, (hoff_t)off, 0)
                        : hipFileRead(fh, w->buf, O.size, (hoff_t)off, 0);
        else if (g_engine == E_BOUNCE)
            r = bounce_io(w, fd, off);
        else
            r = g_write ? pwrite(fd, w->buf, O.size, (off_t)off)
                        : pread(fd, w->buf, O.size, (off_t)off);
        uint64_t t1 = now_ns();
        if (r != (ssize_t)O.size) {
            if (!w->errors++)
                w->first_ret = r, w->first_errno = errno, w->first_off = off;
            continue;
        }
        if (atomic_load_explicit(&g_phase, memory_order_relaxed) != PH_MEASURE || ph != PH_MEASURE)
            continue;
        w->ops++, w->bytes += (uint64_t)r;
        uint64_t slot = w->nlat++;
        if (slot >= (uint64_t)O.lat_cap) {
            w->rng ^= w->rng << 13, w->rng ^= w->rng >> 7, w->rng ^= w->rng << 17;
            slot = w->rng % w->nlat;
        }
        if (slot < (uint64_t)O.lat_cap)
            w->lat[slot] = t1 - t0;
    }
    return NULL;
}

static int cmp_u64(const void* a, const void* b) {
    uint64_t x = *(const uint64_t*)a, y = *(const uint64_t*)b;
    return x < y ? -1 : x > y;
}

static double tv_s(struct timeval tv) {
    return (double)tv.tv_sec + (double)tv.tv_usec / 1e6;
}

static void host_alloc(void** p) {
    if (g_engine == E_BOUNCE && g_pinned)
        HIPCHECK(hipHostMalloc(p, O.size, hipHostMallocDefault));
    else if (posix_memalign(p, 4096, O.size))
        die("posix_memalign failed");
    memset(*p, 0, O.size);
}

static int mode_io(void) {
    if (!O.path)
        die("io needs --path");
    if (!strcmp(O.engine, "hipfile"))
        g_engine = E_HIPFILE;
    else if (!strcmp(O.engine, "pread"))
        g_engine = E_PREAD;
    else if (!strcmp(O.engine, "bounce"))
        g_engine = E_BOUNCE;
    else
        die("--engine must be hipfile, pread or bounce");
    g_gpu = g_engine != E_PREAD;
    g_pinned = !strcmp(O.host_mem, "pinned");
    if (!g_pinned && strcmp(O.host_mem, "pageable"))
        die("--host-mem must be pinned or pageable");
    g_write = !strcmp(O.op, "write");
    bool per_thread = !strcmp(O.handles, "thread");
    worker_t* w = xcalloc((size_t)O.threads, sizeof *w);
    uint64_t t_init = now_ns();
    if (g_gpu)
        HIPCHECK(hipSetDevice(O.device));
    if (g_engine == E_HIPFILE)
        HFCHECK(hipFileDriverOpen());
    g_fd = open_target();
    off_t end = lseek(g_fd, 0, SEEK_END);
    uint64_t span = O.span ? O.span : (uint64_t)end - O.offset;
    g_blocks = span / O.size;
    if (g_blocks == 0)
        die("span %" PRIu64 " is smaller than one request", span);
    if (g_engine == E_HIPFILE && !per_thread)
        g_fh = register_fd(g_fd);
    for (long i = 0; i < O.threads; i++) {
        w[i].id = (int)i, w[i].fd = -1,
        w[i].rng = 0x9E3779B97F4A7C15ull ^ ((uint64_t)i << 32 | (uint64_t)getpid());
        w[i].lat = xcalloc((size_t)O.lat_cap, sizeof(uint64_t));
        if (per_thread) {
            w[i].fd = open_target();
            if (g_engine == E_HIPFILE)
                w[i].fh = register_fd(w[i].fd);
        }
        if (g_gpu) {
            HIPCHECK(hipMalloc(&w[i].buf, O.size));
            HIPCHECK(hipMemset(w[i].buf, 0, O.size));
            if (g_engine == E_HIPFILE && O.reg)
                HFCHECK(hipFileBufRegister(w[i].buf, O.size, 0));
        } else {
            host_alloc(&w[i].buf);
        }
        if (g_engine == E_BOUNCE) {
            host_alloc(&w[i].host);
            HIPCHECK(hipStreamCreateWithFlags(&w[i].stream, hipStreamNonBlocking));
        }
    }
    if (g_gpu)
        HIPCHECK(hipDeviceSynchronize());
    double init_s = (double)(now_ns() - t_init) / 1e9;
    pthread_barrier_init(&g_ready, NULL, (unsigned)O.threads + 1);
    for (long i = 0; i < O.threads; i++)
        start_thread(&w[i].tid, io_thread, &w[i]);
    pthread_barrier_wait(&g_ready);
    process_barrier();
    atomic_store(&g_phase, PH_WARMUP);
    sleep_s(O.warmup);
    struct rusage ru0, ru1;
    uint64_t t0 = now_ns();
    getrusage(RUSAGE_SELF, &ru0);
    atomic_store(&g_phase, PH_MEASURE);
    sleep_s(O.seconds);
    atomic_store(&g_phase, PH_STOP);
    uint64_t t1 = now_ns();
    getrusage(RUSAGE_SELF, &ru1);
    for (long i = 0; i < O.threads; i++)
        pthread_join(w[i].tid, NULL);

    uint64_t ops = 0, bytes = 0, errors = 0, nlat = 0;
    for (long i = 0; i < O.threads; i++) {
        ops += w[i].ops, bytes += w[i].bytes, errors += w[i].errors;
        nlat += w[i].nlat < (uint64_t)O.lat_cap ? w[i].nlat : (uint64_t)O.lat_cap;
    }
    uint64_t *all = xcalloc(nlat, sizeof(uint64_t)), k = 0;
    long double sum = 0;
    for (long i = 0; i < O.threads; i++) {
        uint64_t n = w[i].nlat < (uint64_t)O.lat_cap ? w[i].nlat : (uint64_t)O.lat_cap;
        for (uint64_t j = 0; j < n; j++)
            sum += all[k++] = w[i].lat[j];
    }
    qsort(all, nlat, sizeof *all, cmp_u64);
#define PCT(q) (nlat ? (double)all[(uint64_t)((double)(nlat - 1) * (q))] / 1e3 : 0.0)
    double secs = (double)(t1 - t0) / 1e9;
    printf(
        "{\"mode\": \"io\", \"engine\": \"%s\", \"op\": \"%s\", \"pattern\": \"%s\", "
        "\"handles\": \"%s\", \"registered\": %d, \"size\": %zu, \"threads\": %ld, "
        "\"device\": %d, \"span\": %" PRIu64
        ", \"seconds\": %.6f, \"init_s\": %.3f, "
        "\"start_ns\": %" PRIu64 ", \"end_ns\": %" PRIu64 ", \"ops\": %" PRIu64
        ", \"bytes\": %" PRIu64 ", \"iops\": %.1f, \"gbps\": %.4f, \"errors\": %" PRIu64 ", ",
        O.engine, O.op, O.pattern, O.handles, g_engine == E_HIPFILE && O.reg, O.size, O.threads,
        O.device, span, secs, init_s, t0, t1, ops, bytes, (double)ops / secs,
        (double)bytes / secs / 1e9, errors);
    if (g_engine == E_BOUNCE)
        printf("\"host_mem\": \"%s\", ", O.host_mem);
    printf("\"cpu\": {\"user_s\": %.4f, \"sys_s\": %.4f}, ",
           tv_s(ru1.ru_utime) - tv_s(ru0.ru_utime), tv_s(ru1.ru_stime) - tv_s(ru0.ru_stime));
    printf(
        "\"lat_us\": {\"mean\": %.2f, \"p50\": %.2f, \"p90\": %.2f, \"p99\": %.2f, "
        "\"p999\": %.2f, \"max\": %.2f, \"samples\": %" PRIu64 "}, ",
        nlat ? (double)(sum / nlat) / 1e3 : 0.0, PCT(0.5), PCT(0.9), PCT(0.99), PCT(0.999),
        nlat ? (double)all[nlat - 1] / 1e3 : 0.0, nlat);
    for (long i = 0; i < O.threads; i++)
        if (w[i].errors) {
            printf("\"first_error\": {\"thread\": %ld, \"ret\": %" PRId64
                   ", \"errno\": %d, "
                   "\"offset\": %" PRIu64 "}, ",
                   i, w[i].first_ret, w[i].first_errno, w[i].first_off);
            break;
        }
    printf("\"per_thread_ops\": [");
    for (long i = 0; i < O.threads; i++)
        printf("%s%" PRIu64, i ? ", " : "", w[i].ops);
    printf("], ");
    if (g_engine == E_HIPFILE) {
        print_stats();
        printf(", ");
    }
    print_memory("memory");
    printf("}\n");
    fflush(stdout);

    for (long i = 0; i < O.threads; i++) {
        if (g_engine == E_HIPFILE && O.reg)
            (void)hipFileBufDeregister(w[i].buf);
        if (g_gpu)
            (void)hipFree(w[i].buf);
        else
            free(w[i].buf);
        if (g_engine == E_BOUNCE) {
            (void)hipStreamDestroy(w[i].stream);
            if (g_pinned)
                (void)hipHostFree(w[i].host);
            else
                free(w[i].host);
        }
        if (per_thread) {
            if (g_engine == E_HIPFILE)
                hipFileHandleDeregister(w[i].fh);
            close(w[i].fd);
        }
        free(w[i].lat);
    }
    if (g_engine == E_HIPFILE) {
        if (!per_thread)
            hipFileHandleDeregister(g_fh);
        (void)hipFileDriverClose();
    }
    close(g_fd);
    free(all);
    free(w);
    return 0;
}

// ------------------------------------------------------------------ idle mode

static int mode_idle(void) {
    HIPCHECK(hipSetDevice(O.device));
    void** bufs = xcalloc((size_t)O.threads, sizeof *bufs);
    for (long i = 0; i < O.threads; i++) {
        HIPCHECK(hipMalloc(&bufs[i], O.size));
        HIPCHECK(hipMemset(bufs[i], 0, O.size));
    }
    HIPCHECK(hipDeviceSynchronize());
    if (O.driver)
        HFCHECK(hipFileDriverOpen());
    printf("{\"mode\": \"idle\", \"driver\": %d, \"size\": %zu, \"threads\": %ld, ", O.driver,
           O.size, O.threads);
    print_memory("memory");
    printf("}\n");
    fflush(stdout);
    if (O.driver)
        (void)hipFileDriverClose();
    for (long i = 0; i < O.threads; i++)
        (void)hipFree(bufs[i]);
    free(bufs);
    return 0;
}

// ------------------------------------------------------------------ refcount mode

typedef struct {
    pthread_t tid;
    long id;
    uint64_t open_err, close_err, low;
    int64_t min_seen, max_seen;
} churn_t;

static atomic_int g_churn_done;

#define CHURN_TIMEOUT_NS (600ull * 1000000000ull)

static void* churn_thread(void* arg) {
    churn_t* c = arg;
    c->min_seen = INT64_MAX, c->max_seen = INT64_MIN;
    for (long i = 0; i < O.iterations; i++) {
        // A failed open holds no reference, so closing would drop another holder's.
        if (hipFileDriverOpen().err != hipFileSuccess) {
            c->open_err++;
            continue;
        }
        int64_t n = hipFileUseCount();
        c->min_seen = n < c->min_seen ? n : c->min_seen;
        c->max_seen = n > c->max_seen ? n : c->max_seen;
        c->low += n < 2;  // this thread's reference plus the main thread's
        if (hipFileDriverClose().err != hipFileSuccess)
            c->close_err++;
    }
    atomic_fetch_add(&g_churn_done, 1);
    return NULL;
}

// Racers spin on a generation counter so that their calls start within nanoseconds.
static atomic_long g_go, g_finished;
static atomic_int g_race_quit;
static bool g_race_open;
static int* g_race_ret;

typedef struct {
    pthread_t tid;
    long id;
} racer_t;

static void* racer(void* arg) {
    racer_t* r = arg;
    for (long gen = 1;; gen++) {
        while (atomic_load_explicit(&g_go, memory_order_acquire) < gen)
            if (atomic_load_explicit(&g_race_quit, memory_order_relaxed))
                return NULL;
        g_race_ret[r->id] = g_race_open ? hipFileDriverOpen().err : hipFileDriverClose().err;
        atomic_fetch_add_explicit(&g_finished, 1, memory_order_release);
    }
}

// Closes every reference left from a trial; the next trial needs the count back at 0, so a count
// that does not drop stops the run instead of looping forever.
static void drain(void) {
    long calls = O.closers + O.refs + 1;
    for (long k = 0; k < calls; k++) {
        if (hipFileUseCount() <= 0)
            return;
        (void)hipFileDriverClose();
    }
    if (hipFileUseCount() > 0)
        die("hipFileUseCount is still %" PRId64 " after %ld hipFileDriverClose calls",
            hipFileUseCount(), calls);
}

#define RACE_TRIAL_TIMEOUT_NS (60ull * 1000000000ull)

static void race(bool open_race, long* hist, long* bad_after, long* max_success) {
    racer_t* r = xcalloc((size_t)O.closers, sizeof *r);
    g_race_ret = xcalloc((size_t)O.closers, sizeof *g_race_ret);
    g_race_open = open_race;
    atomic_store(&g_go, 0);
    atomic_store(&g_race_quit, 0);
    for (long i = 0; i < O.closers; i++) {
        r[i].id = i;
        start_thread(&r[i].tid, racer, &r[i]);
    }
    for (long t = 1; t <= O.trials; t++) {
        drain();
        if (!open_race)
            for (long k = 0; k < O.refs; k++)
                HFCHECK(hipFileDriverOpen());
        atomic_store(&g_finished, 0);
        atomic_store_explicit(&g_go, t, memory_order_release);
        uint64_t deadline = now_ns() + RACE_TRIAL_TIMEOUT_NS;
        while (atomic_load_explicit(&g_finished, memory_order_acquire) < O.closers)
            if (now_ns() > deadline)
                die("%s race, trial %ld: %ld of %ld hipFileDriver%s calls did not return in 60 s",
                    open_race ? "open" : "close", t, O.closers - atomic_load(&g_finished),
                    O.closers, open_race ? "Open" : "Close");
        long ok = 0;
        for (long i = 0; i < O.closers; i++)
            ok += g_race_ret[i] == hipFileSuccess;
        hist[ok]++;
        *max_success = ok > *max_success ? ok : *max_success;
        int64_t after = hipFileUseCount();
        if (after != (open_race ? O.closers : 0))
            (*bad_after)++;
    }
    atomic_store(&g_race_quit, 1);
    for (long i = 0; i < O.closers; i++)
        pthread_join(r[i].tid, NULL);
    drain();
    free(g_race_ret);
    free(r);
}

static void print_hist(const char* key, const long* hist) {
    printf("\"%s\": {", key);
    bool first = true;
    for (long i = 0; i <= O.closers; i++)
        if (hist[i]) {
            printf("%s\"%ld\": %ld", first ? "" : ", ", i, hist[i]);
            first = false;
        }
    printf("}");
}

static int mode_refcount(void) {
    if (!O.path)
        die("refcount needs --path");
    HIPCHECK(hipSetDevice(O.device));
    int64_t start = hipFileUseCount();
    HFCHECK(hipFileDriverOpen());
    int fd = open(O.path, O_RDONLY | O_DIRECT);
    if (fd < 0)
        die("open %s: %s", O.path, strerror(errno));
    uint64_t blocks = (uint64_t)lseek(fd, 0, SEEK_END) / O.size;
    if (blocks == 0)
        die("%s is smaller than one request", O.path);
    hipFileHandle_t fh = register_fd(fd);
    void* buf;
    HIPCHECK(hipMalloc(&buf, O.size));
    HFCHECK(hipFileBufRegister(buf, O.size, 0));

    churn_t* c = xcalloc((size_t)O.threads, sizeof *c);
    uint64_t t0 = now_ns(), reads = 0, read_err = 0;
    int64_t first_ret = 0;
    for (long i = 0; i < O.threads; i++) {
        c[i].id = i;
        start_thread(&c[i].tid, churn_thread, &c[i]);
    }
    while (atomic_load(&g_churn_done) < O.threads || reads == 0) {
        if (now_ns() - t0 > CHURN_TIMEOUT_NS)
            die("%ld of %ld hipFileDriverOpen/Close threads still running after 600 s",
                O.threads - atomic_load(&g_churn_done), O.threads);
        ssize_t r = hipFileRead(fh, buf, O.size, (hoff_t)((reads % blocks) * O.size), 0);
        if (r != (ssize_t)O.size && !read_err++)
            first_ret = r;
        reads++;
    }
    for (long i = 0; i < O.threads; i++)
        pthread_join(c[i].tid, NULL);
    double churn_s = (double)(now_ns() - t0) / 1e9;
    uint64_t open_err = 0, close_err = 0, low = 0;
    int64_t mn = INT64_MAX, mx = INT64_MIN;
    for (long i = 0; i < O.threads; i++) {
        open_err += c[i].open_err, close_err += c[i].close_err, low += c[i].low;
        mn = c[i].min_seen < mn ? c[i].min_seen : mn;
        mx = c[i].max_seen > mx ? c[i].max_seen : mx;
    }
    int64_t after_churn = hipFileUseCount();
    hipFileError_t dereg = hipFileBufDeregister(buf);
    hipFileHandleDeregister(fh);
    hipFileError_t last = hipFileDriverClose();
    int64_t after_close = hipFileUseCount();
    hipFileError_t extra = hipFileDriverClose();
    int64_t after_extra = hipFileUseCount();

    long* close_hist = xcalloc((size_t)O.closers + 1, sizeof(long));
    long* open_hist = xcalloc((size_t)O.closers + 1, sizeof(long));
    long close_bad = 0, open_bad = 0, close_max = 0, open_max = 0;
    race(false, close_hist, &close_bad, &close_max);
    race(true, open_hist, &open_bad, &open_max);

    printf("{\"mode\": \"refcount\", \"start_count\": %" PRId64
           ", \"churn\": {\"threads\": %ld, "
           "\"iterations\": %ld, \"seconds\": %.3f, \"open_errors\": %" PRIu64
           ", \"close_errors\": %" PRIu64 ", \"min_seen\": %" PRId64 ", \"max_seen\": %" PRId64
           ", \"below_two\": %" PRIu64 ", \"reads\": %" PRIu64 ", \"read_errors\": %" PRIu64
           ", \"first_read_ret\": %" PRId64 ", \"after\": %" PRId64 "}, ",
           start, O.threads, O.iterations, churn_s, open_err, close_err, mn, mx, low, reads,
           read_err, first_ret, after_churn);
    printf("\"close\": {\"buf_deregister\": %d, \"last_close\": %d, \"after_last\": %" PRId64
           ", \"extra_close\": %d, \"after_extra\": %" PRId64 "}, ",
           (int)dereg.err, (int)last.err, after_close, (int)extra.err, after_extra);
    printf(
        "\"close_race\": {\"trials\": %ld, \"closers\": %ld, \"refs\": %ld, "
        "\"bad_after\": %ld, \"max_success\": %ld, ",
        O.trials, O.closers, O.refs, close_bad, close_max);
    print_hist("success_hist", close_hist);
    printf("}, \"open_race\": {\"trials\": %ld, \"openers\": %ld, \"bad_after\": %ld, ", O.trials,
           O.closers, open_bad);
    print_hist("success_hist", open_hist);
    printf("}}\n");
    fflush(stdout);
    (void)hipFree(buf);
    close(fd);
    free(close_hist);
    free(open_hist);
    free(c);
    return 0;
}

int main(int argc, char** argv) {
    parse(argc, argv);
    if (!strcmp(O.mode, "io"))
        return mode_io();
    if (!strcmp(O.mode, "idle"))
        return mode_idle();
    if (!strcmp(O.mode, "refcount"))
        return mode_refcount();
    die("unknown mode '%s'", O.mode);
}
