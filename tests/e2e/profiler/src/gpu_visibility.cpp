// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Effect of the duplicate registration on a running GPU program: does it still compute correctly, and do sysfs and
// amd-smi see it?
//   gpu_visibility THREADS   parent: fork; the child starts THREADS idle threads, opens /dev/kfd (O_CLOEXEC) and execs
//                            "gpu_visibility --gpu"
//   gpu_visibility --gpu     exec'd image: opens /dev/kfd at once, adds 1 to 1M ints on the GPU, checks every value,
//                            then checks /sys/class/kfd/kfd/proc/<pid> and `amd-smi process --json` (run without a
//                            shell) for its own pid; with HOLD_S=n it then keeps the GPU buffer allocated for n seconds
//                            (prints READY first)
// The --gpu image prints "GPU pid=<pid> kfd_fd=<0|1> hipMalloc=<result> kernel=<result> wrong_values=<n>
// sysfs_proc_entry=<0|1> amd_smi=<listed|not_listed|missing|failed(<status>)>"; amd_smi=missing when no amd-smi is on
// PATH. A failing HIP call prints "HIPFAIL step=<call> error=<name>" and the image exits 3 (the parent passes the status
// on).
#include <hip/hip_runtime.h>
#include <fcntl.h>
#include <pthread.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <string>

extern char** environ;

#define CHECK(x)                                                                                   \
    do                                                                                             \
    {                                                                                              \
        hipError_t e_ = (x);                                                                       \
        if(e_ != hipSuccess)                                                                       \
        {                                                                                          \
            printf("HIPFAIL step=%s error=%s\n", #x, hipGetErrorName(e_));                         \
            fflush(stdout);                                                                        \
            exit(3);                                                                               \
        }                                                                                          \
    } while(0)

__global__ void add1(int* a, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) a[i] += 1;
}
static void* idle(void*)
{
    pause();
    return nullptr;
}
static int entry(pid_t p)
{
    char        s[64];
    struct stat st;
    snprintf(s, sizeof s, "/sys/class/kfd/kfd/proc/%d", (int) p);
    return stat(s, &st) == 0;
}

// Full path of the first executable amd-smi on PATH, or "".
static std::string find_amd_smi()
{
    const char* path = getenv("PATH");
    std::string p    = path ? path : "";
    size_t      i    = 0;
    while(i <= p.size())
    {
        size_t      j   = p.find(':', i);
        std::string dir = p.substr(i, j == std::string::npos ? std::string::npos : j - i);
        std::string f   = (dir.empty() ? std::string(".") : dir) + "/amd-smi";
        if(access(f.c_str(), X_OK) == 0) return f;
        if(j == std::string::npos) break;
        i = j + 1;
    }
    return "";
}

// "listed", "not_listed", "missing" or "failed(<status>)": does `amd-smi process --json` name pid?
static std::string amd_smi_lists(pid_t pid)
{
    std::string tool = find_amd_smi();
    if(tool.empty()) return "missing";
    int fds[2];
    if(pipe(fds) != 0) return "failed(pipe)";
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, fds[1], 1);
    posix_spawn_file_actions_addopen(&fa, 2, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_addclose(&fa, fds[0]);
    char* const argv[] = {const_cast<char*>(tool.c_str()), const_cast<char*>("process"),
                          const_cast<char*>("--json"), nullptr};
    pid_t       c      = 0;
    int         rc     = posix_spawn(&c, tool.c_str(), &fa, nullptr, argv, environ);
    posix_spawn_file_actions_destroy(&fa);
    close(fds[1]);
    if(rc != 0)
    {
        close(fds[0]);
        return "failed(spawn:" + std::string(strerror(rc)) + ")";
    }
    std::string out;
    char        buf[4096];
    ssize_t     n;
    while((n = read(fds[0], buf, sizeof buf)) > 0)
        out.append(buf, size_t(n));
    close(fds[0]);
    int st = 0;
    waitpid(c, &st, 0);
    if(!WIFEXITED(st) || WEXITSTATUS(st) != 0)
        return "failed(" + std::to_string(WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st)) + ")";
    std::string key = "\"pid\": " + std::to_string((int) pid) + ",";
    return out.find(key) != std::string::npos ? "listed" : "not_listed";
}

int main(int argc, char** argv)
{
    if(argc == 2 && !strcmp(argv[1], "--gpu"))
    {
        int       fd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
        pid_t     me = getpid();
        const int n  = 1 << 20;
        int*      d  = nullptr;
        int*      h  = (int*) malloc(n * sizeof(int));
        if(!h) return 3;
        for(int i = 0; i < n; i++)
            h[i] = i;
        CHECK(hipMalloc(&d, n * sizeof(int)));
        CHECK(hipMemcpy(d, h, n * sizeof(int), hipMemcpyHostToDevice));
        add1<<<n / 256, 256>>>(d, n);
        CHECK(hipGetLastError());
        CHECK(hipDeviceSynchronize());
        CHECK(hipMemcpy(h, d, n * sizeof(int), hipMemcpyDeviceToHost));
        long bad = 0;
        for(int i = 0; i < n; i++)
            bad += (h[i] != i + 1);
        printf("GPU pid=%d kfd_fd=%d hipMalloc=%s kernel=%s wrong_values=%ld sysfs_proc_entry=%d amd_smi=%s\n", (int) me,
               fd >= 0, hipGetErrorString(hipSuccess), hipGetErrorString(hipSuccess), bad, entry(me),
               amd_smi_lists(me).c_str());
        fflush(stdout);
        const char* hold = getenv("HOLD_S");
        if(hold)
        {
            printf("READY pid=%d holding %s s with the GPU buffer allocated\n", (int) me, hold);
            fflush(stdout);
            sleep(atoi(hold));
        }
        CHECK(hipFree(d));
        free(h);
        if(fd >= 0) close(fd);
        return bad != 0;
    }
    int   threads = argc > 1 ? atoi(argv[1]) : 0;
    pid_t c       = fork();
    if(c == 0)
    {
        for(int i = 0; i < threads; i++)
        {
            pthread_t t;
            pthread_create(&t, nullptr, idle, nullptr);
        }
        int fd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
        (void) fd;
        execl("/proc/self/exe", argv[0], "--gpu", (char*) nullptr);
        _exit(127);
    }
    int st;
    waitpid(c, &st, 0);
    return WIFEXITED(st) ? WEXITSTATUS(st) : 128;
}
