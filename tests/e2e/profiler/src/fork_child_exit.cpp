// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The program registers NK kernels at start-up (many_kernels.cpp: NK HIP compiler API calls
// __hipRegisterFunction before main, as a large GPU library such as PyTorch makes at import). It then forks a child
// that does no GPU work and waits. Meanwhile the parent launches LAUNCHES kernels with the <<<>>> syntax (each launch
// makes two more HIP compiler API calls, __hipPushCallConfiguration and __hipPopCallConfiguration), then ends the
// child, waits for it, checks the kernel results and exits normally.
//   fork_child_exit [exit|_exit|exec|sigterm] [LAUNCHES]
//     exit    : the child returns from main (atexit handlers run)                       default
//     _exit   : the child calls _exit(0) (no atexit handlers)
//     exec    : the child execs /bin/true
//     sigterm : the parent stops the child with SIGTERM (as vLLM stops its engine-core process)
// Prints one line: PARENT ... ok=1 when the child ended as intended and every kernel wrote the expected values.
#include <hip/hip_runtime.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int registered_kernel_count();

static pid_t g_child = -1;  // killed and reaped when the parent gives up (a sigterm child would wait forever)

#define CHECK(x)                                                                                    \
    do {                                                                                            \
        hipError_t e_ = (x);                                                                        \
        if(e_ != hipSuccess) {                                                                      \
            fprintf(stderr, "HIP error %s at %s:%d: %s\n", hipGetErrorString(e_), __FILE__,         \
                    __LINE__, #x);                                                                  \
            if(g_child > 0) kill(g_child, SIGKILL), waitpid(g_child, nullptr, 0);                   \
            return 2;                                                                               \
        }                                                                                           \
    } while(0)

__global__ void add_one(int* out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) out[i] += 1;
}

int main(int argc, char** argv)
{
    const char* how = argc > 1 ? argv[1] : "exit";
    long launches = argc > 2 ? atol(argv[2]) : 40000;
    bool known = !strcmp(how, "exit") || !strcmp(how, "_exit") || !strcmp(how, "exec") || !strcmp(how, "sigterm");
    if(!known || launches < 1) {
        fprintf(stderr, "usage: %s [exit|_exit|exec|sigterm] [LAUNCHES]\n", argv[0]);
        return 2;
    }
    int nk = registered_kernel_count();
    int go[2];
    if(pipe(go) != 0) { perror("pipe"); return 2; }
    fflush(stdout);
    fflush(stderr);
    pid_t pid = fork();  // before any HIP runtime call: the child never touches the GPU
    if(pid < 0) { perror("fork"); return 2; }
    if(pid == 0) {
        close(go[1]);
        char c;
        while(read(go[0], &c, 1) > 0) {}  // wait until the parent closes the pipe
        if(!strcmp(how, "sigterm")) for(;;) pause();
        if(!strcmp(how, "_exit")) _exit(0);
        if(!strcmp(how, "exec")) { execl("/bin/true", "true", (char*) nullptr); perror("execl"); _exit(2); }
        return 0;  // normal exit: atexit handlers run in the child
    }
    close(go[0]);
    g_child = pid;

    const int n = 1 << 12;
    int* d = nullptr;
    CHECK(hipMalloc(&d, n * sizeof(int)));
    CHECK(hipMemset(d, 0, n * sizeof(int)));
    for(long k = 0; k < launches; ++k) {
        add_one<<<(n + 255) / 256, 256>>>(d, n);
        CHECK(hipGetLastError());
    }
    CHECK(hipDeviceSynchronize());

    close(go[1]);  // let the child go on
    if(!strcmp(how, "sigterm")) {
        usleep(200 * 1000);
        if(kill(pid, SIGTERM) != 0) { perror("kill"); kill(pid, SIGKILL); waitpid(pid, nullptr, 0); return 2; }
    }
    int st = 0;
    if(waitpid(pid, &st, 0) != pid) { perror("waitpid"); return 2; }
    g_child = -1;
    int child_ok = !strcmp(how, "sigterm")
                       ? ((WIFSIGNALED(st) && WTERMSIG(st) == SIGTERM) || (WIFEXITED(st) && WEXITSTATUS(st) == 0))
                       : (WIFEXITED(st) && WEXITSTATUS(st) == 0);

    std::vector<int> h(n);
    CHECK(hipMemcpy(h.data(), d, n * sizeof(int), hipMemcpyDeviceToHost));
    CHECK(hipFree(d));
    int bad = 0;
    for(int i = 0; i < n; ++i) bad += h[i] != launches;
    printf("PARENT child=%s child_status=0x%x registered_kernels=%d launches=%ld kernel_bad=%d ok=%d parent_pid=%d\n", how,
           st, nk, launches, bad, child_ok && bad == 0, (int) getpid());
    fflush(stdout);
    return (child_ok && bad == 0) ? 0 : 1;
}
