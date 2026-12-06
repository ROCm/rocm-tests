// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Target for the attach/detach interaction test (362): a command loop on stdin, so the harness can put the process in
// an exact state (kernel in flight, host function pending, streams being created, modules loading, graph capture open,
// threads launching), attach or detach a profiler, and read exact results. One reply line per command:
//   R <command> ok=<1|0> key=value ...
// Commands:
//   init                       first HIP call (an attach-ready process has no attach thread before it)
//   launch K                   K k_count launches on the null stream, then synchronize
//   rate N                     microseconds per launch over N launches
//   long_start MS | long_wait  k_busy for MS ms on its own stream | wait for it
//   hostfn_start | hostfn_release   a host function that waits for a flag | set the flag and wait
//   churn_start | churn_stop   a thread creating a stream, launching k_churn, destroying the stream, in a loop
//   modules_start PATH | modules_stop   a thread loading PATH, launching probe_module_kernel, unloading, in a loop
//   threads_start T | threads_stop      T threads launching k_thr on their own streams
//   capture_start | capture_end         stream capture with 5 k_graph nodes | end, instantiate, launch 10 times
//   copy_start | copy_wait     20 async 256 MiB host-to-device copies on their own stream | wait for them
//   newstreams N               N new streams, one k_new launch each (queues created now)
//   sigtest                    own SIGUSR1 handler installed and raised; SigCgt from /proc/self/status
//   sigterm_setup | sigterm_raise   own SIGTERM handler installed (before attach) | SIGTERM raised: did it run?
//   getenv                     ROCP_TOOL_LIBRARIES and ROCPROFILER_REGISTER_TOOL_ATTACHED as the process sees them
//   exec_child                 fork + exec of this binary as "child": one kernel; is a profiler tool loaded in it?
//   fork_child                 fork without exec; the child calls _exit(0) at once; did it end?
//   status                     threads, RSS, KFD queues, attach thread present
//   exit                       return from main
// Every HIP call and launch (hipGetLastError) of a command is checked: a failure replies "ok=0 error=<call>:<error>";
// background loops count failed calls in errors=, and a failed launch is never counted as launched.
#include <hip/hip_runtime.h>

#include <dirent.h>
#include <execinfo.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdarg>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

extern "C" __global__ void k_count(unsigned* c)
{
    if(threadIdx.x == 0) atomicAdd(c, 1u);
}
extern "C" __global__ void k_churn(unsigned* c)
{
    if(threadIdx.x == 0) atomicAdd(c, 1u);
}
extern "C" __global__ void k_thr(unsigned* c)
{
    if(threadIdx.x == 0) atomicAdd(c, 1u);
}
extern "C" __global__ void k_graph(unsigned* c)
{
    if(threadIdx.x == 0) atomicAdd(c, 1u);
}
extern "C" __global__ void k_new(unsigned* c)
{
    if(threadIdx.x == 0) atomicAdd(c, 1u);
}
extern "C" __global__ void k_busy(unsigned long long ticks)
{
    unsigned long long t0 = wall_clock64();
    while(wall_clock64() - t0 < ticks) {}
}

static std::string g_cmd;
static void reply(const char* fmt, ...)
{
    char    buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    printf("R %s %s\n", g_cmd.c_str(), buf);
    fflush(stdout);
}

#define CHECK(x)                                                                                   \
    do                                                                                             \
    {                                                                                              \
        hipError_t e_ = (x);                                                                       \
        if(e_ != hipSuccess)                                                                       \
        {                                                                                          \
            reply("ok=0 error=%s:%s", #x, hipGetErrorName(e_));                                    \
            return;                                                                                \
        }                                                                                          \
    } while(0)

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static unsigned* g_c[6];  // count, churn, thr, graph, new, module
enum { C_MAIN, C_CHURN, C_THR, C_GRAPH, C_NEW, C_MOD };
static double       g_ticks_per_ms = 1e5;
static hipStream_t  s_long, s_host, s_cap, s_copy;
static bool         g_init = false;
static std::atomic<int> g_flag{0}, g_hostfn_saw{0}, g_stop{0};
static std::vector<std::thread> g_bg;
static std::atomic<long> g_cycles{0}, g_errors{0}, g_launches{0};
static hipGraph_t     g_graph;
static void*          g_hbuf = nullptr;
static void*          g_dbuf = nullptr;
static std::vector<hipStream_t> g_new_streams;
static volatile sig_atomic_t g_sig = 0;

// reads counter i into v; replies ok=0 and returns from the command on failure
#define READ_C(i, v)                                                                               \
    unsigned v = 0;                                                                                \
    CHECK(hipMemcpy(&v, g_c[i], sizeof(v), hipMemcpyDeviceToHost))

static std::string proc_field(const char* key)
{
    std::ifstream f("/proc/self/status");
    std::string   l;
    while(std::getline(f, l))
        if(l.rfind(key, 0) == 0) return l.substr(strlen(key) + 1);
    return "-";
}

static int count_dir(const char* path)
{
    DIR* d = opendir(path);
    if(!d) return -1;
    int n = 0;
    while(dirent* e = readdir(d))
        if(e->d_name[0] != '.') ++n;
    closedir(d);
    return n;
}

static int attach_thread_present()
{
    DIR* d = opendir("/proc/self/task");
    if(!d) return -1;
    int n = 0;
    while(dirent* e = readdir(d))
    {
        if(e->d_name[0] == '.') continue;
        std::ifstream f(std::string("/proc/self/task/") + e->d_name + "/comm");
        std::string   comm;
        std::getline(f, comm);
        if(comm.find("rocp-bg-attach") != std::string::npos) ++n;
    }
    closedir(d);
    return n;
}

static void stop_bg()
{
    g_stop = 1;
    for(auto& t : g_bg)
        t.join();
    g_bg.clear();
    g_stop = 0;
}

static void cmd_init()
{
    CHECK(hipSetDevice(0));
    for(auto& c : g_c)
    {
        CHECK(hipMalloc(&c, sizeof(unsigned)));
        CHECK(hipMemset(c, 0, sizeof(unsigned)));
    }
    int khz = 0;
    CHECK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0));
    g_ticks_per_ms = khz;
    CHECK(hipStreamCreate(&s_long));
    CHECK(hipStreamCreate(&s_host));
    CHECK(hipStreamCreate(&s_cap));
    CHECK(hipStreamCreate(&s_copy));
    CHECK(hipDeviceSynchronize());
    g_init = true;
    reply("ok=1");
}

static void cmd_launch(int k)
{
    READ_C(C_MAIN, before);
    for(int i = 0; i < k; ++i)
        hipLaunchKernelGGL(k_count, dim3(1), dim3(64), 0, 0, g_c[C_MAIN]);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    READ_C(C_MAIN, after);
    unsigned d = after - before;
    reply("ok=%d k=%d counted=%u", d == (unsigned) k, k, d);
}

static void cmd_rate(int n)
{
    hipLaunchKernelGGL(k_count, dim3(1), dim3(64), 0, 0, g_c[C_MAIN]);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    double t = now_s();
    for(int i = 0; i < n; ++i)
        hipLaunchKernelGGL(k_count, dim3(1), dim3(64), 0, 0, g_c[C_MAIN]);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    reply("ok=1 us_per_launch=%.2f", 1e6 * (now_s() - t) / n);
}

static void host_wait(void*)
{
    double t = now_s();
    while(!g_flag.load() && now_s() - t < 60)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    g_hostfn_saw = g_flag.load();
}

static void churn_loop()
{
    while(!g_stop)
    {
        hipStream_t s;
        if(hipStreamCreate(&s) != hipSuccess)
        {
            ++g_errors;
            continue;
        }
        hipLaunchKernelGGL(k_churn, dim3(1), dim3(64), 0, s, g_c[C_CHURN]);
        bool launched = hipGetLastError() == hipSuccess;
        if(!launched) ++g_errors;
        if(hipStreamSynchronize(s) != hipSuccess) ++g_errors;
        if(hipStreamDestroy(s) != hipSuccess) ++g_errors;
        if(launched) ++g_cycles;
    }
}

static void module_loop(std::string path)
{
    while(!g_stop)
    {
        hipModule_t   m;
        hipFunction_t f;
        if(hipModuleLoad(&m, path.c_str()) != hipSuccess)
        {
            ++g_errors;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }
        if(hipModuleGetFunction(&f, m, "probe_module_kernel") != hipSuccess)
        {
            ++g_errors;
            (void) hipModuleUnload(m);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }
        void* args[] = {&g_c[C_MOD]};
        bool  launched = hipModuleLaunchKernel(f, 1, 1, 1, 64, 1, 1, 0, 0, args, nullptr) == hipSuccess;
        if(!launched) ++g_errors;
        if(hipDeviceSynchronize() != hipSuccess) ++g_errors;
        if(hipModuleUnload(m) != hipSuccess) ++g_errors;
        if(launched) ++g_cycles;
    }
}

static void thread_loop()
{
    hipStream_t s;
    if(hipStreamCreate(&s) != hipSuccess)
    {
        ++g_errors;
        return;
    }
    while(!g_stop)
    {
        for(int i = 0; i < 16; ++i)
        {
            hipLaunchKernelGGL(k_thr, dim3(1), dim3(64), 0, s, g_c[C_THR]);
            if(hipGetLastError() == hipSuccess)
                ++g_launches;
            else
                ++g_errors;
        }
        if(hipStreamSynchronize(s) != hipSuccess) ++g_errors;
    }
    if(hipStreamDestroy(s) != hipSuccess) ++g_errors;
}

static void on_usr1(int) { g_sig = 1; }
static volatile sig_atomic_t g_term = 0;
static void on_term(int) { g_term = 1; }

static void cmd_exec_child(const char* self)
{
    int fd[2];
    if(pipe(fd) != 0)
    {
        reply("ok=0 error=pipe");
        return;
    }
    fflush(stdout);
    pid_t p = fork();
    if(p < 0)
    {
        close(fd[0]);
        close(fd[1]);
        reply("ok=0 error=fork:%s", strerror(errno));
        return;
    }
    if(p == 0)
    {
        dup2(fd[1], 1);
        close(fd[0]);
        execl(self, self, "child", (char*) nullptr);
        _exit(127);
    }
    close(fd[1]);
    // drained while the child runs: a child that writes more than the pipe buffer must not look hung
    fcntl(fd[0], F_SETFL, fcntl(fd[0], F_GETFL) | O_NONBLOCK);
    std::string out;
    char        buf[512];
    auto        drain = [&] {
        ssize_t n;
        while((n = read(fd[0], buf, sizeof(buf))) > 0)
            out.append(buf, n);
    };
    double t0 = now_s();
    int    status = -1, done = 0;
    while(now_s() - t0 < 60)
    {
        drain();
        if(waitpid(p, &status, WNOHANG) == p)
        {
            done = 1;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    if(!done) kill(p, SIGKILL), waitpid(p, &status, 0);
    drain();
    close(fd[0]);
    std::string tool = out.find("tool_loaded=1") != std::string::npos ? "1" : (out.find("tool_loaded=0") != std::string::npos ? "0" : "-");
    reply("ok=%d exited=%d tool_loaded=%s child_kernel=%s", done && WIFEXITED(status) && WEXITSTATUS(status) == 0, done,
          tool.c_str(), out.find("kernel_ok=1") != std::string::npos ? "1" : "0");
}

static int child_main()
{
    unsigned*   c = nullptr;
    unsigned    v = 0;
    const char* err = "-";
    if(hipMalloc(&c, sizeof(unsigned)) != hipSuccess) err = "hipMalloc";
    else if(hipMemset(c, 0, sizeof(unsigned)) != hipSuccess) err = "hipMemset";
    else
    {
        hipLaunchKernelGGL(k_count, dim3(1), dim3(64), 0, 0, c);
        if(hipGetLastError() != hipSuccess) err = "launch";
        else if(hipMemcpy(&v, c, sizeof(v), hipMemcpyDeviceToHost) != hipSuccess) err = "hipMemcpy";
    }
    std::ifstream m("/proc/self/maps");
    std::string   s((std::istreambuf_iterator<char>(m)), std::istreambuf_iterator<char>());
    printf("CHILD kernel_ok=%d tool_loaded=%d error=%s\n", v == 1, s.find("librocprofiler-sdk-tool") != std::string::npos, err);
    fflush(stdout);
    return 0;
}

static void handle(const std::string& line, const char* self)
{
    std::istringstream in(line);
    std::string        cmd;
    in >> cmd;
    g_cmd = cmd;
    if(cmd != "init" && cmd != "getenv" && cmd != "status" && cmd != "exit" && cmd != "sigtest" && cmd != "sigterm_setup" && cmd != "sigterm_raise" && !g_init)
    {
        reply("ok=0 error=not_initialized");
        return;
    }
    if(cmd == "init") cmd_init();
    else if(cmd == "launch") { int k = 0; in >> k; cmd_launch(k); }
    else if(cmd == "rate") { int n = 0; in >> n; cmd_rate(n); }
    else if(cmd == "long_start")
    {
        double ms = 0;
        in >> ms;
        hipLaunchKernelGGL(k_busy, dim3(1), dim3(64), 0, s_long, (unsigned long long) (ms * g_ticks_per_ms));
        CHECK(hipGetLastError());
        reply("ok=1 ms=%.0f", ms);
    }
    else if(cmd == "long_wait")
    {
        double t = now_s();
        CHECK(hipStreamSynchronize(s_long));
        reply("ok=1 waited_ms=%.0f", 1e3 * (now_s() - t));
    }
    else if(cmd == "hostfn_start")
    {
        g_flag = 0;
        g_hostfn_saw = 0;
        CHECK(hipLaunchHostFunc(s_host, host_wait, nullptr));
        reply("ok=1");
    }
    else if(cmd == "hostfn_release")
    {
        g_flag = 1;
        CHECK(hipStreamSynchronize(s_host));
        reply("ok=%d", g_hostfn_saw.load());
    }
    else if(cmd == "churn_start") { g_cycles = 0; g_errors = 0; CHECK(hipMemset(g_c[C_CHURN], 0, 4)); g_bg.emplace_back(churn_loop); reply("ok=1"); }
    else if(cmd == "modules_start")
    {
        std::string path;
        in >> path;
        g_cycles = 0;
        g_errors = 0;
        CHECK(hipMemset(g_c[C_MOD], 0, 4));
        g_bg.emplace_back(module_loop, path);
        reply("ok=1");
    }
    else if(cmd == "threads_start")
    {
        int t = 0;
        in >> t;
        g_launches = 0;
        g_errors = 0;
        CHECK(hipMemset(g_c[C_THR], 0, 4));
        for(int i = 0; i < t; ++i)
            g_bg.emplace_back(thread_loop);
        reply("ok=1 threads=%d", t);
    }
    else if(cmd == "churn_stop" || cmd == "modules_stop" || cmd == "threads_stop")
    {
        stop_bg();
        CHECK(hipDeviceSynchronize());
        if(cmd == "threads_stop")
        {
            READ_C(C_THR, c);
            reply("ok=%d launches=%ld counted=%u errors=%ld", c == (unsigned) g_launches && !g_errors, g_launches.load(), c,
                  g_errors.load());
        }
        else
        {
            READ_C(cmd == "churn_stop" ? C_CHURN : C_MOD, c);
            reply("ok=%d cycles=%ld counted=%u errors=%ld", c == (unsigned) g_cycles && !g_errors, g_cycles.load(), c,
                  g_errors.load());
        }
    }
    else if(cmd == "capture_start")
    {
        CHECK(hipMemset(g_c[C_GRAPH], 0, 4));
        CHECK(hipDeviceSynchronize());
        CHECK(hipStreamBeginCapture(s_cap, hipStreamCaptureModeRelaxed));
        for(int i = 0; i < 5; ++i)
            hipLaunchKernelGGL(k_graph, dim3(1), dim3(64), 0, s_cap, g_c[C_GRAPH]);
        CHECK(hipGetLastError());
        reply("ok=1");
    }
    else if(cmd == "capture_end")
    {
        CHECK(hipStreamEndCapture(s_cap, &g_graph));
        hipGraphExec_t ex;
        CHECK(hipGraphInstantiate(&ex, g_graph, nullptr, nullptr, 0));
        for(int i = 0; i < 10; ++i)
            CHECK(hipGraphLaunch(ex, s_cap));
        CHECK(hipStreamSynchronize(s_cap));
        CHECK(hipGraphExecDestroy(ex));
        CHECK(hipGraphDestroy(g_graph));
        g_graph = nullptr;
        READ_C(C_GRAPH, c);
        reply("ok=%d counted=%u expected=50", c == 50u, c);
    }
    else if(cmd == "copy_start")
    {
        size_t n = 256u << 20;
        if(!g_hbuf) CHECK(hipHostMalloc(&g_hbuf, n));
        if(!g_dbuf) CHECK(hipMalloc(&g_dbuf, n));
        for(int i = 0; i < 20; ++i)
            CHECK(hipMemcpyAsync(g_dbuf, g_hbuf, n, hipMemcpyHostToDevice, s_copy));
        reply("ok=1");
    }
    else if(cmd == "copy_wait")
    {
        double t = now_s();
        CHECK(hipStreamSynchronize(s_copy));
        reply("ok=1 waited_ms=%.0f", 1e3 * (now_s() - t));
    }
    else if(cmd == "newstreams")
    {
        int n = 0;
        in >> n;
        READ_C(C_NEW, before);
        for(int i = 0; i < n; ++i)
        {
            hipStream_t s;
            CHECK(hipStreamCreate(&s));
            hipLaunchKernelGGL(k_new, dim3(1), dim3(64), 0, s, g_c[C_NEW]);
            CHECK(hipGetLastError());
            g_new_streams.push_back(s);
        }
        CHECK(hipDeviceSynchronize());
        READ_C(C_NEW, after);
        unsigned d = after - before;
        reply("ok=%d n=%d counted=%u", d == (unsigned) n, n, d);
    }
    else if(cmd == "sigtest")
    {
        struct sigaction sa{}, old{};
        sa.sa_handler = on_usr1;
        sigemptyset(&sa.sa_mask);
        sigaction(SIGUSR1, &sa, &old);
        g_sig = 0;
        raise(SIGUSR1);
        reply("ok=%d handler_ran=%d sigcgt=%s", (int) g_sig, (int) g_sig, proc_field("SigCgt:").c_str());
    }
    else if(cmd == "sigterm_setup")
    {
        struct sigaction sa{};
        sa.sa_handler = on_term;
        sigemptyset(&sa.sa_mask);
        sigaction(SIGTERM, &sa, nullptr);
        reply("ok=1 sigcgt=%s", proc_field("SigCgt:").c_str());
    }
    else if(cmd == "sigterm_raise")
    {
        g_term = 0;
        raise(SIGTERM);
        reply("ok=%d handler_ran=%d sigcgt=%s", (int) g_term, (int) g_term, proc_field("SigCgt:").c_str());
    }
    else if(cmd == "getenv")
    {
        const char* a = getenv("ROCP_TOOL_LIBRARIES");
        const char* b = getenv("ROCPROFILER_REGISTER_TOOL_ATTACHED");
        reply("ok=1 tool_libraries=%s tool_attached=%s", a && *a ? "set" : "-", b && *b ? b : "-");
    }
    else if(cmd == "exec_child") cmd_exec_child(self);
    else if(cmd == "fork_child")
    {
        fflush(stdout);
        pid_t p = fork();
        if(p < 0)
        {
            reply("ok=0 error=fork:%s", strerror(errno));
            return;
        }
        // _exit: a forked child that runs HIP's exit handlers after the parent launched kernels makes the parent hang in
        // its own exit, without any profiler; fork handlers still run inside fork()
        if(p == 0) _exit(0);
        int    status = -1, done = 0;
        double t0 = now_s();
        while(now_s() - t0 < 20)
        {
            if(waitpid(p, &status, WNOHANG) == p) { done = 1; break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if(!done) kill(p, SIGKILL), waitpid(p, &status, 0);
        reply("ok=%d exited=%d exit_ms=%.0f", done, done, 1e3 * (now_s() - t0));
    }
    else if(cmd == "status")
    {
        char kq[96];
        snprintf(kq, sizeof(kq), "/sys/class/kfd/kfd/proc/%d/queues", getpid());
        std::string rss = proc_field("VmRSS:");
        long        rss_kb = atol(rss.c_str());
        reply("ok=1 threads=%d rss_kb=%ld kfd_queues=%d attach_thread=%d sigcgt=%s", count_dir("/proc/self/task"), rss_kb,
              count_dir(kq), attach_thread_present(), proc_field("SigCgt:").c_str());
    }
    else reply("ok=0 error=unknown_command");
}

// Releases every HIP resource the commands made (streams, buffers) before the process exits; returns the failed calls.
static int release_all()
{
    if(!g_init) return 0;
    int errors = 0;
    errors += hipDeviceSynchronize() != hipSuccess;
    for(auto s : g_new_streams)
        errors += hipStreamDestroy(s) != hipSuccess;
    g_new_streams.clear();
    for(auto s : {s_long, s_host, s_cap, s_copy})
        errors += hipStreamDestroy(s) != hipSuccess;
    for(auto& c : g_c)
        errors += hipFree(c) != hipSuccess;
    if(g_dbuf) errors += hipFree(g_dbuf) != hipSuccess;
    if(g_hbuf) errors += hipHostFree(g_hbuf) != hipSuccess;
    g_dbuf = g_hbuf = nullptr;
    g_init = false;
    return errors;
}

// PROFILER_TEST_SEGV_BT=1: print a backtrace on SIGSEGV/SIGBUS (gdb cannot attach while a profiler holds the process).
static void segv_bt(int sig)
{
    void* f[64];
    int   n = backtrace(f, 64);
    dprintf(2, "SEGV_BT signal %d, %d frames\n", sig, n);
    backtrace_symbols_fd(f, n, 2);
    signal(sig, SIG_DFL);
    raise(sig);
}

int main(int argc, char** argv)
{
    if(argc > 1 && strcmp(argv[1], "child") == 0) return child_main();
    if(getenv("PROFILER_TEST_SEGV_BT"))
    {
        signal(SIGSEGV, segv_bt);
        signal(SIGBUS, segv_bt);
    }
    char self[4096] = {};
    if(readlink("/proc/self/exe", self, sizeof(self) - 1) <= 0) strcpy(self, argv[0]);
    printf("READY pid=%d\n", getpid());
    fflush(stdout);
    char line[4096];
    while(fgets(line, sizeof(line), stdin))
    {
        std::string l(line);
        while(!l.empty() && (l.back() == '\n' || l.back() == '\r'))
            l.pop_back();
        if(l.empty()) continue;
        if(l == "exit")
        {
            g_cmd = "exit";
            stop_bg();
            reply("ok=1 release_errors=%d", release_all());
            return 0;
        }
        handle(l, self);
    }
    stop_bg();
    release_all();
    return 0;
}
