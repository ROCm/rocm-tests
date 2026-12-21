// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Child processes under rocprofv3: which children get profiled?
//   mp_children <case> [path_to_self]
// cases:
//   exec           parent runs 10 `parent_kernel`, then posix_spawns 2 children (`worker`) with its env
//   exec_noenv     same, children get a scrubbed env (PATH, LD_LIBRARY_PATH, ROCR_VISIBLE_DEVICES and the
//                  platform settings below; no profiler variables)
//   exec_exit      same as exec, children end with _exit() instead of returning from main
//   fork_clean     parent never touches HIP; fork 2 children that run kernels (no exec)
//   fork_after_hip parent runs 10 kernels, then forks 2 children that try to run kernels (unsupported)
//   worker [exit]  child body: 100 `child_kernel` launches, prints its pid
// Each child prints "CHILD pid=<pid> kernels=<n>" (kernels < 0: a HIP call failed in the child); the parent prints
// "PARENT reaped pid=<pid> status=<exit status, or -signal>" for each child it waited for.
// A child that cannot be started prints "PARENT spawn_failed error=<errno text>" or "PARENT fork_failed ..." and
// the parent exits 3 (fewer children than the case needs); otherwise the parent exits 0.
#include <hip/hip_runtime.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern char** environ;

static int g_start_failed = 0;

__global__ void parent_kernel(int* p) { if (threadIdx.x == 0) atomicAdd(p, 1); }
__global__ void child_kernel(int* p) { if (threadIdx.x == 0) atomicAdd(p, 1); }

static int run_kernels(bool child, int n) {
  int* d = nullptr;
  if (hipMalloc(&d, sizeof(int)) != hipSuccess) return -1;
  if (hipMemset(d, 0, sizeof(int)) != hipSuccess) return -2;
  for (int i = 0; i < n; ++i) {
    if (child) hipLaunchKernelGGL(child_kernel, dim3(1), dim3(64), 0, 0, d);
    else hipLaunchKernelGGL(parent_kernel, dim3(1), dim3(64), 0, 0, d);
  }
  if (hipGetLastError() != hipSuccess) return -5;
  if (hipDeviceSynchronize() != hipSuccess) return -3;
  int c = 0;
  if (hipMemcpy(&c, d, sizeof(int), hipMemcpyDeviceToHost) != hipSuccess) return -4;
  (void) hipFree(d);
  return c;
}

static int worker(bool use_exit) {
  int c = run_kernels(true, 100);
  std::printf("CHILD pid=%d kernels=%d\n", getpid(), c);
  std::fflush(stdout);
  if (use_exit) _exit(c == 100 ? 0 : 1);
  return c == 100 ? 0 : 1;
}

static void spawn_children(const char* self, bool scrub, bool use_exit) {
  std::vector<pid_t> pids;
  for (int i = 0; i < 2; ++i) {
    const char* argv_c[] = {self, "worker", use_exit ? "exit" : "ret", nullptr};
    std::vector<std::string> envs;
    std::vector<char*> envp;
    if (scrub) {
      // DEBUG_CLR_AQL_DEV_QUEUE=0 is required for any HIP process on some MI300A nodes.
      for (const char* k : {"PATH", "LD_LIBRARY_PATH", "ROCR_VISIBLE_DEVICES", "HSA_DISABLE_COREDUMP_ON_EXCEPTION",
                            "DEBUG_CLR_AQL_DEV_QUEUE"})
        if (const char* v = std::getenv(k)) envs.push_back(std::string(k) + "=" + v);
      for (auto& e : envs) envp.push_back(e.data());
      envp.push_back(nullptr);
    }
    pid_t pid;
    std::fflush(stdout);
    int rc = posix_spawn(&pid, self, nullptr, nullptr, const_cast<char**>(argv_c), scrub ? envp.data() : environ);
    if (rc == 0) {
      pids.push_back(pid);
    } else {
      std::printf("PARENT spawn_failed error=%s\n", std::strerror(rc));
      ++g_start_failed;
    }
  }
  for (pid_t p : pids) {
    int st = 0;
    if (waitpid(p, &st, 0) != p) {
      std::printf("PARENT waitpid_failed pid=%d error=%s\n", p, std::strerror(errno));
      ++g_start_failed;
      continue;
    }
    std::printf("PARENT reaped pid=%d status=%d\n", p, WIFEXITED(st) ? WEXITSTATUS(st) : -WTERMSIG(st));
  }
}

static void fork_children(bool parent_used_hip) {
  std::vector<pid_t> pids;
  for (int i = 0; i < 2; ++i) {
    std::fflush(stdout);
    pid_t pid = fork();
    if (pid < 0) {
      std::printf("PARENT fork_failed error=%s\n", std::strerror(errno));
      ++g_start_failed;
      continue;
    }
    if (pid == 0) {
      int c = run_kernels(true, 100);
      std::printf("CHILD pid=%d kernels=%d (forked, parent_used_hip=%d)\n", getpid(), c, parent_used_hip);
      std::fflush(stdout);
      std::exit(c == 100 ? 0 : 1);
    }
    pids.push_back(pid);
  }
  for (pid_t p : pids) {
    int st = 0;
    if (waitpid(p, &st, 0) != p) {
      std::printf("PARENT waitpid_failed pid=%d error=%s\n", p, std::strerror(errno));
      ++g_start_failed;
      continue;
    }
    std::printf("PARENT reaped pid=%d status=%d\n", p, WIFEXITED(st) ? WEXITSTATUS(st) : -WTERMSIG(st));
  }
}

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  std::string c = argv[1];
  const char* self = "/proc/self/exe";
  char buf[4096];
  ssize_t n = readlink(self, buf, sizeof(buf) - 1);
  if (n > 0) { buf[n] = 0; self = buf; }
  if (c == "worker") return worker(argc > 2 && std::strcmp(argv[2], "exit") == 0);
  std::printf("PARENT pid=%d case=%s\n", getpid(), c.c_str());
  if (c == "exec" || c == "exec_noenv" || c == "exec_exit") {
    std::printf("PARENT kernels=%d\n", run_kernels(false, 10));
    spawn_children(self, c == "exec_noenv", c == "exec_exit");
  } else if (c == "fork_clean") {
    fork_children(false);
  } else if (c == "fork_after_hip") {
    std::printf("PARENT kernels=%d\n", run_kernels(false, 10));
    fork_children(true);
  }
  return g_start_failed ? 3 : 0;
}
