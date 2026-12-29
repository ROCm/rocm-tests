// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// A process takes a GPU memory fault and is killed while the driver is delivering that
// fault to it. The driver must stay usable: killed processes are reaped and a fresh GPU
// process can start and exit.
//
// The parent never touches the GPU. It keeps `procs` children alive; each child initialises HIP,
// tells the parent it is about to fault, launches a kernel that writes outside its buffer, and
// the parent SIGKILLs it after a random delay of 0..max_delay_us. After every batch a probe
// child initialises HIP and exits. If a killed child or the probe is not reaped within
// `reap_secs`, the driver is hung: print HANG and exit 3 immediately.
//
// usage: fault_exit_race <seconds> [procs=8] [max_delay_us=30000] [reap_secs=20]
// exit: 0 no hang in the given time, 3 hang detected, 2 setup error.
#include <hip/hip_runtime.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

__global__ void stray_write(uint32_t* p, size_t stride, size_t n) {
  size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i < n) p[i * stride] = 0xDEADBEEFu;
}

// Children must not keep the parent's stdout/stderr open: a child stuck in the kernel would
// otherwise hold the pipe and block whoever is reading this program's output.
static void detach_output() {
  int nul = open("/dev/null", O_WRONLY);
  if (nul >= 0) { dup2(nul, 1); dup2(nul, 2); close(nul); }
}

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

[[noreturn]] static void child_fault(int ready_fd) {
  detach_output();
  if (hipInit(0) != hipSuccess || hipSetDevice(0) != hipSuccess) _exit(2);
  uint32_t* d = nullptr;
  if (hipMalloc(&d, 1u << 20) != hipSuccess) _exit(2);
  char b = 1; (void)!write(ready_fd, &b, 1);
  for (;;) {  // keep faulting until killed
    hipLaunchKernelGGL(stray_write, dim3(4), dim3(256), 0, 0, d, static_cast<size_t>(16384), static_cast<size_t>(1024));
    hipDeviceSynchronize();
  }
}

[[noreturn]] static void child_probe() {
  detach_output();
  if (hipInit(0) != hipSuccess || hipSetDevice(0) != hipSuccess) _exit(2);
  void* d = nullptr; hipMalloc(&d, 1u << 20); hipFree(d);
  _exit(0);
}

// Wait for pid to be reaped; false if it does not go away within secs.
static bool reap(pid_t pid, double secs) {
  const double end = now() + secs;
  while (now() < end) { int st; if (waitpid(pid, &st, WNOHANG) == pid) return true; usleep(2000); }
  return false;
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  const double seconds = argc > 1 ? atof(argv[1]) : 60;
  const int procs = argc > 2 ? atoi(argv[2]) : 8;
  const int max_delay_us = argc > 3 ? atoi(argv[3]) : 30000;
  const double reap_secs = argc > 4 ? atof(argv[4]) : 20;
  std::mt19937 rng(12345);
  const double start = now(); long killed = 0, batches = 0, not_ready = 0;
  while (now() - start < seconds) {
    struct C { pid_t pid; int fd; };
    std::vector<C> kids;
    for (int i = 0; i < procs; ++i) {
      int fds[2]; if (pipe(fds) != 0) { std::perror("pipe"); return 2; }
      pid_t p = fork();
      if (p < 0) { std::perror("fork"); return 2; }
      if (p == 0) { close(fds[0]); child_fault(fds[1]); }
      close(fds[1]); kids.push_back({p, fds[0]});
    }
    for (auto& k : kids) {
      // wait (up to 30 s) until the child says it is about to fault
      fd_set s; FD_ZERO(&s); FD_SET(k.fd, &s); timeval tv{30, 0}; char b;
      if (select(k.fd + 1, &s, nullptr, nullptr, &tv) <= 0 || read(k.fd, &b, 1) != 1) ++not_ready;
      usleep(rng() % (max_delay_us + 1));
      kill(k.pid, SIGKILL); close(k.fd); ++killed;
    }
    for (auto& k : kids) {
      if (!reap(k.pid, reap_secs)) {
        std::printf("HANG: killed process %d was not reaped within %.0f s (after %ld kills, %.0f s)\n", (int)k.pid, reap_secs, killed, now() - start);
        return 3;
      }
    }
    pid_t pr = fork();
    if (pr == 0) child_probe();
    if (!reap(pr, reap_secs)) {
      std::printf("HANG: a fresh GPU process %d did not exit within %.0f s (after %ld kills, %.0f s)\n", (int)pr, reap_secs, killed, now() - start);
      return 3;
    }
    if (++batches % 50 == 0) std::printf("... %ld kills, %.0f s, no hang\n", killed, now() - start);
  }
  std::printf("NO_HANG: %ld faulting processes killed in %.0f s (%ld never reported ready)\n", killed, now() - start, not_ready);
  return 0;
}
