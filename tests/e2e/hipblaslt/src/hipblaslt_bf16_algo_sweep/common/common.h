// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef PLAYGROUND_COMMON_H
#define PLAYGROUND_COMMON_H 1

#include <stdint.h>
#include <stdarg.h>
#include <limits>
#include <vector>
#include <stdexcept>
#include <random>
#include <sstream>

#if COMPILE_FOR_ROCM
#include <hip/hip_runtime.h>
// CHK and HVector are written against the CUDA runtime names.
#define cudaFree hipFree
#define cudaMemcpy hipMemcpy
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaSuccess hipSuccess
#define cudaGetErrorString hipGetErrorString
#else
#include <cuda_runtime.h>
#endif

struct XLogMessage : public std::basic_ostringstream<char> {
  XLogMessage(const char* fname, int line, int severity);
  ~XLogMessage();
private:
  const char *fname_;
  int line_;
};

#define VLOG(severity) XLogMessage(__FILE__, __LINE__, severity)

#define CHK(x) if(auto res = (x); res != cudaSuccess) { \
  ThrowError<256>(#x " failed with: '%s'(%d) at %s:%d\n", cudaGetErrorString(res),  \
                res, __FILE__, __LINE__); \
}

template < uint32_t SZ = 256 >
[[noreturn]] void ThrowError(const char *fmt, ...) {
  static char buf[SZ];
  va_list args;
  va_start (args, fmt);
  vsnprintf(buf, SZ-1, fmt, args);
  va_end (args);
  throw std::runtime_error(buf);
}

template < class T >
void initRange(T *ptr, double start, double step, size_t n)
{
  for(size_t i = 0; i < n; i++) {
    *ptr++ = static_cast< T >(start + i*step);
  }
}

#endif // PLAYGROUND_COMMON_H
