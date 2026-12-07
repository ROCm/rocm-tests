// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// hip_runtime_version.cpp -- Print hipRuntimeGetVersion() and the HIP_VERSION
// of the headers it was compiled against.

#include <hip/hip_runtime.h>
#include <stdio.h>

int main() {
  int version = 0;
  const hipError_t rc = hipRuntimeGetVersion(&version);
  printf("hipRuntimeGetVersion: rc=%d, version=%d\n", rc, version);
  printf("HIP_VERSION: %d major=%d minor=%d patch=%d\n", HIP_VERSION, HIP_VERSION_MAJOR,
         HIP_VERSION_MINOR, HIP_VERSION_PATCH);
  return rc == hipSuccess ? 0 : 1;
}
