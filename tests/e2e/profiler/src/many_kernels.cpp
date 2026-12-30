// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// NK distinct kernels: their registration (__hipRegisterFunction, at program start, before main) makes NK HIP
// compiler API records in the parent before it forks, as a large GPU library (for example PyTorch) does at import.
#include <hip/hip_runtime.h>
#include <utility>
#ifndef NK
#define NK 4096
#endif

template <int I> __global__ void reg_kernel(int* p) { p[I % 64] = I; }

template <int... I> static void* const* make_table(std::integer_sequence<int, I...>)
{
    static void* const table[] = {reinterpret_cast<void*>(&reg_kernel<I>)...};
    return table;
}

int registered_kernel_count()
{
    void* const* t = make_table(std::make_integer_sequence<int, NK>{});
    return t[NK - 1] != nullptr ? NK : 0;
}
