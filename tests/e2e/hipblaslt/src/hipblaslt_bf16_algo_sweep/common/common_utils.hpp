/******************************************************************************
 * Copyright (c) 2011, Duane Merrill.  All rights reserved.
 * Copyright (c) 2011-2018, NVIDIA CORPORATION.  All rights reserved.
 * Modifications Copyright (c) 2021-2023, Advanced Micro Devices, Inc.  All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *     * Redistributions of source code must retain the above copyright
 *       notice, this list of conditions and the following disclaimer.
 *     * Redistributions in binary form must reproduce the above copyright
 *       notice, this list of conditions and the following disclaimer in the
 *       documentation and/or other materials provided with the distribution.
 *     * Neither the name of the NVIDIA CORPORATION nor the
 *       names of its contributors may be used to endorse or promote products
 *       derived from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL NVIDIA CORPORATION BE LIABLE FOR ANY
 * DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 * LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
 * ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 ******************************************************************************/

#ifndef COMMON_UTILS_HPP
#define COMMON_UTILS_HPP 1

#include <vector>
#include <cmath>
#include <chrono>
#include <iostream>
#include <memory.h>
#include "common/common.h"

template < class NT >
struct HVector : std::vector< NT > {

   using Base = std::vector< NT >;

   HVector() = default;

   HVector(const HVector&) = delete;
   HVector& operator=(const HVector&) = delete;

   HVector(HVector&& rhs) noexcept : Base(std::move(rhs)) {
     devPtr = rhs.devPtr;
     rhs.devPtr = nullptr;
   }

   HVector& operator=(HVector&& rhs) noexcept {
     rhs.swap(*this);
     return *this;
   }

   void swap(HVector& lhs) noexcept {
     std::swap(devPtr, lhs.devPtr);
     Base::swap(lhs);
   }

   explicit HVector(std::initializer_list< NT > l, bool useUncachedMem = false) : Base(l) {
#if COMPILE_FOR_ROCM
     CHK(hipExtMallocWithFlags((void**)&devPtr, l.size()*sizeof(NT),
            useUncachedMem ? hipDeviceMallocUncached : hipDeviceMallocDefault));
#else
     CHK(cudaMalloc((void**)&devPtr, l.size()*sizeof(NT)));
#endif
   }
   HVector(size_t N, bool allocHost = true, bool useUncachedMem = false) {
     if (allocHost) {
        Base::resize(N);
     }
#if COMPILE_FOR_ROCM
     CHK(hipExtMallocWithFlags((void**)&devPtr, N*sizeof(NT),
            useUncachedMem ? hipDeviceMallocUncached : hipDeviceMallocDefault));
#else
     CHK(cudaMalloc((void**)&devPtr, N*sizeof(NT)));
#endif
   }
   void copyHToD() {
      //if (Base::empty()) throw std::runtime_error("copyHToD empty!");
      CHK(cudaMemcpy(devPtr, this->data(), this->size()*sizeof(NT), cudaMemcpyHostToDevice))
   }
   void copyDToH() {
      //if (Base::empty()) throw std::runtime_error("copyDToH empty!");
      CHK(cudaMemcpy(this->data(), devPtr, this->size()*sizeof(NT), cudaMemcpyDeviceToHost))
   }
   ~HVector() {
      if(devPtr) {
        (void)cudaFree(devPtr);
      }
   }
   NT *devPtr = nullptr;
};

#endif // COMMON_UTILS_HPP
