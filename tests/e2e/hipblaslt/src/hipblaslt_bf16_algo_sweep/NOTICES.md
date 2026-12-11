# Notices and Attributions

The sources in this directory build the `hipblaslt_bf16_algo_sweep_test` program used by
`tests/e2e/hipblaslt/test_hipblaslt_bf16_algo_sweep.py`. They are part of the parent
[ROCm/rocm-tests](https://github.com/ROCm/rocm-tests) repository and are governed by its MIT
license, except for the third-party component listed below, which keeps its own license.

---

## Third-Party Component

### `common/common_utils.hpp` (BSD 3-Clause)

`common/common_utils.hpp` is derived from the test utilities of the CUB library
([NVIDIA/cub](https://github.com/NVIDIA/cub), now developed in
[NVIDIA/cccl](https://github.com/NVIDIA/cccl)) and carries AMD modifications. This directory
keeps only the `HVector` host/device buffer helper that the program uses. The original
copyright and license notice is retained verbatim at the top of the file and is reproduced here.

- **Original work:** Copyright (c) 2011, Duane Merrill; Copyright (c) 2011-2018, NVIDIA CORPORATION.
- **Modifications:** Copyright (c) 2021-2023, Advanced Micro Devices, Inc.
- **License:** BSD 3-Clause License

```
Copyright (c) 2011, Duane Merrill.  All rights reserved.
Copyright (c) 2011-2018, NVIDIA CORPORATION.  All rights reserved.
Modifications Copyright (c) 2021-2023, Advanced Micro Devices, Inc.  All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in the
      documentation and/or other materials provided with the distribution.
    * Neither the name of the NVIDIA CORPORATION nor the
      names of its contributors may be used to endorse or promote products
      derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL NVIDIA CORPORATION BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

Any redistribution of `common/common_utils.hpp`, or of a binary built from it, must retain the
notice above.

---

## First-Party Sources

`hipblaslt_test.cc`, `common/common.h`, `common/common.cc`, `common/hipblaslt_gemm.hpp` and
`CMakeLists.txt` are original AMD-authored test code, Copyright Advanced Micro Devices, Inc.,
licensed under the MIT License.

## Runtime Dependencies

The program links hipBLASLt, hipBLAS and the HIP runtime from the ROCm installation under test.
None of these libraries are distributed by this repository; each keeps the license shipped with
the ROCm installation.
