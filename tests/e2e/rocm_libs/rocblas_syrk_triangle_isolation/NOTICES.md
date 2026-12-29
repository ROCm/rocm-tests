# Notices and Attributions

The end-to-end test scripts in this directory are part of the parent repository
([ROCm/rocm-tests](https://github.com/ROCm/rocm-tests)) and are governed by its
primary MIT license.

---

## Third-Party Runtime Dependencies

### 1. ROCm runtime and math libraries

Binaries built in this directory link against the HIP runtime, rocBLAS, and
optionally rocSOLVER (for the two Cholesky tests) from the ROCm installation on the
target host. None of these libraries are distributed by this repository; each
retains the license terms shipped with the ROCm installation.

- **rocBLAS:** https://github.com/ROCm/rocm-libraries (MIT License)
- **rocSOLVER:** https://github.com/ROCm/rocm-libraries (MIT License)

---

## First-Party Test Code

All sources under `tests/e2e/rocm_libs/rocblas_syrk_triangle_isolation/` are
original AMD-authored code, copyright Advanced Micro Devices, Inc., licensed
under the MIT License (the same license as the parent repository). They are
committed to this repository rather than fetched at runtime.

---

*This file is provided for compliance with the attribution clauses of the external
dependencies used by this module. It is an engineering-compliance summary, not
legal advice; final sign-off for any product distribution should come from AMD
OSS/legal review. For questions about licensing, consult the upstream repository
linked above.*
