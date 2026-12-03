# Notices and Attributions

The end-to-end test scripts in this directory are part of the parent repository
([ROCm/rocm-tests](https://github.com/ROCm/rocm-tests)) and are governed by its
primary MIT license.

The test framework and test wrapper code (`conftest.py`, `test_*.py`) are
original AMD-authored code for rocm-tests. The GPU kernel source
(`v_dot4_i32_i8_signed_semantics.hip`) and build configuration (`CMakeLists.txt`)
are adapted from the AIGQA-Tests repository.

---

## Third-Party Source Attribution

### v_dot4_i32_i8_signed_semantics Test Suite

The GPU kernel implementation (`tests/e2e/isa_v_dot4_i32_i8/src/v_dot4_i32_i8_signed_semantics/v_dot4_i32_i8_signed_semantics.hip`)
and associated CMake build configuration are derived from the AIGQA-Tests repository
([AMD-ROCm-Internal/AIGQA-Tests](https://github.com/AMD-ROCm-Internal/AIGQA-Tests),
branch `AISQA-9133`).

- **Purpose:** Regression test for AISQA-9133 (v_dot4_i32_i8 ISA instruction signed-semantics fix)
- **Source:** `test_contents/cust_defect_tests/v_dot4_i32_i8_signed_semantics/`
- **Copyright:** Copyright Advanced Micro Devices, Inc.
- **License:** MIT

The kernel exercises five test cases that validate the fix for an ISA defect where
the v_dot4_i32_i8 instruction on GFX11+ was not correctly aliased to v_dot4_i32_iu8
with negative-lo form, causing signed int8 inputs to be incorrectly treated as unsigned.

---

## Adaptation Notes

- **CMakeLists.txt:** Adapted to remove Windows-specific conditional logic
  (rocm-tests uses cmake_executor for platform-agnostic handling).
- **v_dot4_i32_i8_signed_semantics.hip:** No changes; built as-is with HIP language mode.
- **conftest.py:** Original rocm-tests integration wrapper using cmake_build_dir fixture.
- **test_v_dot4_i32_i8_signed_semantics.py:** Original rocm-tests parametrized test wrapper.

---

## First-Party Test Code

`conftest.py` and `test_v_dot4_i32_i8_signed_semantics.py` are original AMD-authored code
for rocm-tests, copyright Advanced Micro Devices, Inc., licensed under the MIT License
(the same license as the parent repository). They wrap the AIGQA-Tests kernel source
to integrate it into the rocm-tests framework and CI/CD pipeline.

---

## Redistribution Guidance

If a release, container image, or artifact bundle includes this test area, include
this `NOTICES.md` with the distributed material to retain proper attribution.

---

*This file is provided for compliance with the attribution clauses of this module's
dependencies. It is an engineering-compliance summary, not legal advice; final
sign-off for any product distribution should come from AMD OSS/legal review.*
