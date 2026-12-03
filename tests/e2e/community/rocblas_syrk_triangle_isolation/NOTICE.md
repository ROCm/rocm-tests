# NOTICE - rocBLAS SYRK Triangle Isolation Test Suite

## Copyright and Licensing

**Copyright © Advanced Micro Devices, Inc.**

This source code is licensed under the MIT License (SPDX-License-Identifier: MIT).

See LICENSE file in the repository root for complete license text.

---

## Attribution

This test suite was ported to the rocm-tests framework from the **AMD AIGQA-Tests** private repository.

### Original Development
- **Analysis:** Lanka, Phaneendr-kumar (Phani), Gopalakrishnan (Ashok)
- **Test Suite:** AIGQA-Tests team (AMD)
- **Original Ticket:** [AISQA-10237](https://amd.atlassian.net/browse/AISQA-10237)
- **GitHub Issue:** [rocm-libraries #6671](https://github.com/ROCm/rocm-libraries/issues/6671)

### Porting to rocm-tests
- **Automation Ticket:** [AITESTAUTO-8676](https://amd.atlassian.net/browse/AITESTAUTO-8676)
- **Framework Integration:** rocm-tests framework (rocm-tests team)
- **Date:** 2026-12-03

---

## Acknowledgments

- **rocBLAS Team:** For implementing the fix to the triangle isolation violation (ROCm 7.0+)
- **rocSOLVER Team:** For integration testing support
- **rocm-tests Framework:** For the pytest-based end-to-end test infrastructure

---

## Component Versions

**Tested Against:**
- ROCm: 7.2.1+
- rocBLAS: included in ROCm
- rocSOLVER: optional (for TC-6 and TC-9)
- HIP: included in ROCm
- CMake: 3.16+

**GPUs Supported:**
- gfx90a (MI200 series)
- gfx942 (MI300 series)
- gfx1200 (RDNA3)
- Other rocBLAS-compatible GPUs

---

## References

- **rocBLAS Documentation:** https://rocblas.readthedocs.io/
- **rocSOLVER Documentation:** https://rocsolver.readthedocs.io/
- **rocm-tests Framework:** `CLAUDE.md` (repository root)
- **Original AIGQA-Tests:** AMD internal repository (not public)

---

## End of Notice

For questions or issues related to this ported test suite, please refer to:
1. The README.md in this directory
2. The rocm-tests CLAUDE.md framework documentation
3. The original GitHub issue: https://github.com/ROCm/rocm-libraries/issues/6671
