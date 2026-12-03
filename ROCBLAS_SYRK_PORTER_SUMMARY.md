# rocBLAS SYRK Triangle Isolation Test Suite - Porting Summary

**Ticket:** AITESTAUTO-8676 / AISQA-10237  
**Branch:** `users/ashgopal/rocblas_syrk_triangle_isolation`  
**Date:** 2026-12-03  
**Status:** ✅ **COMPLETE**

---

## What Was Ported

A comprehensive rocBLAS SYRK/HERK memory isolation test suite from the private AMD AIGQA-Tests repository has been successfully ported into the rocm-tests framework as a community-maintained test area.

### Source
- **Original location:** `C:\codebase\git\rocmtest_aisqatest\AIGQA-Tests\test_contents\cust_defect_tests\rocblas_syrk_triangle_isolation`
- **Upstream ticket:** [AISQA-10237](https://amd-hub.atlassian.net/browse/AISQA-10237)
- **GitHub issue:** [rocm-libraries #6671](https://github.com/ROCm/rocm-libraries/issues/6671)

### Target
- **New location:** `tests/e2e/community/`
- **Subdirectory:** Organized in dedicated subfolder to allow future community tests

---

## Test Suite Overview

### 9 Test Cases (TC-1 through TC-9)

| Test | Purpose | Category | Requires rocSOLVER | Duration |
|------|---------|----------|-------------------|----------|
| **TC-1** | Customer reproducer: concurrent overlapping SYRK | Critical | No | <1s |
| **TC-2** | Canary triangle: sentinel verification (100+ cases) | Critical | No | 10-30s |
| **TC-3** | Threshold boundary: k=499 vs k≥500 parity | Critical | No | 5-15s |
| **TC-4** | Path parity: GEMM-based vs triangle kernel | Validation | No | <2s |
| **TC-5** | Workspace integrity: no stale data leakage | Validation | No | 2-5s |
| **TC-6** | rocSOLVER Cholesky with large-k SYRK | Integration | **Yes** | 5-10s |
| **TC-7** | Concurrent stress: 100 iterations (up to 20 min) | Stress | No | 10-20s |
| **TC-8** | Batched variants: batch and strided-batch SYRK/HERK | Validation | No | 20-40s |
| **TC-9** | rocALUTION upstream solver chain | Integration | **Yes** | 5-10s |

---

## Directory Structure

```
tests/e2e/community/
├── __init__.py
├── conftest.py                                 (CMake build fixtures)
├── test_rocblas_syrk_triangle_isolation.py     (9 pytest test functions)
└── src/
    ├── CMakeLists.txt
    ├── syrk_common.h + syrk_common.cpp
    └── tc1-tc9 test case sources
```

---

## Framework Integration

### Markers
- **Auto-injected:** `hw.gpu`, `layer.math_lib`, `ci.nightly`, `e2e.stack`, `os.linux`
- **Explicit:** `@pytest.mark.runtime.fast` (TC-1–6, TC-8), `@pytest.mark.runtime.soak` (TC-7)

### Key Fixtures
- `rocblas_syrk_build_dir()` — CMake build via `cmake_build_dir()`
- `tc1_customer_reproducer_binary`, ... (9 binary fixtures)
- `rocblas_syrk_has_rocsolver()` — rocSOLVER detection

### Test Pattern
```python
@pytest.mark.runtime.fast
def test_tc1_customer_reproducer(target_executor, ld_path: dict, tc1_customer_reproducer_binary: str):
    result = target_executor.run(f"env LD_LIBRARY_PATH={ld_path['LD_LIBRARY_PATH']} {tc1_customer_reproducer_binary}")
    assert result.ok
    assert "PASSED" in result.stdout
```

---

## Code Quality

✅ MIT headers on all files  
✅ Porting metadata in docstrings  
✅ CMakeLists.txt paths fixed for rocm-tests context  
✅ All original test logic preserved (no tolerance changes)  
✅ Shell scripts removed (replaced by pytest + fixtures)  
✅ Manual GPU management removed (auto-injected by `target_executor`)  
✅ Framework conventions followed (markers, fixtures, builder patterns)  
✅ rocSOLVER dependency handled gracefully via `pytest.skip()`  

---

## Validation Commands

```bash
# Collect tests (no GPU)
pytest tests/e2e/community/ --collect-only -q --no-gpu

# DryRun (synthetic executor)
pytest tests/e2e/community/ --no-gpu -v

# Full GPU tests
pytest tests/e2e/community/ -v --rock-dir=/opt/rocm-7.2.1

# rocSOLVER-enabled tests
pytest tests/e2e/community/ -k "tc6 or tc9" -v --rock-dir=/opt/rocm-7.2.1

# Fast subset (PR gate)
pytest tests/e2e/community/ -k "tc1 or tc2 or tc3" -v --no-gpu

# Stress test (nightly)
pytest tests/e2e/community/test_rocblas_syrk_triangle_isolation.py::test_tc7_concurrent_stress -v --rock-dir=/opt/rocm-7.2.1
```

---

## References

- **Automation ticket:** AITESTAUTO-8676
- **Original defect:** AISQA-10237
- **GitHub issue:** https://github.com/ROCm/rocm-libraries/issues/6671
- **rocBLAS docs:** https://rocblas.readthedocs.io/

---

✅ **Porting complete and ready for review.**
