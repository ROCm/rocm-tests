# rocBLAS SYRK Triangle Isolation Test Suite

**Ticket:** [AITESTAUTO-8676](https://amd.atlassian.net/browse/AITESTAUTO-8676) | [AISQA-10237](https://amd.atlassian.net/browse/AISQA-10237)  
**GitHub Issue:** [rocm-libraries #6671](https://github.com/ROCm/rocm-libraries/issues/6671)  
**Component:** rocBLAS (`rocblas_ssyrk`, `rocblas_dsyrk`, SYRK/HERK family)  
**Fix Status:** ROCm 7.0+ (verified ROCm 7.2.1+)

---

## Overview

This is a **rocm-tests framework-integrated** port of the rocBLAS SYRK triangle isolation test suite. It validates that rocBLAS SYRK/HERK operations maintain **memory isolation** when using overlapping triangular views under concurrent multi-stream execution.

The original defect (AISQA-10237) was triggered at `k >= 500` (dispatch threshold), where rocBLAS's GEMM-based optimization path saved and restored the unselected triangle, breaking isolation under concurrent operations.

---

## Quick Start

### Run All Tests

```bash
# Collect tests (no GPU, syntax check)
pytest tests/e2e/community/rocblas_syrk_triangle_isolation/ --collect-only -q --no-gpu

# DryRun mode (synthetic executor, no GPU)
pytest tests/e2e/community/rocblas_syrk_triangle_isolation/ --no-gpu -v

# Full GPU tests (requires ROCm 7.2.1+ with rocBLAS)
pytest tests/e2e/community/rocblas_syrk_triangle_isolation/ -v --rock-dir=/opt/rocm-7.2.1

# Fast subset - Critical tests only (TC-1, TC-2, TC-3)
pytest tests/e2e/community/rocblas_syrk_triangle_isolation/ -k "tc1 or tc2 or tc3" -v --no-gpu

# rocSOLVER-enabled tests (requires librocsolver-dev)
pytest tests/e2e/community/rocblas_syrk_triangle_isolation/ -k "tc6 or tc9" -v --rock-dir=/opt/rocm-7.2.1

# Stress test (nightly, up to 20 minutes)
pytest tests/e2e/community/rocblas_syrk_triangle_isolation/test_rocblas_syrk_triangle_isolation.py::test_tc7_concurrent_stress -v --rock-dir=/opt/rocm-7.2.1
```

---

## Test Suite: 9 Test Cases

### Critical Tests (Must Pass)

| Test | Purpose | File | Duration |
|------|---------|------|----------|
| **TC-1** | Customer reproducer: concurrent overlapping SYRK on shared allocation | `tc1_customer_reproducer.cpp` | <1s |
| **TC-2** | Canary triangle: sentinel verification across 100+ parameter combinations | `tc2_canary_triangle_test.cpp` | 10-30s |
| **TC-3** | Threshold boundary: k=499 (pre-threshold) vs k≥500 (GEMM-based) parity | `tc3_threshold_boundary_sweep.cpp` | 5-15s |

### Validation Tests

| Test | Purpose | File | Duration |
|------|---------|------|----------|
| **TC-4** | Path parity: GEMM-based vs triangle kernel paths | `tc4_path_parity_test.cpp` | <2s |
| **TC-5** | Workspace integrity: repeated SYRK calls don't leak stale workspace values | `tc5_workspace_integrity.cpp` | 2-5s |
| **TC-7** | Concurrent stress: 100 iterations with varied stream scheduling order | `tc7_concurrent_stress.cpp` | 10-20s (up to 1000 iter: 100-200s) |
| **TC-8** | Batched variants: batch and strided-batch SYRK/HERK isolation | `tc8_batched_variants.cpp` | 20-40s |

### Optional Integration Tests (Require rocSOLVER)

| Test | Purpose | File | Duration | Requires |
|------|---------|------|----------|----------|
| **TC-6** | rocSOLVER Cholesky factorization with large intermediate k in SYRK | `tc6_rocSolver_cholesky_large_k.cpp` | 5-10s | rocSOLVER |
| **TC-9** | rocALUTION solver chain: Cholesky + solve using SYRK | `tc9_rocALUTION_upstream.cpp` | 5-10s | rocSOLVER |

---

## Directory Structure

```
tests/e2e/community/rocblas_syrk_triangle_isolation/
├── README.md                                    (this file)
├── NOTICE.md                                    (copyright & licensing)
├── __init__.py                                  (pytest module marker)
├── conftest.py                                  (rocm-tests fixtures & CMake build)
├── test_rocblas_syrk_triangle_isolation.py      (9 pytest test functions)
└── src/
    ├── CMakeLists.txt                           (rocBLAS SYRK build configuration)
    ├── syrk_common.h                            (shared utility library header)
    ├── syrk_common.cpp                          (shared utility library implementation)
    ├── tc1_customer_reproducer.cpp
    ├── tc2_canary_triangle_test.cpp
    ├── tc3_threshold_boundary_sweep.cpp
    ├── tc4_path_parity_test.cpp
    ├── tc5_workspace_integrity.cpp
    ├── tc6_rocSolver_cholesky_large_k.cpp       (optional, requires rocSOLVER)
    ├── tc7_concurrent_stress.cpp
    ├── tc8_batched_variants.cpp
    └── tc9_rocALUTION_upstream.cpp              (optional, requires rocSOLVER)
```

---

## Framework Integration

### Markers

**Auto-injected by CATEGORY_PROFILES:**
- `hw.gpu` — GPU required for all tests
- `layer.math_lib` — rocBLAS SYRK/HERK numerics
- `ci.nightly` — Nightly CI tier (full suite + stress tests)
- `e2e.stack` — Full ROCm stack validation
- `os.linux` — Linux-specific GPU detection

**Explicit markers in test functions:**
- `@pytest.mark.runtime.fast` (TC-1–6, TC-8): < 2 min each
- `@pytest.mark.runtime.soak` (TC-7): up to 20 min stress loop

### Fixtures (Session-Scoped)

**Build fixture:**
```python
rocblas_syrk_build_dir()  # Uses cmake_build_dir() to build via CMake
```
- Auto-detects rocSOLVER availability
- Builds to: `output/test-binaries/community/rocblas_syrk_triangle_isolation/`

**Binary fixtures (one per test case):**
- `tc1_customer_reproducer_binary` through `tc9_rocALUTION_upstream_binary`
- Each fixture asserts the binary exists and returns its path
- TC-6 and TC-9 fixtures gracefully skip via `pytest.skip()` if rocSOLVER unavailable

**rocSOLVER detection fixture:**
```python
rocblas_syrk_has_rocsolver()  # Returns bool; True if /opt/rocm/lib/librocsolver.so found
```

### Test Pattern (Example)

```python
@pytest.mark.runtime.fast
def test_tc1_customer_reproducer(
    target_executor,                           # Auto GPU allocation
    ld_path: dict,                             # Framework-injected LD_LIBRARY_PATH
    tc1_customer_reproducer_binary: str,       # Fixture providing binary path
):
    """Execute TC-1: Customer reproducer regression test."""
    result = target_executor.run(
        f"env LD_LIBRARY_PATH={ld_path['LD_LIBRARY_PATH']} {tc1_customer_reproducer_binary}"
    )
    assert result.ok, f"Exit code {result.exit_code}:\n{result.stderr}"
    assert "PASSED" in result.stdout
```

**Key principles:**
- Never set `ROCR_VISIBLE_DEVICES` directly — `target_executor` handles it
- Use `ld_path` fixture for library path injection (rocBLAS, rocSOLVER, HIP runtime)
- Wrap binary paths with `shlex.quote()` for safety
- Assert both `result.ok` and presence of "PASSED" in stdout

---

## Prerequisites

### Required

- ROCm 7.2.1 or later (fix available in ROCm 7.0+)
- rocBLAS (installed with ROCm)
- HIP compiler (hipcc)
- CMake 3.16 or later
- GPU with rocBLAS support (gfx90a, gfx942, gfx1200, etc.)

### Optional

**rocSOLVER** (for TC-6 and TC-9 only)
- Package: `librocsolver-dev`
- Install: `sudo apt-get install librocsolver-dev`
- Behavior: Tests gracefully skip if rocSOLVER unavailable
- Status: TC-1–5, TC-7–8 will still run; TC-6 and TC-9 show as SKIPPED

---

## Validation Criteria

### PASS Conditions

| Criterion | Test Cases | Details |
|-----------|-----------|---------|
| **Triangle Isolation** | TC-1, TC-2, TC-3 | All triangles remain isolated; no cross-triangle corruption |
| **Sentinel Preservation** | TC-2, TC-3 | Sentinel values in unselected regions remain unchanged |
| **Dispatch Threshold Parity** | TC-3 | k=499 (triangle kernel) and k≥500 (GEMM-based) produce identical results |
| **Path Equivalence** | TC-4 | GEMM-based (k≥500) and triangle kernel (k<500) paths compute identical results |
| **Workspace Integrity** | TC-5 | Repeated SYRK calls don't leak stale workspace values |
| **Concurrent Robustness** | TC-7 | 100-1000 stress iterations succeed with varied stream scheduling |
| **Batch Isolation** | TC-8 | Batched and strided-batched modes maintain per-batch isolation |
| **Upstream Integration** | TC-6, TC-9 | rocSOLVER Cholesky and rocALUTION solver chain work correctly |

**Overall PASS:** All test cases complete without errors; all assertions pass (exit code 0).

### FAIL Conditions

- Unselected triangle modified (memory isolation violation)
- Sentinel value corruption (bit-level data corruption)
- Discontinuity at k=499/500 (optimization path bug)
- Workspace buffer reuse leak (stale data affecting results)
- Concurrent stream scheduling corruption (race condition)
- Batch cross-contamination (per-batch isolation violation)
- rocSOLVER/rocALUTION accuracy regression (downstream library impact)

---

## Numerical Tolerances

Different tests use different tolerances based on operation complexity:

| Test | Tolerance | Rationale |
|------|-----------|-----------|
| TC-1 | Relative + Absolute: `1e-5 * (fabs(expected) + 1e-7)` | Matrix arithmetic precision |
| TC-3 | Relative + Absolute: `1e-4 * fabs(cpu_val) + 1e-6` | Dispatch threshold comparison |
| TC-4 | Relative + Absolute: `1e-4 * fabs(cpu_val) + 1e-6` | Path parity (strict equivalence) |
| TC-6 | Relative only: `1e-3 * fabs(expected)` | Cholesky factorization |
| TC-9 | Relative only: `1e-3 * fabs(expected)` | Full solver chain (accumulated error) |

---

## CI/CD Integration

### Nightly Test (Full Suite)

```bash
pytest tests/e2e/community/rocblas_syrk_triangle_isolation/ \
  -v --rock-dir=/opt/rocm --gpu-arch gfx942
```

Expected: All 9 tests PASSED or SKIPPED (TC-6, TC-9 if rocSOLVER unavailable)

### PR Gate (Fast Subset)

```bash
pytest tests/e2e/community/rocblas_syrk_triangle_isolation/ \
  -k "tc1 or tc2 or tc3" -v --no-gpu
```

Expected: 3 tests PASSED in < 1 minute (DryRun mode)

### Stress Testing (Nightly Extended)

```bash
pytest tests/e2e/community/rocblas_syrk_triangle_isolation/test_rocblas_syrk_triangle_isolation.py::test_tc7_concurrent_stress \
  -v --rock-dir=/opt/rocm --gpu-arch gfx942
```

Expected: 1 test PASSED (TC-7, ~20 min)

---

## Troubleshooting

### Build Issues

**Error: `hipcc: command not found`**
```bash
# Check ROCm installation
which hipcc
# Or use explicit path
cmake -DCMAKE_CXX_COMPILER=/opt/rocm-7.2.1/bin/hipcc ..
```

**Error: `rocBLAS not found`**
```bash
# Verify rocBLAS installed
ls /opt/rocm-7.2.1/lib/librocsolver* /opt/rocm-7.2.1/lib/librocblas*
# Try manual find
cmake -DCMAKE_PREFIX_PATH=/opt/rocm-7.2.1 ..
```

### Runtime Issues

**Error: `HIP Error: out of memory`**
- Problem size too large for GPU
- Reduce n or k values in test case
- Check GPU memory: `amd-smi static`

**Error: `No GPU detected`**
```bash
# Verify GPU visibility
amd-smi static
# Set specific GPU
export HIP_VISIBLE_DEVICES=0
```

**Test hangs (timeout)**
- Stress iteration count too high
- GPU thermal throttling
- Increase per-test timeout via `ROCBLAS_SYRK_TEST_TIMEOUT` env var

---

## References

- **Automation Ticket:** https://amd.atlassian.net/browse/AITESTAUTO-8676
- **Original Defect:** https://amd.atlassian.net/browse/AISQA-10237
- **GitHub Issue:** https://github.com/ROCm/rocm-libraries/issues/6671
- **rocBLAS Docs:** https://rocblas.readthedocs.io/
- **rocSOLVER Docs:** https://rocsolver.readthedocs.io/
- **rocm-tests Framework:** `CLAUDE.md` (repository root)

---

## License & Attribution

**Ported from:** AMD AIGQA-Tests (private repository)  
**Ported to:** rocm-tests framework  
**Ported on:** 2026-12-03  
**License:** MIT (SPDX-License-Identifier: MIT)

See `NOTICE.md` for complete attribution and licensing information.
