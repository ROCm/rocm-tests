# rocBLAS SYRK Triangle Isolation Test Suite

Functional and stress tests for single-precision `rocblas_ssyrk`,
`rocblas_ssyrk_batched`, and `rocblas_ssyrk_strided_batched`.

SYRK writes only the lower or the upper triangle of its output matrix. For
`k >= 500`, rocBLAS switches to a GEMM-based path that saved and restored the
unselected triangle, so two SYRKs writing opposite triangles of one matrix could
overwrite each other ([rocm-libraries #6671](https://github.com/ROCm/rocm-libraries/issues/6671)).
The suite checks that the selected triangle is numerically correct and that
nothing else changes.

```mermaid
flowchart LR
    A[Fill C with canary values] --> B[Run SYRK on one or both triangles]
    B --> C{Selected triangle matches<br/>CPU reference?}
    C -->|no| F[FAILED]
    C -->|yes| D{Everything else<br/>bitwise unchanged?}
    D -->|no| F
    D -->|yes| P[PASSED]
```

## Tests

Each `test_<name>` runs the binary built from `src/<name>.cpp`.

| Test | What it checks |
|------|----------------|
| `test_concurrent_overlapping_triangles` | Lower and upper SYRK on separate streams, one shared matrix, both launch orders |
| `test_unselected_triangle_canary` | Unselected triangle and padding stay unchanged for k = 499, 500, 501, 805, 5000, both triangles, with and without transpose (20 cases) |
| `test_dispatch_threshold_sweep` | Results match the reference on both sides of the k = 500 threshold (10 cases) |
| `test_dispatch_path_parity` | One k = 600 SYRK equals two accumulated k = 300 SYRKs on the same input |
| `test_workspace_reuse_integrity` | 24 calls of varying size, triangle, and input through one handle leak no earlier data |
| `test_concurrent_triangles_stress` | 100 concurrent lower/upper pairs with alternating launch order and a different input per triangle |
| `test_batched_syrk_isolation` | Batched and strided-batched SYRK, checked per batch item (2 and 4 items, k = 50 and 512) |
| `test_large_k_syrk_cholesky` | rocSOLVER factorizes a matrix built by a k = 600 SYRK (requires rocSOLVER) |
| `test_syrk_cholesky_solve` | SYRK, Cholesky, and triangular solve recover a known solution (requires rocSOLVER) |

The two rocSOLVER tests are skipped when `librocsolver.so` is not in the ROCm
install. HERK and the other precisions are not covered.

## Pass / Fail Criteria

A test passes when its binary exits with code 0 and prints `<name>: PASSED`. It fails if:

- an element of the selected triangle differs from the double-precision CPU
  reference by more than `1e-5 * sum(|a_ip * a_jp|)`
- any element outside the selected triangle, including padding, changes at all
- a HIP, rocBLAS, or rocSOLVER call returns an error

When two SYRKs share a matrix, both write the diagonal, so either result is
accepted there. The rocSOLVER tests also require `info == 0`, and use these
tolerances:

| Test | Tolerance |
|------|-----------|
| `test_large_k_syrk_cholesky` | `L * L^T` within `1e-4 * sum(\|a_ip * a_jp\|)` |
| `test_syrk_cholesky_solve` | Solution within `1e-3` absolute |

## Running

Requires a Linux host with an AMD GPU and a ROCm install that includes rocBLAS.

```bash
# Collect only, no GPU needed
pytest tests/e2e/rocm_libs/rocblas_syrk_triangle_isolation/ --collect-only -q --no-gpu

# Full suite
pytest tests/e2e/rocm_libs/rocblas_syrk_triangle_isolation/ -v --rock-dir /opt/rocm --gpu-arch gfx942

# Concurrency tests only
pytest tests/e2e/rocm_libs/rocblas_syrk_triangle_isolation/ -k concurrent -v --rock-dir /opt/rocm --gpu-arch gfx942
```

To run a longer stress loop, call the built binary directly with
`concurrent_triangles_stress --iterations 1000`. Binaries are in
`output/test-binaries/rocm_libs/rocblas_syrk_triangle_isolation/build/`.

## License

MIT. See `NOTICES.md` for attribution.
