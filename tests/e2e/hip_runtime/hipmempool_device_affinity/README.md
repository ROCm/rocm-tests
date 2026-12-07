# hipMemPool Device-Affinity Test Suite

Validation suite for `hipMemPoolImportFromShareableHandle` device-selection behavior.

## Overview

This test suite validates that `hipMemPoolImportFromShareableHandle` correctly handles device selection. When an application calls `hipSetDevice(N)` and then imports a shareable mempool handle, the imported pool must be bound to device N (the caller's active device), not device 0. This test suite validates this behavior and ensures it is maintained across ROCm versions.

## Test Cases

| Test Case | Marker | GPU Req | Runtime | Coverage |
|-----------|--------|---------|---------|----------|
| **TC-1: Non-zero device import** | `hw.multi_gpu`, `gpu_count(2)`, `runtime.fast` | 2+ | <5m | Single-process import on non-zero device binds to that device, not device 0 |
| **TC-2: Cross-process IPC import** | `hw.multi_gpu`, `gpu_count(2)`, `runtime.medium` | 2+ | <30m | Consumer process importing on non-zero device resolves to its active device, not producer's device |
| **TC-3: Import-then-allocate functional** | `hw.multi_gpu`, `gpu_count(2)`, `runtime.fast` | 2+ | <5m | Allocation from imported pool on non-zero device is kernel-write/readback correct |
| **TC-4: Full device sweep** | `hw.multi_gpu`, `gpu_count(2)`, `runtime.medium` | 2+ | <30m | Every visible device index resolves to itself during import |
| **TC-5: Single GPU sanity** | `hw.gpu`, `runtime.fast` | 1+ | <5m | Device 0 import/allocate functional path works on single-GPU hosts |
| **TC-6: Concurrent multiprocess** | `hw.multi_gpu`, `gpu_count(2)`, `runtime.medium` | 2+ | <30m | Concurrent producer/consumer pairs report correct per-process residency with no cross-interference |

## Running the Tests

### Quick Start (No GPU - Collect Only)

Verify test collection without errors:

```bash
pytest tests/e2e/hip_runtime/hipmempool_device_affinity/ --collect-only -q --no-gpu
```

### PR Gate (No GPU Required)

Run the full PR gate:

```bash
pytest tests/e2e/hip_runtime/hipmempool_device_affinity/ -m "ci.pr" --no-gpu -v
```

### Full Test Suite (Requires GPU)

Execute all 6 test cases on a local GPU with multi-GPU tests automatically skipped on single-GPU hardware:

```bash
pytest tests/e2e/hip_runtime/hipmempool_device_affinity/ --gpu-arch gfx942 -v
```

### Individual Tests

Run a specific test case:

```bash
# TC-5: Single GPU sanity (works on 1+ GPU)
pytest tests/e2e/hip_runtime/hipmempool_device_affinity/test_hipmempool_device_affinity.py::test_tc5_single_gpu_sanity --gpu-arch gfx942 -v

# TC-1: Non-zero device import (requires 2+ GPUs)
pytest tests/e2e/hip_runtime/hipmempool_device_affinity/test_hipmempool_device_affinity.py::test_tc1_nonzero_device_import_residency --gpu-arch gfx942 -v
```

### Remote Fleet Execution

For multi-node testing:

```bash
pytest tests/e2e/hip_runtime/hipmempool_device_affinity/ --remote-node host.yaml -n 4 -v
```

## Test Methodology

### Device Affinity Validation

The test suite uses memory accounting to validate device affinity since HIP has no public API to query a pool's bound device:

1. **Setup:** `hipSetDevice(d)` → create pool → export to shareable handle
2. **Snapshot:** Call `hipMemGetInfo()` on all devices to capture free memory
3. **Allocate:** `hipMallocFromPoolAsync()` from imported pool
4. **Re-snapshot:** Capture free memory again
5. **Assert:** The allocation's free-byte delta must appear on device *d*, not device 0

### Single-Process Tests (TC-1, TC-3, TC-5)

Binary `mempool_import_residency` performs export/import within the same process:

```
--device N    # Test specific device N
--sweep       # Sweep all visible devices (0 to gpu_count-1)
```

### Cross-Process IPC Tests (TC-2, TC-6)

Binary `mempool_ipc_producer_consumer` launches producer (device 0) and consumer (device 1) processes using `target_executor.start_background()`:

- **Producer:** Creates pool, exports to file, signals ready
- **Consumer:** Waits for signal, imports pool on its active device, validates residency
- **Coordination:** File-based handshake in `/tmp/hipmempool_ipc_<run_id>_<test_name>/`

## Build Artifacts

CMake builds two binaries on-demand (when `--gpu-arch` is specified):

| Binary | Location | Purpose |
|--------|----------|---------|
| `mempool_import_residency` | `output/test-binaries/hip_runtime/hipmempool_device_affinity/mempool_import_residency` | Single-process import and device-sweep tests |
| `mempool_ipc_producer_consumer` | `output/test-binaries/hip_runtime/hipmempool_device_affinity/mempool_ipc_producer_consumer` | Cross-process IPC and concurrent stress tests |

Build configuration is in `src/CMakeLists.txt`; compilation is managed by the `_hipmempool_affinity_build_dir` fixture in `tests/e2e/hip_runtime/conftest.py`.

## References

- **HIP API Documentation:** [HIP Memory Pool Functions](https://rocmdocs.amd.com/en/docs-5.4.0/deploy/linux/index.html)
- **Framework Guide:** See `CLAUDE.md` for rocm-tests architecture and marker system
