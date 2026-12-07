# Notices and Attributions

The test code in this directory is part of the parent repository
([ROCm/rocm-tests](https://github.com/ROCm/rocm-tests)) and is governed by its
primary MIT license. The test suite validates HIP runtime behavior and links
against the ROCm runtime libraries available on the target host.

---

## First-Party Test Code

All test sources and binaries under `tests/e2e/hip_runtime/hipmempool_device_affinity/` are original
AMD-authored code, copyright Advanced Micro Devices, Inc., licensed under the MIT License
(the same license as the parent repository). These are committed to this repository
and do not derive from external test suites.

- **Copyright:** Copyright (C) Advanced Micro Devices, Inc.
- **License:** MIT License
- **Files:**
  - `test_hipmempool_device_affinity.py` — pytest test cases (framework-integrated)
  - `src/mempool_import_residency.cpp` — single-process validation binary
  - `src/mempool_ipc_producer_consumer.cpp` — cross-process IPC validation binary
  - `src/test_utils.h` — shared HIP test utilities
  - `src/CMakeLists.txt` — build configuration

---

## Third-Party Runtime Dependencies

### ROCm Runtime Libraries

Binaries built in this directory link against the HIP runtime from the ROCm
installation on the target host. These libraries are not distributed by this
repository; each retains the license terms shipped with the ROCm installation.

- **HIP Runtime:** Provides the HIP driver API and kernel execution infrastructure
- **hipMemPool API:** Memory pool management (device affinity focus of this test suite)

---

## Validation Suite Purpose

This test suite validates that `hipMemPoolImportFromShareableHandle` correctly binds
imported memory pools to the caller's active HIP device (set via `hipSetDevice(N)`),
not to device 0. The test suite validates HIP runtime behavior through direct API calls
and memory accounting.

---

*This file is provided for compliance with the attribution clauses of this module.
It is an engineering-compliance summary, not legal advice; final sign-off for any
product distribution should come from AMD OSS/legal review.*
