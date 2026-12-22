<!--
Copyright Advanced Micro Devices, Inc.
SPDX-License-Identifier: MIT
-->

# hipMemPool import device-affinity

## Test name

`test_hipmempool_import_device_affinity` — hipMemPoolImportFromShareableHandle device affinity

## Description

- **Purpose:** Catch residency bugs where an imported shareable mempool binds to a hardcoded device 0 instead of the importer’s active HIP device.
- **What it does:** Exports a POSIX-fd mempool, imports it (in-process or cross-process via AF_UNIX SCM_RIGHTS), allocates from the imported pool, and checks free-byte deltas plus a pattern kernel on the intended device.
- **Test type:** Positive functional coverage with multi-process IPC and concurrent stress (Linux-only).

Six pytest cases (TC-1…TC-6) drive two CMake HIP binaries: `mempool_import_residency` and `mempool_ipc_producer_consumer`.

## Flow

```mermaid
flowchart TD
  A[hipSetDevice N] --> B[hipMemPoolCreate + ExportToShareableHandle]
  B --> C{Import path}
  C -->|Same process| D["ImportFromShareableHandle(void*)(uintptr_t)fd"]
  C -->|Cross-process| E[SCM_RIGHTS fd over AF_UNIX]
  E --> D
  D --> F[hipMallocFromPoolAsync + fill/verify kernels]
  F --> G{Checks}
  G -->|Residency| H[hipMemGetInfo delta on device N not 0]
  G -->|Functional| I[FUNCTIONAL-OK / pattern match]
  H --> J[PASS / FAIL markers]
  I --> J
```

## Prerequisites

- Linux (AF_UNIX, `prctl`); suite carries `os.linux`.
- Multi-GPU cases need `hw.multi_gpu` + `gpu_count(2)` (allocator must expose ≥2 devices).
- ROCm / TheRock via `--rock-dir`; build requires `--gpu-arch` (e.g. `gfx942`).
- Runtime uses rock-only `LD_LIBRARY_PATH` to avoid mixed system ROCm libs.

## Run through pytest

```bash
pytest tests/e2e/hip_runtime/test_hipmempool_import_device_affinity.py \
  --gpu-arch gfx942 --rock-dir /opt/rocm -v
```

Collection / DryRun:

```bash
pytest tests/e2e/hip_runtime/test_hipmempool_import_device_affinity.py \
  --collect-only -q --no-gpu
```

## Case map

| Case | Binary | What it checks |
|---|---|---|
| TC-1 | residency | Import on last visible non-zero device + device-0 control; `RESIDENCY-OK` |
| TC-2 | IPC | Producer device 0 → consumer last device; full residency |
| TC-3 | residency | Import then alloc+kernel; `FUNCTIONAL-OK` on last non-zero device |
| TC-4 | residency | `--sweep` all visible devices |
| TC-5 | residency | Single-GPU device-0 sanity; skips on multi-GPU nodes |
| TC-6 | IPC | Concurrent pairs per non-zero device; `--no-residency-check` (residency is TC-2) |

## PASS / FAIL criteria

**PASS**

- Binaries exit `0` and emit the expected markers (`RESIDENCY-OK device=N`, `FUNCTIONAL-OK device=N`, `PRODUCER_RC=0` / `CONSUMER_RC=0`, or `PAIR_OK device=N` for TC-6).
- For residency checks (TC-1/2/4/5): free-byte consumption appears on the active import device; on non-zero devices, device-0 delta stays within `deltaD/4`.
- For functional checks (TC-3/4/5 and TC-6 consumers): pattern kernel reports zero mismatches.

**FAIL**

- Binary exit `1`, missing/mismatched markers, or residency/functional assertion failure in pytest.
- After `gpu_count(2)` allocation, fewer than two visible devices or binary exit `2` (“device not visible”) is an infrastructure **fail**, not a skip.

**SKIP**

- TC-5 on nodes with ≥2 visible GPUs (covered by TC-1…TC-4).
- Suite skipped on non-Linux coordinators via `os.linux`.

**IPC binary exit codes**

| Code | Meaning |
|---|---|
| 0 | PASS |
| 1 | FAIL (HIP / residency / functional) |
| 2 | SKIP (bad args / device not visible) |
| 3 | Setup/timeout (handshake or socket) |

## Notes

- POSIX-fd import must use `(void*)(uintptr_t)fd`, not `&fd`.
- IPC coordination dirs stay under `/tmp/hipmempool_ipc` (AF_UNIX `sun_path` limit).
