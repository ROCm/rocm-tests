# Large VRAM buffer robustness test

Multi-process HIP VRAM stress test (robustness, stress). On every visible HIP device, several worker
processes run at the same time. Each one reserves a large share of the free VRAM, fills it with its own
seeded pattern, runs deterministic compute under peak load, and checks every element. After all workers
exit, the test checks that free VRAM returned to its starting level.

Runs on Linux and Windows 11.

```mermaid
flowchart TD
    A[Build large_vram_worker with hipcc] --> B[Count visible HIP devices]
    B --> C[For each device: query free VRAM]
    C --> D[Split 80% of free VRAM across 4 workers]
    D --> E[Workers reserve VRAM in 256 MiB chunks and fill a unique pattern]
    E --> F[File barrier: all workers reach peak load together]
    F --> G[Workers run LCG compute over every element]
    G --> H[Workers verify every element on the GPU]
    H --> I{All exit codes 0?}
    I -- no --> X[FAIL]
    I -- yes --> J[Query free VRAM again]
    J --> K{Lost more than 256 MiB?}
    K -- yes --> X
    K -- no --> P[PASS]
```

## Files

| File | Purpose |
|---|---|
| `src/worker.cpp` | One worker process: reserve VRAM, fill, stress, verify, free. Exits nonzero on corruption. |
| `src/CMakeLists.txt` | Builds `large_vram_worker`. Linux uses the HIP language; Windows calls `hipcc` through the shared helper. |
| `conftest.py` | Fixtures that build the worker. |
| `test_large_vram_buffer.py` | Starts the workers, collects their exit codes, and checks the VRAM baseline. |

## Run

```bash
python -m pytest tests/e2e/robustness/large_vram_buffer --rock-dir=<rocm> --gpu-arch <gfx>
```

## PASS / FAIL

PASS: on every visible device, all four workers exit 0 with zero mismatches, and free VRAM after the run is
within 256 MiB of the value before it.

FAIL: any worker exits nonzero (corruption, HIP error, out of memory below 90% of its share, or barrier
timeout), any device reports no free VRAM, or more than 256 MiB of VRAM is not reclaimed.
