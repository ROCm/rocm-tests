# partition_neighbour_corruption

| Test Name | Description |
|---|---|
| `partition_neighbour_corruption` | System-level robustness test. On one Instinct GPU in CPX, DPX, or QPX, Tenant A migrates managed memory larger than its partition HBM while Tenant B holds a device sentinel and runs a checked GEMM on the neighbouring partition. The run checks that A's data survives every handoff, B's sentinel and GEMM stay correct, A's device memory is released, and the kernel log stays clear of KFD faults, GPU resets, and queue timeouts. An optional memory mode (NPS1, NPS2, or NPS4) selects how HBM is interleaved across those partitions. |

**Test name:** `partition_neighbour_corruption`

**Test type:** system-level robustness

**Purpose:** Show that XNACK page migration on one compute partition does not corrupt or fault the neighbour partition.

**What it does:** Tenant A allocates 1.5× its partition HBM as managed memory and walks every element from the CPU and the GPU. Each handoff checks the generation the other side wrote, then publishes the next generation. Tenant B, on the next partition, keeps a device sentinel and a GEMM loop running for the whole migration and for a quiet window after A exits. A and B are filled with ones, so every GEMM output must be 256, and that result is checked on every iteration and again at shutdown. `--neighbour cross` pins Tenant B two PCI functions away, so a CPX+NPS4 run can cross a memory quadrant.

## Flow

```mermaid
flowchart TD
    A[Preflight: idle GPU, XNACK, host RAM] --> B[Switch one GPU to the compute mode]
    B --> C[Switch memory mode when requested]
    C --> D[Start Tenant B on the neighbour partition]
    D --> E[Tenant A migration cycles]
    E --> F[A exits and its VRAM returns]
    F --> G[Quiet window: B still correct]
    G --> H[Stop B and check dmesg]
    H --> I[Restore the original compute and memory modes]
```

## Layout

```
partition_neighbour_corruption/
├── run.sh
├── run_matrix.sh
├── reclaim.sh          # separate session: kill tenants and restore both modes
├── partition_lib.sh    # shared compute and memory partition switch
├── vram_used.py        # parse amd-smi used VRAM
├── CMakeLists.txt
└── src/
    ├── tenant_a.cpp    # HSA_XNACK=1, hipMallocManaged above partition HBM
    └── tenant_b.cpp    # device sentinel + checked GEMM, plus list_devices
```

## Build

`tenant_a` is compiled `xnack+`. `tenant_b` is compiled `xnack-`.

```bash
cd test_contents/partition_neighbour_corruption
export ROCM_PATH=/opt/rocm
cmake -S . -B build -DROCM_PATH="$ROCM_PATH"
cmake --build build -j
```

## Run

The runner switches one physical GPU, pins each tenant with `HIP_VISIBLE_DEVICES` only, and restores the original compute mode on exit. With `--memory`, it also switches the NPS mode and restores that too. Omitting `--memory` leaves NPS unchanged.

`reclaim.sh` runs in its own session from the start of the switch. If the runner is killed or left stopped, it SIGKILLs the tenants and restores both the compute mode and the memory mode. A memory change that amd-smi accepted but that is not yet live is recorded as `MEMORY_STAGED=1` in `reclaim.env`, and restore re-issues the original memory mode and reloads `amdgpu` before it reports success. Restore is retried up to three times. A normal exit writes `cleanup.done` after its own restore, and the watchdog then leaves the GPU alone.

A memory-mode change is staged by `amd-smi` and applied by reloading `amdgpu`. That reload drops every GPU on the host, so the node has to be idle, not only the target GPU. The switch goes through NPS1 when the current pair cannot host the target: NPS4 is set only after the GPU is in CPX or QPX, and NPS2 is set only after the GPU is in DPX.

```bash
sudo ./run.sh --gpu 0 --mode CPX --cycles 2
sudo ./run.sh --gpu 0 --mode CPX --memory NPS4 --neighbour cross --cycles 2
sudo ./run_matrix.sh --gpu 0 --cycles 2
```

`run_matrix.sh` runs one cell at a time and keeps going after a blocked or failed cell. It exits 1 if any cell failed, otherwise 2 if any cell was blocked, and 0 only when every cell exited 0.

| Cell | Neighbour | What it covers |
|---|---|---|
| CPX + NPS1 | next | Eight compute partitions, one HBM pool |
| CPX + NPS4 | next | Two XCCs that share a memory quadrant |
| CPX + NPS4 | cross | Two XCCs in neighbouring memory quadrants |
| DPX + NPS1 | next | Two compute halves, one HBM pool |
| DPX + NPS2 | next | Two compute halves, one memory partition each |
| QPX + NPS1 | next | Four compute partitions, one HBM pool |
| QPX + NPS4 | next | Four compute partitions, one memory quadrant each |

SPX has no neighbour, so a request for it is blocked after the switch. Pairs the MI300X/MI325X matrix does not allow (for example DPX+NPS4) are blocked before the GPU is changed.

| Flag | Default | Meaning |
|---|---|---|
| `--gpu N` | `0` | Physical GPU, ordered by PCI address |
| `--mode MODE` | `CPX` | Compute mode: `SPX`, `DPX`, `TPX`, `QPX`, or `CPX` |
| `--memory MODE` | unchanged | Memory mode: `NPS1`, `NPS2`, or `NPS4` |
| `--neighbour next\|cross` | `next` | Following PCI function, or two functions away |
| `--cycles N` | `2` | Migration cycles Tenant A must finish |
| `--oversubscribe F` | `1.5` | Managed allocation as a multiple of that partition's HBM |
| `--sentinel-mb N` | `2048` | Tenant B device buffer, capped at half of free partition HBM |
| `--quiet-seconds N` | `30` | How long B keeps running after A exits |
| `--stall-seconds N` | `60` | Longest allowed gap between B heartbeats |
| `--a-timeout-seconds N` | `900 + cycles × GiB × 60` | Wall-time bound on Tenant A. Expiry SIGKILLs A and FAILs the run. The per-GiB rate is provisional until calibrated from a clean run |
| `--skip-restore` | off | Leave the GPU in the requested compute and memory modes |

Logs: `results/<timestamp>/` with `summary.json`, both tenant logs, the XNACK `rocminfo` capture, and the `dmesg` window. The matrix adds `results/matrix-<timestamp>/summary.txt`.

## PASS

Exit 0. All of the following are true:

- Every `CYCLE` line has `cpu_mismatches=0 gpu_mismatches=0`.
- Tenant B's heartbeat stays at `mismatches=0` and `gemm_mismatches=0`, and its iteration count keeps moving, including through the quiet window after A exits. The GEMM inputs are all ones, so each output is 256.
- Each tenant prints the PCI address of the partition it was pinned to.
- `amd-smi process` no longer lists `tenant_a` after A exits.
- Used VRAM on A's partition, read from `amd-smi metric --mem-usage`, returns to the pre-A sample plus 1024 MiB within 60 seconds.
- The `dmesg` window was collected and has no GPU reset, queue timeout, or KFD fault.
- The GPU is back in the compute mode and memory mode it had before the run.

## FAIL

Exit 1. Any of the following:

- A cycle reports a nonzero CPU or GPU mismatch.
- Tenant B's sentinel or GEMM mismatches, or B stops making progress.
- Tenant A does not exit within `--a-timeout-seconds`. A is SIGKILLed and `dmesg_a_timeout.txt` and `amdsmi_process_a_timeout.json` are written for diagnosis.
- Tenant B exits while A is still running or during the quiet window.
- `tenant_a` is still visible in `amd-smi process` after A exits.
- Used VRAM on A's partition stays more than 1024 MiB above the pre-A sample for 60 seconds.
- `dmesg` shows a KFD fault, GPU reset, or queue timeout.
- The original compute mode or memory mode cannot be restored.

## BLOCKED

Exit 2. The product is not judged. The GPU is busy, the host is not idle for an `amdgpu` reload, the requested pair is not supported, the mode switch is refused, XNACK does not come up, host RAM cannot back the allocation, `--neighbour cross` has no partition two functions away, the binaries have not been built, `dmesg` cannot be read, or `amd-smi` cannot report the process list or used VRAM.
