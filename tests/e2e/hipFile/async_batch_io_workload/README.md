# hipFile - Async and Batch Workloads

System-level suite for hipFile asynchronous and batch I/O.

The suite checks stream-ordered async I/O (`hipFileReadAsync`/`hipFileWriteAsync`, on plain HIP
streams and on streams registered with `hipFileStreamRegister`) and the batch API
(`hipFileBatchIOSetUp`/`Submit`/`GetStatus`/`Cancel`/`Destroy`). Every scenario runs real I/O, from
the suite's workers or through the examples shipped with hipFile, on the fastpath and on the POSIX
fallback. Reads are verified on the GPU against a seeded pattern and writes by reading the file
back on the host.

**Test type:** functional and negative system tests (data integrity, stream ordering, argument
validation, fastpath-to-fallback error handling) and robustness tests (cancellation, destroy with
requests in flight). Throughput and latency are recorded as KPIs.

```mermaid
flowchart LR
    T["pytest test"] -->|"operation, mode"| W["worker process<br/>or shipped example"]
    W -->|"async and batch requests"| H["hipFile"]
    H -->|"fastpath"| S["LD_PRELOAD shim<br/>counts, delays or fails<br/>fastpath calls"]
    S --> F[("scratch file or<br/>NVMe namespace")]
    H -->|"POSIX fallback"| F
    W -->|"result"| T
    T --> V{"data, guard bytes,<br/>ordering, call counts,<br/>error codes"}
    V -->|"a pass criterion is broken"| R["FAIL"]
    V -->|"otherwise"| P["PASS"]
```

## Scenarios

| Scenario | What runs | Pass criteria |
| --- | --- | --- |
| Async round trip | Shipped async examples at 1 MiB and 256 MiB; writes and reads queued on the default streams behind a GPU kernel | Examples pass; requests run in stream order; a request on the NULL stream is complete when the call returns; no crash on a default-stream handle |
| Multi-stream | Shipped multi-stream example; 8 and 32 streams from 1 and 4 threads, unregistered and registered | Every slice correct; guard bytes and the other streams' slices untouched |
| Registered streams | Shipped registered-stream example; request parameters changed after submission under each registration flag; the register and deregister calls | Pinned parameters keep their submitted value, the others are read at execution; enqueueing does not block the host; registered throughput at least 0.9 x unregistered |
| Async concurrency | Fastpath calls held by the shim: 8 calls from 8 threads, on streams and in one batch | Every read correct; calls from threads and in a batch run concurrently |
| Multi-drive throughput (`test_multi_drive_throughput`) | Large reads from one file per drive: sync, async and batch. Scratch files by default; with `--hf-allow-destructive` and `--hf-nvme-devices` it formats the listed NVMe namespaces | Every read correct |
| Async fallback buffer | Unaligned 40 MiB async read and write on the fallback for several `HIPFILE_ASYNC_BUFFER_SIZE` values; a 64 MiB fallback write | Every value is accepted; data correct; no stale HIP error |
| Batch round trip | Shipped batch example with several batch and file sizes; 4096 requests through a 128-entry batch | Data correct, including the short read at end of file; every request on the fastpath in strict mode |
| Batch limits | Capacities from 0 to above 128; overfilled batches; invalid arguments; destroyed and NULL handles | Invalid input is refused with the documented error; the file is unchanged; no crash |
| Mixed multi-file batch | 127 reads and writes over 8 files in one batch | Every event has its cookie and byte count; every file correct |
| Cancel and timeout | A waiting batch is canceled while fastpath calls are held; short polls; reuse after cancel; destroy with requests in flight | Pending requests report canceled and move no data; running ones complete; no lost or duplicate event |
| Fastpath failover | Every fastpath call fails with an injected error, for sync, async and batch requests | `ENODEV` and `EREMOTEIO` are retried on the fallback with correct data; other errors fail the request and change nothing |
| Unaligned requests in strict mode | Aligned and unaligned sync, async and batch requests with the fallback disabled | Aligned requests succeed on the fastpath; unaligned ones fail and change nothing |

## Pass and fail

A test fails when one of its pass criteria is broken or a worker crashes or hangs. Otherwise it
passes. A test whose only problem is a known product defect is reported as xfailed.

## Data safety

By default the suite only writes files in the scratch directory, and no test formats a drive.

With both `--hf-allow-destructive` and `--hf-nvme-devices`, `test_multi_drive_throughput` formats
the NVMe namespaces it claims: it wipes each one, creates a filesystem on it, and wipes it again
afterwards. Any data on those namespaces is lost. No other test formats a drive. The test claims
only namespaces that pass the storage safety gate (`../common/HARNESS.md`).

## Prerequisites

- ROCm with hipFile and at least one AMD GPU on a P2PDMA kernel.
- A fastpath-capable scratch directory (`--hf-scratch`): ext4 `data=ordered` or XFS on local NVMe.
- Python 3.10+ with `pytest` and `numpy`; CMake and a HIP compiler for the shipped examples.
- For `test_multi_drive_throughput` on NVMe only: passwordless `sudo`, blank NVMe namespaces, and
  `xfsprogs` or `e2fsprogs`.

## How to run

```bash
cd tests/e2e/hipFile/async_batch_io_workload
./run.sh                                  # whole suite, about 3 minutes
./run.sh -k "test_batch_"                 # a subset
./run.sh --hf-allow-destructive --hf-nvme-devices <serial>,<serial>   # formats the listed drives
HF_EVIDENCE=1 ./run.sh                    # also refresh logs/reference-run.txt
```

Suite options: `--hf-ab-drives N` (namespaces to claim, default 6), `--hf-ab-fs xfs|ext4`
(default xfs), `--hf-ab-file-gib N` (file size per namespace, default 2).

## Output

Each run writes `results/<timestamp>/` (git-ignored): `summary.md` and `results.json` (outcome and
KPIs per test), `junit.xml`, `console.txt`, and `logs/` (worker and example output).
`logs/reference-run.txt` holds the output of the reference run.
