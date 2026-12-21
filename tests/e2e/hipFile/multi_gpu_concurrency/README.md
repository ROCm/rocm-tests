# hipFile - Multi-GPU, Multi-Process, and Concurrency

System-level suite for the Multi-GPU, Multi-Process, and Concurrency feature of hipFile.

**Test name:** `tests/e2e/hipFile/multi_gpu_concurrency` (scenarios HF-MC-01 to HF-MC-08)

**Description**

1. The Multi-GPU, Multi-Process, and Concurrency feature covers hipFile with many GPUs, many
   drives, many processes and many threads at once. Every scenario runs real I/O on the fastpath and, where the scenario allows, on the
   POSIX fallback. With `--hf-allow-destructive` and an allow-list, every claimed NVMe namespace
   gets one XFS filesystem and one pattern file and is paired with its own GPU, the closest by
   PCIe topology (same switch, then same root complex, then same NUMA node); without them, files
   on the scratch filesystem stand in for the drives.
2. `workers/mc_stream.py` reads a file into one GPU with several threads (one process per GPU,
   on a shared barrier so parallel processes measure the same interval), and `workers/mc_api.py`
   exercises the API cases: a buffer on another GPU than the active device, descriptor limits,
   one file shared by 16 threads, and the driver reference count step by step. The native load
   generator `common/hftest/bench` (`hf_bench.c`) measures what Python threads cannot drive:
   IOPS and latency of small requests through hipFile and through O_DIRECT `pread` on the same
   file, the memory of a process (RSS, PSS, VRAM) with and without hipFile, and
   `hipFileDriverOpen`/`Close` races between threads.
3. GPU reads are verified on the GPU against a seeded pattern and writes by reading the file
   back on the host; the IOPS, memory and reference-count runs count failed requests only. Each
   scenario compares data, error codes, I/O paths, statistics, bandwidth, IOPS and memory with
   what the spec and the hipFile documentation promise, and reports a regression, a finding,
   or a pass.

**Test type:** functional and concurrency system test with negative checks (descriptor
exhaustion, many threads closing one reference at once, I/O after the last close) and
performance-regression checks (parallel scaling of GPU/drive pairs, IOPS against O_DIRECT `pread`,
memory per process). Destructive only with `--hf-allow-destructive`: it then wipes the NVMe
namespaces you list.

```mermaid
flowchart TD
    A["run.sh"] --> B{"--hf-allow-destructive and --hf-nvme-devices given?"}
    B -- "no" --> E["Emulate the drives: files on the scratch filesystem, runs marked emulated"]
    B -- "yes" --> C{"Passwordless sudo, and a namespace passes the safety gate?"}
    C -- "no" --> X["Drive tests end in an error that gives the reason; nothing is wiped"]
    C -- "yes" --> D["Claim the namespaces, pair each with the closest GPU, XFS and a pattern file on each"]
    D --> F
    E --> F["HF-MC-01, 03: mc_stream readers, one process per GPU/drive pair, alone and in parallel"]
    F --> G["HF-MC-02, 06, 07, 08: mc_api cases: buffer on another GPU, descriptor limit, one shared file, reference count"]
    G --> H["HF-MC-04, 05, 08: hf_bench IOPS and latency against pread, memory per process, open/close races"]
    H --> L["HF-MC-04 on LVM: two namespaces rebuilt as LVM volumes (or scratch, if it is on LVM)"]
    L --> S{"GPUs, drives and fastpath this scenario needs?"}
    S -- "no" --> SK["Skip the scenario, reported in summary.md"]
    S -- "yes" --> I{"Regression found?"}
    I -- "yes" --> J["Test FAILS"]
    I -- "no" --> K["Test PASSES, findings are only reported"]
    J --> M["At the end: tear down the stacks, wipe, discard and release the namespaces"]
    K --> M
    SK --> M
    M --> N["Exit code 0 only if at least one test ran and none failed"]
```

Pass and fail criteria are in [Rules](#rules) below.

## Rules

A test fails (regression) when:

- data is wrong, a transfer that should succeed fails, a process crashes or hangs;
- HF-MC-01: GPU/drive pairs reading in parallel reach less than 75 % of the sum of their
  single-pair rates (the aggregate counts the bytes all processes read while every one of them
  was reading, so drives of different speeds do not look like poor scaling);
- HF-MC-02: I/O fails because the active device is not the buffer's GPU, hipFile leaves another
  active device behind, or the Level 3 statistics (`hipFileGetStatsL3`) do not count the I/O
  against the GPU, identified by UUID, that holds the buffer (the `ais-stats` reference: "Only
  GPUs that performed I/O operations appear in the report");
- HF-MC-04: hipFile reaches less than 80 % of the IOPS of O_DIRECT `pread` on the same file at
  64 KiB and above with 16 or more threads, or below 64 KiB on LVM where the same load on XFS on
  the raw namespace stays within 80 %;
- HF-MC-05: the threads of one process do not share the runtime (an extra reader thread adds
  more than a quarter of what a whole reader process adds), or hipFile adds more than 100 MiB to
  a process on top of the HIP runtime;
- HF-MC-06: running out of descriptors gives any error other than `hipFileGetNewFDFailed`,
  hipFile holds more than one descriptor per registered file, a descriptor leaks, or nothing
  recovers once descriptors are free;
- HF-MC-07: a request fails, or requests do not take the path the mode selects;
- HF-MC-08: `hipFileUseCount` disagrees with the successful opens and closes (more or fewer
  concurrent `hipFileDriverClose` calls succeeding than references existed), state is torn down
  while a reference remains, or a step contradicts `hipfile.h`.

Below 64 KiB with 16 or more threads, fewer IOPS than `pread` is the documented known issue
(lock contention when pinning buffers) and is reported as a finding; on LVM only when the raw
namespace shows it too, and without a raw-namespace run such a gap is reported as not judged.
Topology effects, the HIP runtime's memory footprint and gaps between the spec and the
documentation are findings too: reported in `summary.md`, not failing.

## Scenarios

| ID | Scenario | How it runs here | Pass criteria |
| --- | --- | --- | --- |
| HF-MC-01 | One NVMe per GPU in parallel | One XFS file per namespace (8 GiB), one `mc_stream` process per GPU/drive pair (4 threads x 16 MiB requests): each pair alone, then 2, 4 and all pairs on one barrier; round 0 verifies every byte, 2 timed rounds | Data correct; aggregate at least 75 % of the sum of the single-pair rates |
| HF-MC-02 | Buffer on a GPU other than the active device | 4 MiB buffer and stream on GPU 1; write, read back and verify through sync, batch and async I/O with device 0 active, with device 1 active, and with `HIP_VISIBLE_DEVICES=7,1`; strict and compat mode; Level 3 deltas per device with UUID | Data correct; caller's device restored; I/O counted against GPU 1 (UUID) only |
| HF-MC-03 | GPU and NVMe on different NUMA nodes | One drive read (4 threads x 16 MiB, default mode) into its same-switch GPU, a same-NUMA GPU and a GPU on the other socket | Data correct; bandwidth per placement and the cross-NUMA ratio reported |
| HF-MC-04 | Small I/O with many threads | `hf_bench` random reads on XFS on a raw namespace, strict mode: 4 KiB, 16 KiB, 64 KiB, 1 MiB x 1, 16, 64 threads, plus 16 processes at 4 KiB and 64 KiB, each against `pread`; the same against `pread` on XFS on an LVM linear volume (4 KiB x 1 and 16 threads, 64 KiB and 1 MiB x 16 threads, and two volumes on two drives at once) | No failed request, no fallback; at least 80 % of `pread` where the spec expects IOPS in line |
| HF-MC-05 | Many processes vs threads (emulated: no fio) | fio's `numjobs=4` job (8 MiB sequential O_DIRECT reads) as 4 `hf_bench` processes and as 4 threads of one process; baselines: HIP only (buffer allocated and cleared), HIP plus `hipFileDriverOpen`, and a `pread` process | Threads share the runtime; hipFile adds at most 100 MiB; RSS, PSS and VRAM reported |
| HF-MC-06 | File descriptor limit | `RLIMIT_NOFILE` 256: register 300 files until hipFile fails, read through a registered file, free two and retry; then every API call with no descriptor left; the first `hipFileDriverOpen` of a process with no descriptor left; default and compat mode | `hipFileGetNewFDFailed` from `hipFileHandleRegister`, one hipFile descriptor per file, no leak, recovery once descriptors are free |
| HF-MC-07 | Concurrent readers of one file | 16 threads on one registered 2 GiB file in 4 MiB requests: interleaved and contiguous ranges in strict mode, compat reads, a mixed run (odd threads unaligned) in default mode, and 16 writers in strict mode | Every byte correct; every request on the path the mode selects |
| HF-MC-08 | Reference counting across threads | `hf_bench`: 8 threads x 2000 `hipFileDriverOpen`/`hipFileUseCount`/`hipFileDriverClose` while the main thread reads through its own reference; 300 trials of 8 threads closing one reference at the same moment and of 8 threads opening at once; `mc_api`: implicit initialisation, teardown and stale handles step by step | Count never below the references held, reads never fail, teardown only at zero, at most one close succeeds per reference, every step as `hipfile.h` documents |

KPIs: `mc01_single_<drive>_gpu<n>_gbps`, `mc01_<n>_pairs_gbps`, `mc01_<n>_pairs_efficiency`,
`mc03_<relation>_gbps`, `mc03_cross_numa_ratio`, `mc04_<size>k_<threads>t[_<n>p]_hipfile_iops`,
`mc04_<...>_vs_pread`, `mc04_lvm_<size>k_<threads>t_hipfile_iops`, `mc04_lvm_<...>_vs_pread`,
`mc04_lvm_two_volumes_hipfile_iops`, `mc05_*_rss_mib`, `mc05_vram_mib`,
`mc07_<io>_<layout>_<mode>_gbps`, `mc08_open_close_per_s` (`--hf-baseline` compares them).

### Emulation

- **Drives (HF-MC-01, 04, 07).** Without `--hf-allow-destructive` and an allow-list, up to four
  1 GiB files on the scratch filesystem stand in for the drives and the runs are marked emulated:
  HF-MC-01 then shows API overhead, not drive scaling, and reports its scaling as a finding. The
  LVM half of HF-MC-04 runs on the scratch filesystem when that is on LVM; the raw half then
  records its points and leaves the verdict to the LVM test, so the LVM limit is reported once.
  HF-MC-03 needs a claimed namespace (a scratch filesystem that spans two drives has no single
  distance to a GPU) and is skipped otherwise. With `--hf-allow-destructive` and an allow-list,
  the drive tests never fall back to emulation: without passwordless `sudo`, or when the safety
  gate refuses every listed namespace, they end in an error that gives the reason.
- **fio (HF-MC-05).** fio is not installed on the reference host, so `hf_bench` runs fio's job
  shape: 4 processes x 1 thread against 1 process x 4 threads.

### Data safety

The suite destroys the namespaces it claims (`--hf-mc-drives`, default 8), and claims only
namespaces that pass the storage safety gate (`common/HARNESS.md`): on the operator allow-list,
whole and unused, no signatures, zero at sampled offsets, utilisation (NUSE) under 1 GiB or under
the value recorded when this harness last released it, and not locked by another session. The
LVM test rebuilds two of them as LVM volumes after the XFS tests. At the end every claimed
namespace is unmounted, wiped and discarded. Everything else runs in the scratch directory.

## Bugs this suite currently reports

Against hipFile 0.6.0 on ROCm 10.2 (Ubuntu 22.04 HWE kernel 6.8, 8 x MI325X, Samsung PM9A3),
these product defects make tests fail on purpose. With hipFile 0.7.0 on ROCm 10.3 the two
HF-MC-02 defects no longer reproduce; the LVM serialization and the `hipFileDriverClose` race
still do.

- **HF-MC-04 (LVM serializes the fastpath).** On XFS on an LVM linear volume on one NVMe
  namespace, 16 threads complete only about 4.7-4.9K requests per second whatever the request
  size: 2 % of `pread` at 4 KiB, 5 % at 64 KiB and 74 % at 1 MiB, with a median latency of
  3.2-3.5 ms against 0.08 ms and 0.16 ms for `pread` at 4 and 64 KiB (2.5 ms at 1 MiB). One
  thread does better (10.0K IOPS at 4 KiB, 74 % of `pread`). The limit is shared by the whole
  system: volumes on two drives together reach 5.2K IOPS (1.1 x one volume) while `pread`
  doubles. The same loads on XFS on the raw namespace reach 93-102 % of `pread`, and large
  sequential requests (16 MiB) on LVM were not affected during development. The hipFile
  limitations page documents LVM volumes on local NVMe as fastpath-capable and the known-issues
  page promises IOPS "in line with expectations" from 64 KiB. hipFile's library has no
  LVM-specific code, so the serialization happens below it, in the kernel side of the fastpath
  for device-mapper volumes. The reference host's root filesystem (ext4 on a two-segment LVM
  volume) is affected the same way.
- **HF-MC-02 (Level 3 statistics on the wrong GPU).** With the buffer on GPU 1 and device 0
  active, sync fastpath I/O is counted against device 0 (its UUID), and batch I/O is counted
  against device 0 even when device 1 is active; with `HIP_VISIBLE_DEVICES=7,1` the I/O shows up
  under GPU 7. Only the fallback path, which switches to the buffer's GPU since 0.5.0, counts it
  against GPU 1. The statistics record the active device of the thread that completes the I/O:
  the fastpath never switches devices, and batch requests complete on hipFile's pool threads.
- **HF-MC-02 (async fallback with another active device).** In compat mode
  `hipFileWriteAsync`/`hipFileReadAsync` with the buffer and the stream on GPU 1 fail with
  `hipFileHipDriverError` (-5011) whenever another device is active (device 0, or GPU 7 under
  `HIP_VISIBLE_DEVICES=7,1`). The 0.5.0 changelog fixed the same wrong-device problem for the
  synchronous fallback only; the async fallback launches its copy kernel without switching
  devices. The failed read still reads from the file (one read system call during the request):
  the host functions queued before the failing launch stay on the stream.
- **HF-MC-08 (`hipFileDriverClose` race).** With one reference, 8 threads calling
  `hipFileDriverClose` at the same moment get up to 6 successes (more than one in 250 of 300
  trials; up to 7 in other runs), although a second sequential close returns
  `hipFileDriverNotInitialized`. `hipFileDriverClose` checks the count and decrements it in two
  separately locked steps; the count itself stays at 0, so only the return codes are wrong,
  which hides unbalanced closes.

Findings (reported, not failing):

- **HF-MC-01.** Six GPU/drive pairs (five on the same PCIe switch, one on the same NUMA node)
  read 39.1 GB/s together, 100 % of the sum of their single-pair rates (6.5-6.6 GB/s each).
- **HF-MC-03.** One drive reads 6.5 GB/s into its same-switch GPU, a same-NUMA GPU and a GPU on
  the other socket alike: at this load the drive is the limit, not the topology.
- **HF-MC-04 (known issue).** On XFS on a raw namespace the documented small-I/O contention stays
  small: 4 KiB at 16 and 64 threads reaches 93 % and 96 % of `pread`, 16 processes 94 %, and
  16 KiB 97-99 %; from 64 KiB hipFile matches `pread` (99-116 %).
- **HF-MC-05.** A hipFile reader process holds 432 MiB resident, 2.2 x the ~200 MiB the
  known-issues page shows for a fio job process; the HIP runtime alone (after the first kernel
  launch) holds 431 MiB, `hipFileDriverOpen` adds nothing measurable and hipFile I/O about 1 MiB.
  Four threads share it (432 MiB), four processes take 1727 MiB (PSS 1565 MiB); a `pread`
  process holds 39 MiB, and every HIP process 508 MiB of VRAM.
- **HF-MC-06.** Under `RLIMIT_NOFILE` 256, 119 files register before `hipFileHandleRegister`
  returns `hipFileGetNewFDFailed`, one hipFile descriptor per file as documented. With no
  descriptor left only `hipFileHandleRegister` fails (`BufRegister`, `Read`, `DriverOpen`,
  `BatchIOSetUp` and `StreamRegister` succeed), and a first `hipFileDriverOpen` fails cleanly
  and works once descriptors are free; `hipFileUseCount` returns an undocumented -1 meanwhile.
- **HF-MC-08.** After the last close `hipFileRead` returns -1 with `errno` EINVAL (the source
  maps `hipFileDriverNotInitialized` to EINVAL "to match cuFile"), and `hipFileBufDeregister`
  returns `hipFileDriverClosing` instead of `hipFileDriverNotInitialized`.

`summary.md` has the full list.

## Prerequisites

- ROCm with hipFile 0.6.x, at least two AMD GPUs (HF-MC-02, HF-MC-03) on a P2PDMA kernel, and a
  fastpath-capable scratch directory (`--hf-scratch`).
- A C compiler (`cc` or `gcc`) for `hf_bench`; it is built once per source, `hipfile.h`,
  hipFile library and compiler command into `~/.cache/hftest/bench` (`HFTEST_BUILD_DIR`
  overrides). With `HFTEST_HIPFILE_LIB` pointing at another hipFile build, set
  `HFTEST_HIPFILE_INCLUDE` to that build's headers unless they sit in `include/` next to its
  `lib/`.
- Passwordless `sudo`, `xfsprogs`, `lvm2` and blank NVMe namespaces for the drive scenarios
  (without `--hf-allow-destructive` they run emulated or skip); one GPU per namespace is used.
- Python 3.10+ with `pytest` and `numpy`.

## How to run

```bash
cd tests/e2e/hipFile/multi_gpu_concurrency
./run.sh                                       # drive scenarios emulated on scratch
./run.sh --hf-allow-destructive --hf-nvme-devices <serial1>,<serial2>   # on NVMe
./run.sh -k "fd_limit or refcount"             # a subset
HF_EVIDENCE=1 ./run.sh --hf-allow-destructive --hf-nvme-devices ...   # also refresh logs/reference-run.txt
```

`HF_EVIDENCE=1` refreshes the reference run only from a run that can stand in for it: pytest
exit code 0 or 1, every collected test ran, none ended in an error, and none was skipped. With
`-k`, `-m`, node IDs, an emulated run or any other skip, `run.sh` says why and leaves the file
alone; `HF_EVIDENCE_FORCE=1` refreshes it anyway.

The exit code is non-zero when any test fails, and also when every selected test was skipped
(pytest exit code 5), since such a run tested nothing.

Other options: `--hf-mc-drives N` (namespaces to claim, default 8), `--hf-mc-file-gib N` (file
per namespace, default 8), `--hf-mc-seconds S` (measurement time of each IOPS and memory run,
default 3), `--hf-baseline results.json`. With six namespaces the suite takes about 5 minutes.

From the repository root, in the rocm-tests virtual environment (`requirements.txt` includes
`numpy`):

```bash
pytest tests/e2e/hipFile/multi_gpu_concurrency -v                 # drive scenarios emulated
HFTEST_ALLOW_DESTRUCTIVE=1 HFTEST_NVME_DEVICES=<serial1>,<serial2> \
  pytest tests/e2e/hipFile/multi_gpu_concurrency --gpu-state-mutations=allow -v   # on NVMe
```

- HF-MC-03 is marked `gpu_state.mutating` because it always wipes a claimed namespace, so the
  framework skips it unless `--gpu-state-mutations=allow` is given (that option cannot be
  combined with `-n`). HF-MC-01, 04 and 07 wipe namespaces only with `--hf-allow-destructive`
  and an allow-list, and otherwise run on files in the scratch directory.
- The `--hf-*` options work on this command line when the suite directory is one of the paths,
  as here. When pytest is started on a wider path such as `tests/e2e/`, use the environment
  variables (`HFTEST_ALLOW_DESTRUCTIVE`, `HFTEST_NVME_DEVICES`, `HFTEST_SCRATCH`).
- The report is written to `output/hipfile/<timestamp>/` (`summary.md`, `results.json`, `logs/`).
- The run-level checks of `run.sh` (exit code 5 when every test was skipped, the
  `HF_EVIDENCE=1` refresh) apply to `run.sh` runs only, so a framework run of other areas is
  never affected.

## Output

`results/<timestamp>/` is git-ignored and holds the output of each run. `logs/reference-run.txt`
holds the summary and console output of the reference run, recorded with hipFile 0.6.0 on
ROCm 10.2 before the suite moved to this repository; its paths and title are those of that run.

| File | Content |
| --- | --- |
| `summary.md`, `results.json` | Per-scenario outcome, regressions, findings, KPIs, raw measurements |
| `junit.xml`, `console.txt` | pytest output |
| `logs/` in `results/<timestamp>/` | Worker and `hf_bench` logs, GPU topology, pool claim and release records, block-stack commands |

## Known limitations

- The reference host has 6 usable NVMe namespaces for 8 GPUs (the others hold the root
  filesystem or other users' data), so HF-MC-01 runs 6 pairs and GPUs 1 and 7 have no drive.
- The IOPS, memory and reference-count runs (`hf_bench`, and the reads of the HF-MC-08 steps)
  do not verify data; every other read and write in the suite is verified.
- Fallback reads go through the page cache, so compat and mixed-mode bandwidth in HF-MC-07
  depends on what earlier tests left cached; their KPIs show trends, not drive speed. Each
  HF-MC-07 request is also verified on the GPU inside the timed run, so those KPIs include the
  check.
- Before hipFile 0.7.0, async I/O was not counted in the Level 3 statistics at all. HF-MC-02
  judges the attribution of async I/O whenever the statistics count it, and reports uncounted
  async I/O as a finding.
- The LVM serialization is located by layer (raw namespace vs LVM, one vs two volumes, request
  size and thread count), not traced inside the kernel.
