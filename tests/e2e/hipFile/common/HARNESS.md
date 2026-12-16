# hipFile system-test harness (`common/`)

Shared, suite-agnostic code used by the hipFile system-level suites under
`tests/e2e/hipFile/<suite>/`. It is not a test by itself, so it has no `README.md` and
no `logs/` of its own.

The pytest plugin `hftest.plugin` is loaded in one of two ways:

- a suite's `run.sh` loads it with `-p hftest.plugin` and the suite's own `run.ini`;
- under the rocm-tests root configuration, `tests/e2e/hipFile/conftest.py` provides the same
  options, fixtures and hooks to the tests below it, and writes the report under
  `output/hipfile/<timestamp>/`.

## Layout

| Path | Purpose |
| --- | --- |
| `hftest/hip.py` | ctypes binding for the HIP runtime calls the suites need (memory, streams, events, graphs, peers) |
| `hftest/hipfile.py` | ctypes binding for `libhipfile` 0.6.x: every public API, stats L1-L3, error codes, parameter and driver-property calls |
| `hftest/kernels.hip`, `kernels.py` | GPU fill / verify / compare / busy kernels; built once per source hash and GPU arch into `~/.cache/hftest` |
| `hftest/pattern.py` | Host copy of the data pattern: every byte is a pure function of (seed, absolute offset) |
| `hftest/runner.py` | Runs a worker (one process = one hipFile configuration) with a data-path preset and returns its JSON result |
| `hftest/workerlib.py` | Helpers used inside workers (result protocol, latency percentiles, barriers, resource usage) |
| `hftest/plugin.py` | pytest plugin: options, markers, fixtures, kernel-log/AER watchdog, results recorder hooks |
| `hftest/report.py` | Writes `results.json` and `summary.md`; compares KPIs against a baseline run |
| `hftest/aistools.py` | `ais-check` / `ais-stats` wrappers and output parsers |
| `hftest/examples.py` | Builds and runs the programs shipped in `share/doc/hipfile/examples` |
| `hftest/envprobe.py` | Host inventory: OS/kernel, kernel config, IOMMU, GPUs, NVMe, PCIe paths, RDMA, bare metal / VM / container |
| `hftest/storage.py` | Block-stack builder (partitions, MD, LVM, dm-crypt, dm-multipath, loop, NVMe-oF, tmpfs) behind a data-safety gate |
| `hftest/sysmon.py` | Kernel-log watcher, PCIe AER counters, GPU/NVMe temperatures, NVMe SMART and Identify Namespace, sampled kernel stacks of a process's threads |
| `hftest/fault/` | `LD_PRELOAD` fault injector for the fastpath (`hf_fault.c`) and its builder |
| `hftest/bench/` | Native load generator (`hf_bench.c`) and its builder: IOPS, latency, process CPU time, memory per process (RSS, PSS, VRAM) and driver reference-count races, through hipFile, O_DIRECT `pread`, or O_DIRECT `pread` plus a copy to the GPU from pinned or pageable memory |
| `hftest/model.py` | Synthetic LLM shard layouts (safetensors-style and 4 KiB-aligned) |
| `workers/hfio.py` | General-purpose read/write/verify worker with per-operation fastpath/fallback accounting |
| `workers/probe.py` | Environment probe (versions, GPU count, fastpath capability of the scratch dir) |

## Data-path presets

`runner.run(worker, params, mode=...)` clears inherited `HIPFILE_*` variables and applies:

| Mode | Environment | Meaning |
| --- | --- | --- |
| `fastpath_strict` | `HIPFILE_ALLOW_COMPAT_MODE=false` | Fallback disabled: any non-fastpath I/O fails, proving every byte took the direct path |
| `auto` | none | Library default (fastpath when eligible, fallback otherwise) |
| `compat` | `HIPFILE_FORCE_COMPAT_MODE=true` | Fallback (POSIX bounce buffer) only |

`HIPFILE_STATS_LEVEL=3` is always set so workers can attribute I/O to the fastpath
(`n_nvfs_*`) or the fallback (`n_posix_*`) from `hipFileGetStatsL3()`.

All child processes start from `runner.base_env()`. If the inherited `ROCM_PATH` is
not a directory, it is replaced with the ROCm install found at import time.

Workers (`runner.spawn`/`run`) and external programs (`runner.run_cmd`) each run in their
own session. On a timeout, `runner.kill()` signals the whole process group, through
`sudo kill -s KILL -- -<pgid>` for root processes, so no descendant outlives the test.
`HFTEST_PYTHON` in a worker's environment runs that worker under another interpreter,
such as a venv with the hipfile Python package.

## Fault injection

`hftest.fault.env(mode, ...)` returns an environment that preloads `libhf_fault.so`.
The shim wraps `hipGetProcAddress` and hands libhipfile instrumented
`hipAmdFileRead` / `hipAmdFileWrite` entry points.

| `HF_FAULT_MODE` | Effect |
| --- | --- |
| `status` | Return `hipSuccess` with `status = -HF_FAULT_ERRNO` (for example `ENODEV`, `EREMOTEIO`, `EIO`) |
| `hiperror` | Return a HIP error code with status 0 |
| `short` | Forward with half the requested size (short transfer) |
| `delay` | Sleep `HF_FAULT_DELAY_US` before forwarding |
| `nosym` | Report the AIS entry points as missing (HIP runtime without AIS) |
| `off` | Inject nothing; only count calls (shows whether a binary reached the fastpath) |

`HF_FAULT_OP`, `HF_FAULT_SKIP`, `HF_FAULT_COUNT` and `HF_FAULT_EVERY` select which calls
fail. `HF_FAULT_LOG` collects one JSON summary line per process; `fault.totals(log)` sums
the call and injection counts over every process that wrote to it.

## Reporting

Tests take the `rec` fixture, a `report.TestRecord` for the current test:

| Call | Effect |
| --- | --- |
| `rec.regression(text)` | Product defect. The test keeps running so later checks still report, then fails once its body returns |
| `rec.finding(text)` | Observation for the report; does not fail the test |
| `rec.kpi(name, value, unit, better=)` | Metric; with `--hf-baseline` a drop beyond the tolerance is a KPI regression |
| `rec.info(key, value)` | Structured evidence in `results.json` |
| `rec.emulated(how)` | The platform condition was emulated; `@pytest.mark.emulated("how")` does the same |

`summary.md` lists every test's outcome (`passed (emulated)` when emulated), its
regressions and findings, and the KPI table.

## Storage safety gate

Destructive tests run only with `--hf-allow-destructive` and only on namespaces listed in
`--hf-nvme-devices` (kernel names, or controller serials for single-namespace controllers).
`storage.Pool.claim()` first takes an exclusive per-namespace lock
(`/var/tmp/hftest-nvme-<id>.lock`) and keeps it until `Pool.release()`, so two sessions,
even from different users, can never use the same drive. Under the lock, each namespace
must pass all of these checks on every claim:

- It is a whole NVMe namespace.
- It does not back `/`.
- It has no partitions, holders, mounts or swap.
- It has no `wipefs` signatures.
- Its NVMe namespace utilisation (NUSE) is below 1 GiB. For a namespace this harness
  released itself, the limit is instead the NUSE recorded right after that release: SSDs
  deallocate discarded blocks in the background, so NUSE can stay high for hours, and any
  later write would raise it.
- Sampled blocks read back all-zero.

A drive that holds data, even unlabelled, is refused. An earlier claim never exempts a
drive: if a crashed session left structures behind, the gate refuses the drive and names
the claim, and the operator clears it by hand.

Claims are keyed by namespace identity (controller serial, NSID and WWID) in
`/var/tmp/hftest-nvme-claims-$USER.json`. `Pool.release()` re-checks that identity, then
wipes signatures and discards the namespace, which returns it to the state it was found
in, and records the NUSE it reports afterwards.

### Block stacks

`storage.Stack(tag)` builds on claimed namespaces and records an undo command for every
step. `Stack.teardown()` runs them in reverse order, retrying busy devices, and returns
the steps that still failed. Names carry the `hft_<tag>_` prefix, which is how the gate
recognises holders created by the harness.

| Method | Builds |
| --- | --- |
| `partition(dev, sizes_gib)` | GPT partitions |
| `mkfs(dev, fstype)`, `mount(dev, ...)`, `tmpfs()` | ext4 (lazy inode table and journal init, no discard), XFS or btrfs; mounts under `/mnt/hftest-$USER` |
| `md(level, devices)` | MD array (metadata 1.2; redundant levels `--assume-clean`). A failed create stops any array it left and zeroes the superblocks |
| `vg(pvs)`, `lv(vg, size, lvtype, stripes, stripe_kb, mirrors, pvs, extra)` | LVM; RAID LVs, stripes, placement on given PVs. raid1/raid10 are created `--nosync` |
| `crypt(dev)` | Plain dm-crypt with a throwaway random key (no on-disk header) |
| `mpath(dev, uuid_prefix="mpath")` | Single-path dm-multipath map on a whole device. A running `multipathd` takes over maps with the `mpath-` prefix, so pass another prefix on such hosts |
| `loop(file_or_dev)` | Loop device with direct I/O |
| `scsi_debug(size_mb)` | RAM-backed SCSI disk; refuses if `scsi_debug` is already loaded |
| `nvmet_export(dev, transport)` | Exports `dev` through the in-kernel NVMe target (`loop` or `rdma`) and returns the host-side namespace |

## Unsafe kernels

On kernels with the known fastpath DMA-mapping corruption (RHEL 9.8 `el9_8`, RHEL 10.2
`el10_2`), the plugin forces `HIPFILE_FORCE_COMPAT_MODE=true` into every child process.
The session probe then reports the fastpath as unavailable, and fastpath tests fail or
skip with that reason. `--hf-allow-unsafe-kernel` lifts this for a deliberate run.

## Writing a suite

```text
<suite>/
  README.md        scenario table, prerequisites, how to run, expected results
  __init__.py      (also in tests/), so pytest imports the modules as packages
  run.ini          pytest config for run.sh (-c run.ini): hf_suite / hf_title, testpaths = tests,
                   the rocm-tests markers the suite uses. Not pytest.ini: a pytest.ini here would
                   replace the repository configuration for every pytest run on this directory.
  conftest.py      sys.path.insert(realpath(<suite>/../common)); suite options; no pytest_plugins
  run.sh           wrapper: -p hftest.plugin, tees the console log and JUnit XML into results/<ts>/
  tests/           one test module per scenario group, tests marked @pytest.mark.scenario("HF-...")
                   plus runtime.* (and gpu_state.mutating when they change host state)
  workers/         suite-specific worker processes (`hftest` is on their PYTHONPATH)
  logs/            reference-run.txt: summary and console output of one reference run
```

Results go to `<suite>/results/<timestamp>/`, which is git-ignored, or to `$HF_RESULTS`. They include
`summary.md`, `results.json`, `junit.xml`, `console.txt` and per-worker logs under
`logs/`. `HF_EVIDENCE=1 ./run.sh` also refreshes the committed `<suite>/logs/reference-run.txt`
from the run (`python3 -m hftest.evidence`): the run's `summary.md` followed by its
`console.txt`, with an oversized section truncated. Everything else stays in `results/`.
