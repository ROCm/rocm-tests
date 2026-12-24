# hipFile - Observability and Tooling

System-level suite for hipFile observability and command-line tooling.

The suite checks whether the tools and APIs used to monitor hipFile report accurate results:
`ais-stats` in attach, immediate and launch modes, the three statistics API levels
(`hipFileGetStatsL1`/`L2`/`L3`), Level 3 per-GPU UUIDs against `amd-smi`, `rocprofv3` API trace
interception, and `ais-check -q` in automation. Every scenario runs real hipFile I/O whose byte
and request counts are known exactly and compares what each tool or API reports against them.

**Test type:** functional, negative and robustness system tests (statistics accuracy, concurrent
counter updates, fallback visibility, killed, stalled and malformed targets, invalid
arguments and settings, profiler trace completeness, CLI exit codes). Byte counts, traced API counts
and profiler overhead are recorded as KPIs.

```mermaid
flowchart LR
    T["pytest test"] -->|"workload, env"| W["worker process<br/>(obs_stats / obs_census)"]
    W -->|"sync, batch, fallback I/O<br/>or API census"| H["hipFile"]
    H -->|"L1 / L2 / L3 stats"| W
    A["ais-stats / rocprofv3<br/>/ ais-check / amd-smi"] -->|"attach, launch,<br/>trace or probe"| W
    W -->|"tally + stats"| T
    A -->|"report / trace / rc"| T
    T --> V{"counts, UUIDs, traces,<br/>exit codes"}
    V -->|"a pass criterion is broken"| R["FAIL"]
    V -->|"otherwise"| P["PASS"]
```

## Scenarios

| Scenario | What runs | Pass criteria |
| --- | --- | --- |
| `ais-stats` attach and launch (`test_ais_stats_attach_and_launch`) | Worker writes and reads 4 MiB, holds, then does 4 MiB sync + 4 MiB batch; `-p PID -i` and blocking `-p PID` run against the live target; then `ais-stats APP` across GPUs with an application exit status of 3 | `-i` matches bytes at the hold; blocking and launch match final bytes; GPU sections match Level 3; launch mode propagates the application's exit status |
| `ais-stats` edge cases (`test_ais_stats_edge_cases`) | 4 blocking clients on a process that is then `SIGKILL`ed; `-i` started before the first hipFile call (held and short-lived targets); `-i` on `sleep`, PID 1 and a PID above `pid_max`; `ais-stats true`; `ais-stats -i -p PID`; launch mode under `HIP_VISIBLE_DEVICES` | Killed-target clients all report the pre-kill bytes; non-hipFile and invalid targets fail non-zero; `-i -p PID` is accepted as attach mode |
| Stats API levels (`test_stats_levels_and_async_gap`) | Worker runs 6 MiB sync, 4 MiB batch and 8 unaligned fallback reads; compares L1, `L2.basic`, `L3.detailed.basic`, per-GPU sums, documented-zero fields and `ais-stats`; sweeps `HIPFILE_STATS_LEVEL` (unset, 0, 1, 2, 3, 7, `off`) | Byte and op counts agree across L1/L2/L3, `ais-stats` and application tally; unaligned reads land on POSIX fallback; documented-zero fields stay zero; level 0 counts nothing |
| GPU UUID in Level 3 (`test_gpu_uuid_in_l3`) | I/O on up to 4 GPUs; L3 UUIDs matched against `amd-smi` by PCI address; `hipDeviceGetUuid` forced to fail via `workers/uuid_fail.c` `LD_PRELOAD` shim (emulated) | UUIDs match `amd-smi` for the same PCI address; idle slots are zero; with UUID unavailable, the UUID is zero-filled and I/O is still counted |
| Profiler interception (`test_profiler_interception`) | `rocprofv3 --hipfile-trace` (rocpd `.db` output) around `workers/obs_census.py` calling all 34 public hipFile APIs; also checks `--output-format csv` | Every public hipFile API and every call appears in the rocpd trace |
| `ais-check` quiet mode (`test_ais_check_quiet`) | `ais-check -q` and `ais-check` as a regular user and as root (`sudo -n`) | No non-warning output in `-q` mode; exit code matches the full run and the printed component verdict |
| Concurrent counters (`test_stats_concurrent_threads`) | 8 threads issuing 16 MiB of synchronous writes and reads at once under `ais-stats` launch mode | No lost updates: L1, L3 and `ais-stats` byte and op counts equal what the threads issued |
| Fallback share (`test_stats_fallback_share`) | Aligned 4 MiB workload run with `HIPFILE_FORCE_COMPAT_MODE=false` and `HIPFILE_FORCE_COMPAT_MODE=true` under `ais-stats` | 0% fallback (0 L3 POSIX ops) on the fastpath and 100% fallback (4 L3 POSIX reads/writes) in compat mode |
| Dead PID after `SIGKILL` (`test_ais_stats_dead_pid`) | Target with a live stats server is `SIGKILL`ed; checks `/proc/net/unix` and runs `ais-stats -p PID -i` | Abstract socket `@AISSTATS<pid>` is gone and `ais-stats -p PID -i` fails promptly without hanging |
| Profiler overhead (`test_profiler_overhead`) | Same 8 MiB workload run 3 times plain and 3 times under `rocprofv3 --hipfile-trace`, after one unmeasured run of each | Traced runs move the exact expected bytes and produce `.db` traces; median plain time, traced time and overhead % recorded as KPIs |
| Malformed statistics peer (`test_ais_stats_malformed_peer`, 8 cases) | `ais-stats -p PID -i` against `workers/fake_stats_peer.py` (emulated), which closes early, sends a short header, no descriptor or a non-memfd, or sends an empty, short, corrupt or wrong-version statistics memfd | `ais-stats` exits non-zero within 10 s; it does not crash or print a report |
| Stalled target (`test_ais_stats_stalled_target`, 2 cases) | `ais-stats -p PID -i` against a `SIGSTOP`ped hipFile process and a peer that accepts and never answers (emulated) | `ais-stats` exits non-zero within 10 s |
| Killed idle target (`test_ais_stats_target_sigkill`) | Blocking `ais-stats -p PID` on a hipFile process that did no I/O and is then `SIGKILL`ed | `ais-stats` returns 0 within 10 s |
| Stats API with NULL (`test_stats_api_null_pointer`, 3 cases) | `hipFileGetStatsL1`/`L2`/`L3` called with a NULL output pointer | Each returns `hipFileInvalidValue` (5022) |
| Invalid settings (`test_invalid_observability_env`, 9 cases) | Out-of-range, empty or non-numeric `HIPFILE_STATS_LEVEL`, `HIPFILE_MAX_GPUS` and `HIPFILE_ROCPROFILER_REGISTER` | Driver open, `hipFileGetStatsL1` and driver close all succeed |

## Pass and fail

A test fails when one of its pass criteria is broken or a worker crashes or hangs. Otherwise it
passes.

## Data safety

The suite only writes temporary files (4-16 MiB) inside the scratch directory and never formats a
drive. When run as root, `ais-check` creates and removes its own temporary probe file on mounted
filesystems.

## Prerequisites

- ROCm with hipFile (`ais-stats`, `ais-check`) and at least one AMD GPU on a P2PDMA kernel (2 or
  more GPUs for multi-GPU launch and UUID checks).
- A fastpath-capable scratch directory (`--hf-scratch`): ext4 `data=ordered` or XFS on local NVMe.
- `amd-smi` (for UUID comparison), `rocprofv3` (for profiler tests; skipped if absent), and a C
  compiler (builds `workers/uuid_fail.c` in the scratch directory at run time).
- Passwordless `sudo` for the root `ais-check` run (skipped if unavailable).
- Python 3.10+ with `pytest` and `numpy`.

## How to run

```bash
cd tests/e2e/hipFile/observability_tooling
./run.sh                                  # whole suite, about 1 min
./run.sh -k "test_stats_"                 # a subset
HF_EVIDENCE=1 ./run.sh                    # also refresh logs/reference-run.txt
```

Workers run with `HIPFILE_STATS_LEVEL=3` unless a test overrides it (`HFTEST_STATS_LEVEL` changes
the default).

## Output

Each run writes `results/<timestamp>/` (git-ignored): `summary.md` and `results.json` (outcome and
KPIs per test), `junit.xml`, `console.txt`, and `logs/` (worker and tool output).
`logs/reference-run.txt` holds the output of the reference run.
