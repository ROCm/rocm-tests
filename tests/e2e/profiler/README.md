# tests/e2e/profiler

End-to-end tests of the ROCm profiling stack (rocprofv3 and rocprofiler-sdk, rocprof-sys, rocprof-compute,
torch.profiler and Triton Proton on ROCm): overhead, perturbation, fidelity of the recorded data, data loss, hangs and
defect regressions. Each test item is one case with a fixed scenario number in its id (`rpo_<n>_<name>`).

## Layout

| Path | What |
|---|---|
| `conftest.py` | build fixture (`_profiler_build_dir`), `profiler_subarea`, `risky_gate`, `profiler_ctx`; the session-end section of known defects that did not reproduce |
| `_constants.py` | `ProfilerCase`, the defect-regression case table, `KNOWN_DEFECTS`, shared settings |
| `_context.py` | `CaseContext`: what a case gets (node helper, work directory, staged directories, programs) |
| `_runner.py` | `run_case(ctx)`: runs the case module, GPU-process checks, verdict to pytest outcome; `expected_known` (the known defects a case can report) |
| `_subarea.py` | `SubArea`, `case_param` / `case_params`, `cmake_programs` / `shared_programs` |
| `_torch_env.py` | the one PyTorch precondition of every sub-area (`check`, `torch_precondition`, `stack_mismatch`) |
| `_reference_cost.py` | the per-event profiler cost measured in the same session, the reference of launch-bound timing cases |
| `_rounds.py` | rounds of baseline and profiled jobs (warm-up, seeded order, extra rounds), the Student-t verdict on paired per-round ratios, window rules (recovery, start/stop stall); see Timing method |
| `_offline/` | offline tests of the area and of `tests/common/profiler` (`hw.cpu_only`, `ci.pr`; see Offline tests) |
| `_case_*.py` | the defect-regression cases (`run(ctx) -> Verdict`) |
| `src/` | every C/C++/HIP test program (one CMake project, built once per session) and node-side Python tools |
| `<sub>/` | sub-areas: feature combinations, feature coverage, fidelity, perturbation and stability, PyTorch, overhead; each with its own `_offline/` |

Shared helpers (verdict mapping, node-side run wrapper with process-group kill and stall limit, GPU-idle check,
hardware profile, privilege and risky gates, output readers) live in `tests/common/profiler/`; node-side drivers import
its `node_helper/` modules (process trees and bounded runs, root runs, kernel log, refusals, the rocprofv3 option list)
from the directory named by `ROCM_TEST_PROFILER_NODE_HELPER`, which every node command gets.

## Offline tests

Each layer's offline tests (no GPU: oracles on constructed results, case tables, the node helper on local processes)
are in `_offline/` next to the code they test: `tests/e2e/profiler/_offline/` for the area and for
`tests/common/profiler/` (pytest does not collect `tests/common`), `tests/e2e/profiler/<sub>/_offline/` for a
sub-area. Their module markers `hw.cpu_only` and `ci.pr` override the area's `hw.gpu` and `ci.weekly` profile, so the
GPU jobs (`ci.nightly and hw.gpu`) never select them. No CI job runs them today (no workflow selects `ci.pr` or
`hw.cpu_only`), so they are run by hand before a change is pushed; and a pull request that changes only an `_offline/`
file selects no test in the GPU jobs (every item is deselected):

```bash
python -m pytest tests/e2e/profiler -m hw.cpu_only --no-gpu
```

## Running

```bash
python -m pytest tests/e2e/profiler --rock-dir <ROCm install> --gpu-arch gfx942 -v
```

`--gpu-arch` is required (the programs are compiled for it). Environment variables:

| Variable | Effect |
|---|---|
| `ROCM_TEST_PROFILER_ALLOW_RISKY` | comma list of case ids (or `all`) allowed to run the risky cases; they also need `--gpu-state-mutations=allow` |
| `ROCM_TEST_PROFILER_KEEP_OUTPUTS=1` | keep the node work directories and bulky profiler outputs |
| `ROCM_TEST_PROFILER_REPEATS` | runs per repeated configuration (overrides each case's default) |
| `ROCM_TEST_PROFILER_REQUIRE_IDLE=1` | skip instead of warn when other GPU processes are on the node at the start |
| `ROCM_TEST_PROFILER_TRACE_PROCESSOR` | Perfetto `trace_processor_shell` for the cases that read Perfetto traces; when it is not set, the area provisions a pinned release once per session (see "Missing tools") |
| `ROCM_TEST_PROFILER_HF_HUB` | the node's Hugging Face hub cache with the test models (else the node's default cache); see "Hugging Face models" |
| `<model variable>_REVISION` | revision of a model given in a case's model variable (for example `ROCM_TEST_PROFILER_HF_LLAMA_REVISION`); unset: the revision the cache holds |
| `ROCM_TEST_PROFILER_MPIRUN` | MPI launcher of the HPC application cases (rocHPCG, LAMMPS, Laghos) and of MX8: the `mpirun` of the Open MPI the applications were built with (for example Open MPI 5 with UCX); default `mpirun` on `PATH` |
| `ROCM_TEST_PROFILER_ROCSHMEM_MPIRUN` | MPI launcher of the rocSHMEM cases (MX12, `rpo_71_rocshmem_trace`): the `mpirun` of the Open MPI the rocSHMEM demo was built with, which must have the shared-memory BTL `vader` and the PML `ob1` (Open MPI 4, as the distribution's package); default `mpirun` on `PATH`. Open MPI 5 has no `vader`, so do not point it at the HPC applications' launcher |

## Execution environment

**Nightly (`ci.nightly`): one isolated GPU on a shared node.** Nightly cases are written for a CI runner that owns one
GPU through its container's device list (only that GPU's render node, as the GitHub runners do), while other jobs use
the node's other GPUs. They use one GPU, need no root or extra privileges, and judge exact record counts or report
measurements without a limit. They run no thread trace, no SPM and no deliberate GPU faults, and PC sampling only in
one short run of a small program (`rpo_11`). Their end-of-case process check counts only processes on the test's own
GPU, and kernel-log checks (where the log is readable) count only lines that name the test's GPU or its processes;
other jobs' processes and lines are reported, not judged. Exact counter checks accept a dispatch whose extra waves are
the restored waves of a preemption (`SQ_WAVES - SQ_WAVES_RESTORED`).

Hiding GPUs with `ROCR_VISIBLE_DEVICES` alone does not isolate jobs: when a process exits, the driver briefly preempts
the queues of every process on every GPU the exiting process could open (not only the GPU it used), and PC sampling
opens a driver session on every GPU it can open. Run nightly cases in a container that sees only its GPU, or on a node
with no other GPU jobs.

```bash
python -m pytest tests/e2e/profiler -m "ci.nightly and hw.gpu and os.linux" --rock-dir <ROCm install> --gpu-arch <gfx>
```

**Weekly (`ci.weekly`): a dedicated, exclusively reserved node.** Everything else needs a node with no other GPU jobs
for the whole session:

- timing and overhead limits (1-15%) and measurements that are compared between runs;
- whole-node and multi-GPU cases (training, MPI, vLLM, partitions);
- cases that need root or passwordless sudo (attach as root, kernel log, driver tracing, device counters);
- node-wide observations: interrupt counts, the kernel log, the driver's GPU process list, device-wide counters and
  idle checks, which see every job on the node;
- thread trace, SPM (sessions per boot are limited), PC sampling (its sessions depend on other jobs on the node, and on
  launch-heavy programs it slows every process on the host, CPU-only ones included) and deliberate GPU faults (a fault
  can disturb another process's work on the same GPU).

```bash
ROCM_TEST_PROFILER_REQUIRE_IDLE=1 python -m pytest tests/e2e/profiler -m ci.weekly --rock-dir <ROCm install> --gpu-arch <gfx>
```

Run it on bare metal or in a container that sees every GPU, as root or with passwordless sudo (a command a case runs
as root, `ctx.run(..., as_root=True)`, gets only the node's base variables and the case's own by name, never the whole
environment; run such cases only on a node whose test user and paths you trust); cases that read the
driver's process list need the host pid namespace (`--pid host`), and attach cases (`ProfilerCase.attach`) need to
ptrace a process they did not start (a container needs `--cap-add SYS_PTRACE`; where the kernel refuses it they skip as
TEST PLATFORM; rocgdb cases need the same). Device-wide counting needs `CAP_PERFMON` or `CAP_SYS_ADMIN` in the
counting session (without them the driver refuses its device lock and the cases skip as TEST PLATFORM), the cgroup
observation needs a systemd user manager (`systemd-run --user --scope`). With `ROCM_TEST_PROFILER_REQUIRE_IDLE=1` a case
skips instead of measuring when another GPU process is present at its start. On Linux 6.17 and later a GPU process can
be missing from the driver's process list, so the idle check also looks for open `/dev/kfd` handles, which needs root
and the host pid namespace. If several containers on one node run SPM cases, give them one
`ROCM_TEST_PROFILER_SPM_BUDGET_FILE` on a host path.

**Risky cases: a node reserved for them, which you can power-cycle.** Some cases can reset every GPU of the node,
suspend the host or hang the kernel driver. They are marked `gpu_state.mutating` and run only when both are given:

```bash
ROCM_TEST_PROFILER_ALLOW_RISKY=<case id>[,<case id>...] \
  python -m pytest tests/e2e/profiler --gpu-state-mutations=allow -k "<case id>" --rock-dir <ROCm install> --gpu-arch <gfx>
```

Name each case on its own; `ROCM_TEST_PROFILER_ALLOW_RISKY=all` allows every risky case. Expect to reboot or
power-cycle the node afterwards if a case reports a GPU reset or a hung process.

## Hangs

A case gives every command a stall limit (`ProfilerCase.stall`, seconds without output). The node wrapper stops a run
that stays silent that long exactly like a time-out: the thread stacks of its live processes first when the case asks
for them (`stacks_on_timeout=True`; gdb, or the reason there are none), then the whole process tree, rc 124 and
`RunResult.stalled`. The case decides what the stall means and calls `ctx.node.claim_stall(result)` when it judged it
itself; every stall left unclaimed becomes a `HUNG` finding (the known fork-handler deadlock only when a fork child's
recorded stack is in rocprofiler-sdk's fork handler, else new), and the end-of-case GPU-process checks run as for any
other result.

## Timing method

Timing cases compare unprofiled and profiled jobs whose environment differs only in the profiler prefix (or the
in-process profiler they measure). `_rounds.py` holds the method every application, vLLM, HPC, torch.profiler and RCCL
case uses:

- **Order:** one discarded unprofiled warm-up job, then rounds; each round runs every mode once in a seeded random order
  (`ROCM_TEST_PROFILER_SEED`, else one seed per session, printed with the order so a run can be repeated).
- **Rounds:** at least 3 per mode (5 for single-solve HPC benchmarks and the miniapps: `ROCM_TEST_PROFILER_REPEATS`);
  while an interval straddles its limit, more rounds run up to `ROCM_TEST_PROFILER_MAX_ROUNDS` (default 5; 2 more than
  the minimum for the HPC cases). Lab drivers that run all rounds in one command (torch.profiler 180/185, RCCL 143/200)
  run 5 rounds and cannot add any.
- **Verdict:** the process run is the unit; a job's value is the median of its timed steps (ranks: the slowest rank per
  step). The interval is a Student-t interval on the paired per-round log ratios (per round, the profiled job's value
  over the unprofiled job's; differences for an added time), 95% for a comparison judged once; a comparison judged
  after every round of a session with K possible rounds uses 1 - 0.05 / K per look, so over all looks a wrong PASS or
  FAIL at the limit stays at most 2.5% each (an offline calibration test simulates the round loop at 3, 4 and 5 rounds).
  At 3 rounds the interval is wide (t with 2 degrees of freedom): noisy comparisons need rounds 4 and 5. PASS when the
  upper end is within the limit, FAIL when the lower end is above it, INCONCLUSIVE when it straddles. Time: profiled /
  unprofiled - 1; rate (throughput, bandwidth): unprofiled / profiled - 1. The mode cases (01-09, 30) use
  `run_overhead.py`'s own bootstrap over a fixed number of shuffled runs.
- **Steady state:** our drivers stamp their timed steps (`drivers/stepclock.py`: CLOCK_BOOTTIME, the trace clock), so
  kernel counts and per-dispatch costs use the records inside the timed steps only; start-up (process start to the
  first timed step) and finalization (the job's time after its result line) are reported apart from the verdict.
- **Windows** (torch.profiler, ROCTx `--selected-regions`, periodic windows): inside the window 15% for torch.profiler
  and system trace, 5% for kernel trace; before the window and from 3 steps after it 1%; recovery (the steps until the
  rolling median of 5 steps is within 1% of the unprofiled per-step median) at most 3 steps, INCONCLUSIVE whenever the
  rule already fails on the unprofiled jobs against each other (also when the profiled jobs seem to recover), not judged
  with fewer than 5 steps after the window; the start/stop stall (the slower of the first and last
  window step minus the unprofiled median step) at most one median step. Window start and stop are inside the step
  times; trace export is reported apart.
- **PyTorch reference:** the mode cases (01-05, 30) also run `no_sdk` (`ROCPROFILER_REGISTER_ENABLED=0`): plain
  PyTorch loads rocprofiler-sdk through Kineto, and that always-loaded cost is judged on the gated workloads (limit 1%).
- **Launch-bound cases** judge their added time against a per-event reference measured in the same session (see Known
  defects); the interval of the added time is compared with twice the reference (32, 47, 92 through
  `_rounds.added_cost`; 46 and 80 compare the median added time with twice the reference plus the unprofiled spread,
  `_reference_cost.judge`). A reference loop where the profiler adds no measurable time (below 1% of the loop's
  unprofiled time) gives no reference: that comparison is INCONCLUSIVE, never a 0 allowance. 80's kernels run as graph
  nodes, so its reference is the cost per node of a replayed GPU graph.

Short CI forms: production-sized rows (500 training steps, 10-minute serving rounds, 1,000 requests, open-loop load)
run reduced step counts and closed-loop load here; their results are CI-form results. GPU clocks are not pinned.

## Known defects

A failed check that is a known product defect carries a key of `KNOWN_DEFECTS` (or of the sub-area's table, whose
values are plain-English descriptions). A test whose findings all carry known keys xfails with those descriptions
(KNOWN_ISSUE in the summary); any other finding fails it. xfail is not strict: when a defect is fixed its check simply
passes.

A key tags a failure only on the defect's own signature (the exit status and the message, stack or kernel-log line the
defect describes), never a control run and never a failure merely by its position. One policy for measured costs in
every sub-area: a measured cost over a case's limit is a failure of the case unless a filed issue covers exactly that
cost; then it is a known defect with factual text. A launch-bound timing case judges its added time against a per-event
reference measured on the node in the same session (`_reference_cost.py`: the cost per kernel dispatch and per traced
API call of the case's own profiler options, from two small loops run without and with the profiler): it fails only
when the interval of its added time lies above twice that reference (straddling it is INCONCLUSIVE); its tier limit
in percent is reported, not judged.

Each case also has the keys it can report: `known=(...)` when its table entry declares them, else the keys of the
known-defect tables that its case module names as string literals, without the keys of `CONDITIONAL_KNOWN` (and a
sub-area's `conditional_known`), which tag a failure only under a node condition such as a host suspended since boot.
Cases that share one module (the coverage lab cases, the feature combinations, the PyTorch lab and driver cases)
declare `known` in their table entries; each layer's offline tests check the tables with `known_key_problems()`.

A case marks the known-defect keys whose check ran in this run (`Verdict.mark_checked(...)`) and the keys that cannot
occur here (`Verdict.mark_not_applicable(key, why)`: another GPU family, a configuration this node skipped or a
selection variable left out). When a test passes or xfails and a checked key has no finding, the verdict gets one
reported line per key:

```text
REPORTED (not judged): known defect not reproduced in this run: <key> (<description>); intermittent defects can simply not occur in one run
```

The line is in the verdict JSON (`reported`, and the keys in `known_not_reproduced`), in the test item's user
properties (`profiler_known_defects_not_reproduced`, also written to JUnit XML) and, once per test, in the session-end
section `Profiler known defects not reproduced` (`<test id> -> <keys>`). The outcome does not change. Keys of races
listed in `INTERMITTENT_KNOWN` (and a sub-area's `intermittent_known`) are only logged as `not seen in this run
(intermittent)`; not-applicable keys are only in the verdict JSON (`known_not_applicable`). A case that marks no check
gets no line: its expected keys without a finding are logged as unconfirmed. There is no line for a new failure, a skip
or an `INFRA_ERROR`: such a run may have stopped before the known checks.

When a key keeps appearing over several runs: check in the per-command logs that its configuration ran, confirm on
the defect's tracker entry that it is fixed in the build under test, then remove the key from the known-defect table
and from the case's expectation (its `known=` entry, or the tag in the case module or driver), so that a regression
fails the test again.

## Missing tools

One rule for every case (`tests/common/profiler/verdict.py`, `missing_tool`): a tool or component that belongs to the
ROCm build under test (`--rock-dir`: rocprofv3, rocprofv3-avail, rocpd, rocprof-sys, rocprof-compute, rocgdb, the
debug agent, the ROCTx library, ROCm libraries and their HIP CMake packages, `.info/version`) is INFRA_ERROR, because
that build is incomplete; a component that only some ROCm builds ship (the `-tests` package's rccl-tests such as
`all_reduce_perf`, the SDK's rocSHMEM demo source) or only newer releases ship (hipFile) is UNSUPPORTED. A tool of the
node (cmake, MPI, perf, bpftrace, docker, the traced service, the Perfetto trace processor, gdb, Python modules) is
BLOCKED and named. Before the first case takes its GPU slot, the area provisions gdb (through the framework's
`OS_DEPS`) and a pinned Perfetto `trace_processor_shell` (downloaded and checked by SHA-256 into the node user's
cache, `~/.cache/rocm-tests/perfetto/<version>/`; downloads follow `ROCM_TEST_PKG_ON_MISSING`), never failing a test
for either: the session properties `profiler_stacks_available` and `profiler_trace_processor` and the session-end
sections say what is there or why not. Without a trace processor the Perfetto checks are INCONCLUSIVE, never PASS.

## Hugging Face models

The cases that load a Hugging Face model or model configuration read it offline only (`HF_HUB_OFFLINE=1`, local files
only) at a pinned revision (`_hf.py`: the models, their revisions and the cases that use them); the tests never download
model files. A case whose files are not in the node's cache is BLOCKED (a node prerequisite) before it takes its GPU
slot, and the reason names the pre-fetch command, `hf download <model> --revision <revision>` (with `--cache-dir` when
`ROCM_TEST_PROFILER_HF_HUB` names the cache). A case's model variable (for example `ROCM_TEST_PROFILER_HF_LLAMA`)
points it at another model, at the revision in `<variable>_REVISION` or else the one the cache holds. Licenses of the
models and of the Perfetto trace processor: `NOTICES.md`.

## Programs (`src/CMakeLists.txt`)

One CMake project builds every program for `--gpu-arch` into the session build directory (`ctx.build_dir` on the
node). A program that fails to compile is left out without stopping the build; a case that lists it in
`binaries` then fails. Programs whose libraries a ROCm install may lack are built only when CMake finds them; each one
left out gets a line in `<build>/skipped_programs.txt`. A case that lists a program in `optional` and finds it missing
returns `ctx.missing_optional(<program>)`: when CMake left the program out (reason `<program> not built: <why>`, from
`skipped_programs.txt`) the missing-tool rule below decides (no MPI: BLOCKED; hipFile or the rocSHMEM demo source, which
only some ROCm builds ship: UNSUPPORTED; a library or compiler the ROCm build under test should have: INFRA_ERROR),
INFRA_ERROR when CMake meant to build it and it failed to compile (reason `<program> failed to build ...`). `ctx.program_missing(<program>)` gives the same distinction as
`(kind, reason)` (`MISSING_LEFT_OUT`, `MISSING_BUILD_FAILED`, `MISSING_NOT_LISTED`). After a build with a compile
failure the build's fingerprint is removed, so the next session rebuilds the missing programs instead of reusing the
partial build.

Building needs `cmake` on the node's `PATH` and a ROCm development install as `--rock-dir`: the ROCm `clang++` and HIP's
CMake packages (`lib/cmake/hip`, `lib/cmake/hip-lang`). Without `cmake` every case with programs is BLOCKED; without
the ROCm `clang++` or HIP's CMake packages it is INFRA_ERROR (the build under test is incomplete); both name what is
missing. The build runs before the case takes its GPU slot. A sub-area's own CMake project tolerates a program that fails to compile like the shared one. A framework image whose ROCm is the runtime-only Python package (`_rocm_sdk_core`) has
no HIP CMake packages: point `--rock-dir` at the development package (`_rocm_sdk_devel`) and install `cmake`.

| Programs | Built when |
|---|---|
| attach and fork targets, thread-trace, counter, SPM, module-unload programs of the defect regressions | always |
| `feat_app`, `opt_app`, `api_overhead_bench`, `combo_mgpu`, `thread_regions` (link the SDK's ROCTx) | always |
| `cumask_filter_bench`, `stream_cycle_repro`, `mp_children`, `event_wait_bench`, `graph_nodes`, `s07_pending`, `hip_mem_probe`, `attach_probe`, `gpu_visibility`, `c08_codependent`, `s06_lcount`, `self_time`, `hpc_miniapps`, `hpc_solvers`, `um_app`, `vram_evict`, `graph_bench`, `hyp_copy_timing`, `hyp_ext_event_timing`, `hyp_startup`, `hyp_module_load` | always |
| `libdiscard_client.so` (rocprofiler-sdk tool library, `ROCP_TOOL_LIBRARIES`), `libpreload_probe.so` (`LD_PRELOAD` probe) | always |
| `unload_wait_module.hsaco`, `interaction_module.hsaco`, `k200.hsaco` (200 kernels `k0`..`k199`) | always (`hipcc --genco`) |
| `solver_big` | rocSOLVER and rocBLAS found |
| `rccl_allreduce`, `s06_sweep` | RCCL found |
| `hipfile_roundtrip` | `include/hipfile.h` and `libhipfile` in the ROCm install |
| `hpc_fft_mpi` | MPI (C++) and rocFFT found |
| `omp_app` | the ROCm C compiler `lib/llvm/bin/amdclang` (OpenMP offload) |
| `omp_walkers` | amdclang and MPI (C) found |
| `rocshmem-demo` | rocprofiler-sdk's rocSHMEM demo source in the ROCm install, rocSHMEM and MPI (C++) found |

The usage of each program is in the comment block at the top of its source. Node-side Python tools (`src/*.py`) are
staged with the sources (`ctx.src`) and run with `ctx.tool(<script>, *args)`.

## Sub-areas

A layer of cases that is not a defect regression lives in its own sub-area `tests/e2e/profiler/<sub>/` and adds only
its own files there (its offline tests in `<sub>/_offline/`). The parent fixtures are inherited
through pytest's conftest chain; the sub-area's `conftest.py` overrides one fixture, `profiler_subarea`, with a
`SubArea`. That makes the parent fixtures and `run_case`:

- import each case's `module` from the sub-area's package (`tests.e2e.profiler.<sub>.<module>`);
- judge findings against the area's `KNOWN_DEFECTS` plus the sub-area's own (a key the area already uses with another
  text is an error; reuse the area's key when it is the same defect); keys named in `conditional_known` are left out
  of its cases' derived expected keys, like the area's `CONDITIONAL_KNOWN`, and keys in `intermittent_known` join the
  area's `INTERMITTENT_KNOWN` (see Known defects); a defect that two sub-areas report has one key, in the area's table;
- stage the sub-area directories named in `stage` on the node (`ctx.staged["<dir>"]`, `ctx.staged_path(...)`);
- forward the variables named in `forward_env` from the controller to every node command;
- look up `case.binaries` and `case.optional` in the sub-area's own CMake project first (`cmake="src"`, only for
  programs no other layer needs; `cmake_artifact` names one program it always builds), then in the shared build.

Example (`tests/e2e/profiler/combinations/`):

```python
# combinations/__init__.py: empty

# combinations/_cases.py
from tests.e2e.profiler._constants import ProfilerCase

CASES = (
    ProfilerCase(
        "rpo_310_feature_combinations_multi_gpu",
        "_case_combinations_multi_gpu",  # module in this package with run(ctx) -> Verdict
        "rocprofv3 feature pairs on a known-count workload spread over several GPUs",
        binaries=("combo_mgpu",),  # shared program, path in ctx.binaries["combo_mgpu"]
        optional=("rccl_allreduce",),  # None from ctx.optional_program: return ctx.missing_optional("rccl_allreduce")
        gpus=2,  # hw.multi_gpu + gpu_count(2)
        runtime="medium",
        stall=900.0,  # seconds without output before a run counts as hung
    ),
)
KNOWN_DEFECTS = {"combo_lost_records": "plain-English description of the product defect, no tracker ids"}

# combinations/conftest.py
import pytest

from tests.e2e.profiler._subarea import SubArea
from tests.e2e.profiler.combinations._cases import KNOWN_DEFECTS


@pytest.fixture(scope="session")
def profiler_subarea() -> SubArea:
    return SubArea.here(__file__, known_defects=KNOWN_DEFECTS, stage=("drivers",), forward_env=("ROCM_TEST_PROFILER_SEED",))

# combinations/drivers/combo_check.py: node-side Python, run by the case through ctx.tool(..., base=ctx.staged["drivers"])

# combinations/_case_combinations_multi_gpu.py
from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler._context import CaseContext


def run(ctx: CaseContext) -> Verdict:
    app = [ctx.binaries["combo_mgpu"], "2432", "2000", "0"]
    ref = ctx.run(app, cwd=ctx.work, timeout=600, label="no_profiler")
    if ref.rc != 0:
        return Verdict(INFRA_ERROR, reason=f"workload fails without a profiler (rc {ref.rc})")
    out = ctx.path("kt")
    rr = ctx.run([ctx.rocprofv3, "--kernel-trace", "-d", out, "-o", "run", "--", *app], cwd=ctx.work, timeout=600,
                 label="kernel_trace")
    summary = ctx.tool("combo_check.py", out, base=ctx.staged["drivers"])
    findings = [] if rr.rc == 0 and "ok=1" in summary else [Finding("kernel_trace", "records", summary, "combo_lost_records")]
    return Verdict.from_findings(findings, evidence={"summary": summary})

# combinations/test_combinations.py  (module docstring in the new-test header style)
import pytest

from tests.e2e.profiler._runner import run_case
from tests.e2e.profiler._subarea import case_params
from tests.e2e.profiler.combinations._cases import CASES


@pytest.mark.parametrize("case", case_params(CASES, torch=False))
def test_profiler_combination(case, risky_gate, profiler_ctx) -> None:
    run_case(profiler_ctx)
```

A PyTorch case sets `torch=True` and its test also takes `require_torch` and `torch_python` (see
`test_defect_regressions.py`); `ctx.torch_python` is the provisioned interpreter. `case_param` gives every case its
markers from the table (`runtime.*`; `hw.multi_gpu` + `gpu_count` for `gpus` other than 1; `ci.nightly`;
`gpu_state.mutating` for `risky`); the directory profile adds `hw.gpu`, `layer.debug_stack`, `ci.weekly`, `e2e.stack`,
`os.linux`. A case table may subclass `ProfilerCase` for fields of its own; the fixtures use only the base fields.
Offline checks for a layer: `cmake_programs(<dir>)` / `shared_programs()` list the programs a case table may name, and
`SubArea.here(<conftest path>, ...)` raises on a known-defect key clash or a missing staged directory.
