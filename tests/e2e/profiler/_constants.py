# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Case table and known-defect descriptions of the profiler defect-regression tests.

Each case is one test item; its id carries the case's fixed scenario number (``rpo_<n>_<name>``). ``ci`` is ``nightly``
only for cases that need no privileges, one GPU and a few minutes; the rest run weekly or by hand.
"""

from __future__ import annotations

from dataclasses import dataclass
import os

from tests.common.profiler.node_helper.exit_status import Signature

SRC_DIR = "tests/e2e/profiler/src"
BUILD_SUBDIR = "profiler"
BUILD_SENTINEL = "cu_mask_check"  # one program every build has; the build cache and partial-build check look for it
KEEP_OUTPUTS_ENV = "ROCM_TEST_PROFILER_KEEP_OUTPUTS"
REPEATS_ENV = "ROCM_TEST_PROFILER_REPEATS"
# controller variables forwarded to the node (output pruning, harness checks of the clock-gap logic, ignored monitors,
# the per-boot SPM session budget)
FORWARDED_ENV = (
    "ROCM_TEST_PROFILER_KEEP_OUTPUTS",
    "ROCM_TEST_PROFILER_CLOCK_GAP_S",
    "ROCM_TEST_PROFILER_IGNORE_GPU_PROCS",
    "ROCM_TEST_PROFILER_SPM_BUDGET_FILE",
    "ROCM_TEST_PROFILER_SPM_BUDGET_LOCK",
    "ROCM_TEST_PROFILER_SPM_MAX",
)
LEFTOVER_WAIT_S = 120.0


def repeats(default: int) -> int:
    """Runs per repeated config: ROCM_TEST_PROFILER_REPEATS overrides the case's default."""
    v = os.environ.get(REPEATS_ENV, "").strip()
    return int(v) if v.isdigit() and int(v) > 0 else default


@dataclass(frozen=True)
class ProfilerCase:
    """One defect-regression case."""

    id: str
    module: str
    description: str
    binaries: tuple[str, ...] = ()
    torch: bool = False
    root: bool = False
    attach: bool = False  # attaches a profiler to a running process (ptrace): not applicable where ptrace is refused
    # known-defect keys the case can report; None: the keys of the known-defect tables its module names
    known: tuple[str, ...] | None = None
    ci: str = "weekly"
    runtime: str = "medium"
    stall: float = 600.0
    risky: bool = False
    gpus: int | str = 1  # >1 or "all": hw.multi_gpu with gpu_count
    optional: tuple[str, ...] = ()  # programs a case can do without (built only when their libraries exist)


CASES: tuple[ProfilerCase, ...] = (
    ProfilerCase(
        "rpo_301_concurrent_counter_sessions",
        "_case_concurrent_counter_sessions",
        "device-wide counting session next to one and two rocprofv3 --pmc users, both orders; two device sessions",
        binaries=("pmc_fixed",),
        root=True,
        runtime="medium",
        stall=900.0,
    ),
    ProfilerCase(
        "rpo_302_att_consecutive_multi_gpu",
        "_case_att_consecutive_multi_gpu",
        "--att-consecutive-kernels with --att-gpu-index 0 on every GPU of the node, 40 runs: no reset, no crash",
        binaries=("att_mgpu",),
        root=True,
        runtime="soak",
        stall=1800.0,
        risky=True,
        gpus="all",
    ),
    ProfilerCase(
        "rpo_303_att_kernel_selection",
        "_case_att_kernel_selection",
        "thread-trace kernel selection: regex, exclude, name formats, iteration ranges, invalid input; consecutive "
        "kernels",
        binaries=("att_sel",),
        runtime="medium",
        stall=600.0,
    ),
    ProfilerCase(
        "rpo_304_att_gpu_index_visible",
        "_case_att_gpu_index_visible",
        "--att-gpu-index against ROCR_VISIBLE_DEVICES (one GPU; two GPUs in reverse order, kernels on HIP device 1)",
        binaries=("att_dev",),
        runtime="fast",
        stall=300.0,
        gpus="all",
    ),
    ProfilerCase(
        "rpo_305_att_target_cu",
        "_case_att_target_cu",
        "small-kernel thread trace forced onto the traced CU; a target CU that does not exist",
        binaries=("att_big",),
        ci="weekly",
        runtime="fast",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_306_pmc_perfetto_scaling",
        "_case_pmc_perfetto_scaling",
        "--pmc Perfetto output at 250, 500 and 1,000 dispatches; rocpd convert; per-dispatch values across four "
        "outputs",
        binaries=("counter_dispatch",),
        runtime="medium",
        stall=900.0,
    ),
    ProfilerCase(
        "rpo_307_spi_csn_wave_streams",
        "_case_spi_csn_wave_streams",
        "SQ_WAVES and rocprof-compute's Total Wavefronts counters per dispatch on 4 HIP streams",
        binaries=("spi_streams",),
        ci="weekly",
        runtime="fast",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_308_pmc_rows_large_solver",
        "_case_pmc_rows_large_solver",
        "rocSOLVER LU and eigensolver under --kernel-trace --pmc: solver result judged, missing counter rows reported",
        optional=("solver_big",),
        runtime="medium",
        stall=3600.0,
    ),
    ProfilerCase(
        "rpo_309_spm_interval_output",
        "_case_spm_interval_output",
        "SPM sample interval and counter options: usage error or data, SPM rows per dispatch, cost against --pmc",
        binaries=("pmc_fixed",),
        runtime="medium",
        stall=900.0,
        risky=True,
        gpus=2,
    ),
    ProfilerCase(
        "rpo_351_module_unload_wait",
        "_case_module_unload_wait",
        "hipModuleUnload while another module's kernel waits for the host: no profiler, kernel, kernel + copy, "
        "system trace",
        binaries=("unload_wait", "unload_wait_module.hsaco"),
        ci="weekly",
        runtime="fast",
        stall=600.0,
    ),
    ProfilerCase(
        "rpo_352_fork_during_signal_flush",
        "_case_fork_during_signal_flush",
        "raise(SIGTERM), then fork 400 children from 8 threads under --kernel-trace: no child may be left",
        binaries=("fork_flush",),
        ci="weekly",
        runtime="medium",
        stall=900.0,
    ),
    ProfilerCase(
        "rpo_364_tmp_dir_unwritable",
        "_case_tmp_dir_unwritable",
        "rocprofv3 with an unwritable temporary-file directory: records complete or the run refused up front with a "
        "message naming the directory; ROCPROF_TMPDIR as the workaround; rocprofv3 --doctor must see the problem",
        binaries=("interaction_probe",),
        ci="weekly",
        runtime="fast",
        stall=600.0,
    ),
    ProfilerCase(
        "rpo_365_thread_launch_selected_regions",
        "_case_thread_launch_selected_regions",
        "kernel launches from a second thread under --selected-regions: GPU atomic counter equals launches, no hang, "
        "no records outside regions",
        binaries=("thread_regions",),
        ci="weekly",
        runtime="medium",
        stall=600.0,
    ),
    ProfilerCase(
        "rpo_366_attach_new_queues",
        "_case_attach_new_queues",
        "live attach: 50 counted kernels on queues that exist at attach and on queues created after it",
        binaries=("attach_queues",),
        root=True,
        attach=True,
        runtime="medium",
        stall=600.0,
    ),
    ProfilerCase(
        "rpo_370_fork_child_buffer_file",
        "_case_fork_child_buffer_file",
        "a fork child that ends normally must not take its parent's rocprofv3 HIP API records with it",
        binaries=("fork_child_exit",),
        ci="nightly",
        runtime="medium",
        stall=600.0,
    ),
    ProfilerCase(
        "rpo_371_attach_getenv_thread",
        "_case_attach_getenv_thread",
        "rocprofv3 --attach while another thread of the target reads the environment: target survives, 10 records",
        binaries=("attach_getenv_target",),
        root=True,
        attach=True,
        runtime="fast",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_372_att_buffer_full",
        "_case_att_buffer_full",
        "thread-trace buffer limits on one long dispatch: a full buffer must be reported, a small one must not abort",
        binaries=("att_long",),
        ci="weekly",
        runtime="medium",
        stall=900.0,
    ),
    ProfilerCase(
        "rpo_373_proton_late_import_trace",
        "_case_proton_late_import_trace",
        "Triton Proton imported after PyTorch used the GPU: rocprofv3, Proton and torch.profiler keep every record",
        torch=True,
        ci="weekly",
        runtime="medium",
        stall=900.0,
    ),
    ProfilerCase(
        "rpo_374_proton_late_import_exit",
        "_case_proton_late_import_exit",
        "Triton Proton imported after PyTorch used the GPU: the process exits 0 after its checked work",
        torch=True,
        ci="weekly",
        runtime="medium",
        stall=600.0,
    ),
    ProfilerCase(
        "rpo_375_attach_sync_output_exit",
        "_case_attach_sync_output_exit",
        "rocprofv3 --attach with and without --attach-sync-output: a target exiting during its detach output",
        binaries=("attach_target",),
        root=True,
        attach=True,
        runtime="medium",
        stall=600.0,
    ),
    ProfilerCase(
        "rpo_376_roc_global_cu_mask",
        "_case_roc_global_cu_mask",
        "HIP ROC_GLOBAL_CU_MASK against ROCr HSA_CU_MASK for the same CUs (no profiler)",
        binaries=("cu_mask_check",),
        ci="nightly",
        runtime="fast",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_377_avail_sq_waves_description",
        "_case_avail_sq_waves_description",
        "the SQ_WAVES description rocprofiler-sdk shows: restored waves mentioned, no 'sum = waves started' claim",
        ci="nightly",
        runtime="fast",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_378_kineto_suspend_clock_gap",
        "_case_kineto_suspend_clock_gap",
        "torch.profiler kernels and copies on a host suspended since boot, next to rocprofv3 (not applicable without "
        "a suspend since boot)",
        torch=True,
        known=("kineto_clock_gap",),
        ci="nightly",
        runtime="fast",
        stall=600.0,
    ),
    ProfilerCase(
        "rpo_378_kineto_suspend_clock_gap_after_suspend",
        "_case_kineto_suspend_clock_gap",
        "the same after one suspend-to-idle cycle of the host (rtcwake -m freeze -s 10) when it has no gap yet",
        torch=True,
        known=("kineto_clock_gap",),
        runtime="fast",
        stall=600.0,
        risky=True,
    ),
)

# Known product defects, by the key the cases tag findings with (plain-English descriptions).
KNOWN_DEFECTS: dict[str, str] = {
    "concurrent_counter_sessions": (
        "a device-wide counting session next to rocprofv3 --pmc users on the same GPU reads too few waves and the "
        "users' per-dispatch values go wrong; two --pmc users on one GPU get wrong values; no conflict message"
    ),
    "att_consecutive_reset": (
        "rocprofv3 --att --att-consecutive-kernels on a multi-GPU node can time out GPU 0's queue preemption, after "
        "which the driver resets every GPU of the node and the application dies with SIGBUS"
    ),
    "att_selection_invalid_input": (
        "rocprofv3 --att kernel selection: an invalid --kernel-include-regex aborts the application, and the iteration "
        "ranges [4-2] and [0] are accepted without a message"
    ),
    "att_multi_kernel_fault": (
        "rocprofv3 --att on gfx1151 (Strix Halo): a program with more than one kernel faults the GPU (a page fault of "
        "the thread-trace unit) and the run hangs at exit with a queue-sync timeout, or the application gets a "
        "launch failure"
    ),
    "perfetto_counter_scaling": (
        "rocprofv3 --pmc Perfetto output grows with the square of the dispatch count; rocpd convert -f pftrace "
        "writes the same count, puts the whole-run total in every non-zero sample and can lose packets without a report"
    ),
    "wavefront_metric_one_pipe": (
        "rocprof-compute's Total Wavefronts metric on this GPU uses SPI_CSN_WAVE, which counts compute pipe 0 only, so "
        "kernels on HIP streams whose queue is on another pipe read 0 waves"
    ),
    "spm_options": (
        "rocprofv3 SPM: no --spm-sample-interval, or an interval without a unit (the documented example's form), "
        "aborts the running application instead of being refused before it starts; a counter without SPM support is "
        "dropped without a message naming it"
    ),
    "spm_interval_range": (
        "rocprofv3 SPM: an interval outside the advertised range aborts the running application instead of being "
        "refused before it starts"
    ),
    "spm_first_launch_only": (
        "with thread trace armed, even only on another GPU, SPM samples only each kernel's first launch"
    ),
    "module_unload_waits": (
        "under rocprofv3 --kernel-trace (inline queue path) hipModuleUnload waits for an unrelated kernel still "
        "running in the process"
    ),
    "fork_during_signal_flush": (
        "children forked while rocprofv3 flushes after a termination signal can stay blocked in the profiler's fork "
        "handler, keeping /dev/kfd open"
    ),
    "tmpdir_unwritable": (
        "rocprofv3 with its temporary-file directory not writable (the current directory, or a .rocprofv3 there left "
        "read-only): the application finishes, then rocprofv3's finalization aborts it and every record is lost; with "
        ".rocprofv3 present the only message is 'mmap failed with errno 22'"
    ),
    "doctor_tmpdir": (
        "rocprofv3 --doctor reports no filesystem problem for a read-only .rocprofv3 directory, or with "
        "ROCPROF_OUTPUT_PATH set elsewhere, although every profiled run from that directory aborts"
    ),
    "selected_regions_other_thread": (
        "rocprofv3 --kernel-trace with --selected-regions (or --marker-trace) and roctxProfilerResume/Pause on one "
        "thread loses kernels another thread launched successfully, or hangs"
    ),
    "attach_new_queue": (
        "a live rocprofv3 --attach with --kernel-trace records no kernel dispatched on a queue created after the "
        "attach (new stream, non-blocking stream, the null stream's first queue)"
    ),
    "fork_handler_deadlock": (
        "a child forked under rocprofv3 can deadlock in rocprofiler-sdk's fork handler (also with "
        "--disable-signal-handlers), and its parent waits for it"
    ),
    "fork_child_buffer": (
        "with HIP compiler API tracing a fork child that ends normally deletes its parent's temporary buffer file: the "
        "parent aborts at exit (ring_buffer mmap EINVAL) and its HIP API records are lost"
    ),
    "attach_getenv_crash": (
        "rocprofv3 --attach crashes a target with SIGSEGV while another of its threads reads the environment: the "
        "injected attach call runs setenv() in the running multi-threaded process (glibc 2.40 and older)"
    ),
    "att_buffer_full_silent": (
        "with every shader engine traced, a full thread-trace buffer cuts the trace with no buffer-full message (only "
        "the decoder's 'Data Lost' / 'Wave incomplete')"
    ),
    "att_small_buffer_abort": (
        "a thread-trace buffer whose per-shader-engine share is below 128 KB aborts the application instead of being "
        "refused before start-up"
    ),
    "proton_late_rocprofv3": (
        "after a late `import triton.profiler` (PyTorch already used the GPU) rocprofv3 --kernel-trace records no "
        "kernel dispatched after the import"
    ),
    "proton_late_no_data": (
        "after a late `import triton.profiler` Proton records kernel names without counts and torch.profiler records "
        "no GPU kernels"
    ),
    "proton_late_exit_abort": (
        "a code object loaded after a late `import triton.profiler` makes the process abort at exit with "
        "std::out_of_range (unordered_map::at) in rocprofiler-sdk's code-object teardown"
    ),
    "attach_exit_during_detach": (
        "a target that exits while its rocprofv3 detach output is being written aborts and loses its output (with or "
        "without --attach-sync-output; with it also later children of a process tree), while rocprofv3 prints "
        "':: success' and exits 0"
    ),
    "roc_global_cu_mask": (
        "HIP ROC_GLOBAL_CU_MASK: on GPUs with fewer than 32 CUs every mask makes hipGetDeviceCount fail; on larger "
        "GPUs masks longer than 8 hex digits run on the wrong CUs (HSA_CU_MASK for the same CUs is right)"
    ),
    "sq_waves_description": (
        "rocprofiler-sdk's SQ_WAVES description says that a sum of SQ_WAVES values is the number of waves the "
        "application started and does not mention restored waves, which the counter includes"
    ),
    "kineto_clock_gap": (
        "on a host that was suspended since boot torch.profiler drops every GPU kernel and copy: Kineto maps "
        "rocprofiler-sdk's CLOCK_BOOTTIME time stamps with a CLOCK_MONOTONIC offset"
    ),
}

# Keys that tag a failure only under a node condition (a host suspended since boot), not because the case's own check
# failed: a run without them says nothing about the defect, so they are not among a case's expected keys unless the
# case declares them (``ProfilerCase.known``).
CONDITIONAL_KNOWN: frozenset[str] = frozenset({"kineto_clock_gap"})

# Keys of races that a run that checked them can simply not hit: when not seen they are logged as "not seen in this run
# (intermittent)", not listed among the known defects not reproduced (tests/common/profiler/verdict.py).
INTERMITTENT_KNOWN: frozenset[str] = frozenset(
    {"fork_handler_deadlock", "attach_getenv_crash", "signal_pool_release_crash"}
)

# Key of a stall whose recorded stacks show a fork child inside rocprofiler-sdk's fork handler (see run_case).
FORK_HANDLER_KEY = "fork_handler_deadlock"

# A run killed by SIGSEGV whose failure-handler PC line or a captured stack frame is rocprofiler-sdk's signal pool
# release (pool<signal_t>::release): the signal-pool crash under kernel or system trace. A SIGSEGV without that frame
# in the output (no handler line, no stack) stays a new finding.
SIGNAL_POOL_RELEASE_KEY = "signal_pool_release_crash"
SIGNAL_POOL_RELEASE = Signature(
    SIGNAL_POOL_RELEASE_KEY, r"(?:PC: @|^\s*#\d+\s).*pool<[^>\n]*>::release\(", frozenset({139})
)
KNOWN_DEFECTS[SIGNAL_POOL_RELEASE_KEY] = (
    "rare SIGSEGV in rocprofiler-sdk's signal pool (pool<>::release, on the thread that completes dispatch signals) "
    "under rocprofv3 kernel or system trace, also with one launching thread; the run dies and its trace is lost"
)

# torch.profiler costs that the perturbation, PyTorch and overhead sub-areas measure (one key each, used by all three)
TPROF_STOP_STALL_KEY = "tprof_stop_stall"
TPROF_GPU_ACTIVITY_COST_KEY = "tprof_gpu_activity_cost"
KNOWN_DEFECTS.update(
    {
        TPROF_STOP_STALL_KEY: (
            "torch.profiler on ROCm: stopping a profiling window blocks the training loop for more than one step (the "
            "stop call's own CPU time, about 9-12 us per recorded GPU event), and the steps right after it stay slower"
        ),
        TPROF_GPU_ACTIVITY_COST_KEY: (
            "torch.profiler on ROCm: recording GPU activity makes every recorded training step 10-20% slower (CPU "
            "activity alone about 1%), more than rocprofv3 --kernel-trace costs on the same steps"
        ),
    }
)

# Known defects that more than one sub-area reports (the combinations and coverage sub-areas check the same options):
# one key each, defined here so that both use it and a fix or a rewording changes one entry.
KNOWN_DEFECTS.update(
    {
        "summary_output_path": (
            "rocprofv3 --summary-output-file <path> does not write the summary at the given path: it is written under "
            "the output directory as <prefix>_<name>, with '.txt' appended to a name that already ends in '.txt' (also "
            "the how-to's own example without -d/-o), and the summary for 'stderr' (the default) is printed on stdout"
        ),
        "spm_output_rocpd_only": (
            "rocprofv3 SPM data is written only to the rocpd output: with -f csv an SPM run writes no SPM file (and, "
            "with SPM alone, no kernel records), exits 0 and prints no message"
        ),
        "ompt_rocpd_only_no_warning": (
            "rocprofv3 --ompt-trace records go only to the rocpd output, as documented, but nothing at run time says "
            "so when CSV or JSON output is requested"
        ),
        "rocjpeg_rocpd_missing": (
            "rocprofv3 --rocjpeg-trace records are missing from the rocpd output (the default format); the CSV output "
            "of the same run has them"
        ),
        "forkserver_workers_crash": (
            "Python multiprocessing forkserver workers (also PyTorch data-loader workers started with the forkserver "
            "method) fail under rocprofv3 --kernel-trace: TypeError raised in signal.signal in each worker"
        ),
        "att_no_intercept_all_se": (
            "rocprofv3 --att-no-intercept with every shader engine traced aborts the application, or overflows every "
            "shader-engine buffer, hangs at exit and can reset every GPU of the node"
        ),
    }
)
