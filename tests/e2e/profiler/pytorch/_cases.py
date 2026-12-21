# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Case table and known-defect descriptions of the PyTorch sub-area (torch.profiler, Kineto, Triton, DDP, vLLM).

Lab cases run ``drivers/lab_torch.py <command>`` once per session and command (cases that share a command judge the
same output, as the scenarios they came from do) and judge its output with an oracle of ``_lab_oracles``. Driver cases
run one node-side driver that judges its own runs and prints a verdict line (``_driver``).
"""

from __future__ import annotations

from dataclasses import dataclass

from tests.e2e.profiler._constants import ProfilerCase

LAB = "_case_lab"
DRIVER = "_case_driver"
# the fidelity sub-area's drivers, staged too: the graph sessions runner its known-bad control and 193 share
GRAPH_STAGE = "../fidelity/drivers"


@dataclass(frozen=True)
class TorchCase(ProfilerCase):
    """A PyTorch sub-area case. lab: the lab_torch.py command (``{o}`` = output directory, ``{repeats}`` /
    ``{repeats2}`` = the repeat count, default 5 / 2, ROCM_TEST_PROFILER_REPEATS overrides both); oracle: function
    name in _lab_oracles (a FAIL it does not tag is judged by _lab.UNTAGGED); py_modules: Python modules the case
    needs (else not applicable); driver: node-side driver script with driver_args and driver_env; gpu2: the case's
    second GPU goes to the driver as PROFILER_TEST_GPU2."""

    scenario: str = ""
    lab: tuple[str, ...] = ()
    oracle: str = ""
    lab_timeout: float = 1800.0
    py_modules: tuple[str, ...] = ("torch",)
    driver: str = ""
    driver_timeout: float = 7200.0
    driver_args: tuple[str, ...] = ()
    driver_env: tuple[tuple[str, str], ...] = ()
    gpu2: bool = False


# The known defects each lab case can report, by scenario (the others report none): its oracle in _lab_oracles or its
# rule in _lab.UNTAGGED tags them; the lab cases share one module, so they are listed here.
LAB_KNOWN: dict[str, tuple[str, ...]] = {
    "t10": ("kineto_under_rocprofv3",),
    "mp05": ("forkserver_workers_crash",),
    "mp07": ("spawned_child_tprof_no_events",),
    "g02": ("tprof_graph_last_replay_lost",),
    "p12": ("carveout_lost_queue_replacement", "cu_mask_stream_exit_segv"),
    "t02": ("tprof_gpu_activity_cost",),
    "t04": ("tprof_stop_stall",),
    "com01b": ("sys_trace_allreduce_bandwidth",),
    "at06": ("pytorch_no_attach_thread",),
    "s06b": ("collection_period_hang",),
    "mp11": ("kineto_under_rocprofv3",),
    "s10": ("fork_child_buffer",),
}


def _lab(n, sid, name, desc, lab, oracle, *, timeout=1800.0, stall=600.0, py=("torch",), **kw) -> TorchCase:
    return TorchCase(
        f"rpo_{n}_{sid}_{name}",
        LAB,
        desc,
        torch=True,
        scenario=sid,
        lab=lab,
        oracle=oracle,
        lab_timeout=timeout,
        stall=stall,
        py_modules=py,
        known=LAB_KNOWN.get(sid, ()),
        **kw,
    )


TPROF = ("tprof", "{o}", "3")
# the timed torch.profiler cases (180, 185): 5 rounds (the plan's count), judged on paired-round intervals (``_rounds``)
TPROF5 = ("tprof", "{o}", "5")
FEAT_CONFIGS = (
    "kt",
    "hip",
    "hsa",
    "marker",
    "copy",
    "alloc",
    "scratch",
    "kfd_pages_xnack",
    "sys",
    "stats",
    "iter_range",
    "include",
    "pmc",
    "pmc_kreplay",
    "spm_ok",
    "att_semask",
    "pcs_csv",
    "pcs_stoch_csv",
    "fmt_all",
    "c_all_trace",
    "c_pmc_kt",
    "c_pmc_kt_period",
    "c_pcs_kt",
    "c_att_kt",
)
# weekly: these cases need a PyTorch built for the ROCm under test, which the CI provisioning does not give yet (they
# would skip in every nightly cell)
TP = {"timeout": 3600.0, "stall": 1200.0, "runtime": "medium", "ci": "weekly"}

CASES: tuple[TorchCase, ...] = (
    _lab(
        179, "t01", "tprof_cpu_activity", "torch.profiler, CPU activity only (step cost reported)", TPROF, "t01", **TP
    ),
    _lab(
        180,
        "t02",
        "tprof_gpu_activity_cost",
        "torch.profiler, CPU and GPU activity over every step: training-step cost within the whole-run limit of 5% "
        "(profiling every step is not a window; paired interval over 5 rounds)",
        TPROF5,
        "t02",
        **TP,  # weekly also because a step-time gate needs a node without other jobs
    ),
    _lab(181, "t03", "tprof_options", "torch.profiler with record_shapes (step cost reported)", TPROF, "t03", **TP),
    _lab(182, "t05", "tprof_trace_export", "torch.profiler trace export time and size (reported)", TPROF, "t05", **TP),
    _lab(183, "t16", "tprof_launch_heavy", "torch.profiler on a launch-heavy workload (reported)", TPROF, "t16", **TP),
    _lab(
        184,
        "t17",
        "tprof_register_disabled",
        "torch.profiler with ROCPROFILER_REGISTER_ENABLED=0: step cost, and no GPU events (control of the no-SDK "
        "baseline)",
        TPROF,
        "t17",
        **TP,
    ),
    _lab(
        185,
        "t04",
        "tprof_schedule_window",
        "torch.profiler schedule window: active steps within 15%, wait steps before it within 1%, recovery and "
        "start/stop stall (the area's window rules, 5 rounds)",
        TPROF5,
        "t04",
        **TP,  # weekly also because step-time gates need a node without other jobs
    ),
    _lab(
        186,
        "t08",
        "tprof_kernel_attribution",
        "every kernel attributed to its record_function range",
        TPROF,
        "t08",
        **TP,
    ),
    _lab(
        187,
        "t09",
        "tprof_kernel_copy_records",
        "torch.profiler copy records against the copies made (400 of 4 MiB)",
        TPROF,
        "t09",
        **TP,
    ),
    _lab(188, "t19", "tprof_gpu_toggle", "GPU collection switched off and on in one session", TPROF, "t19", **TP),
    _lab(
        189,
        "t06",
        "first_use_latency",
        "first-use latency of common ops with the SDK loaded and with ROCPROFILER_REGISTER_ENABLED=0 (reported)",
        ("pt", "{o}", "firstops"),
        "t06",
        ci="weekly",
        runtime="fast",
    ),
    _lab(
        190,
        "t10",
        "tprof_inside_rocprofv3",
        "torch.profiler inside rocprofv3 --kernel-trace and --sys-trace must record GPU events",
        ("pt", "{o}", "kineto"),
        "t10",
        ci="weekly",
        runtime="fast",
    ),
    _lab(
        191,
        "mp05",
        "forkserver_workers",
        "Python forkserver workers under rocprofv3 --kernel-trace exit 0 (control: the same command without rocprofv3)",
        ("pt", "{o}", "children"),
        "mp05",
        ci="weekly",
        runtime="medium",
    ),
    _lab(
        192,
        "mp07",
        "tprof_spawned_child",
        "torch.profiler in a spawned child after the parent used the GPU records GPU events",
        ("pt", "{o}", "children"),
        "mp07",
        ci="weekly",
        runtime="medium",
    ),
    _lab(
        193,
        "g02",
        "tprof_graph_replay",
        "torch.profiler on CUDA-graph replay (4 to 2,048 nodes, several processes) vs eager, and with a 20 ms wait "
        "before the stop",
        ("pt", "{o}", "graph={repeats}"),
        "g02",
        timeout=2400.0,
    ),
    _lab(
        194,
        "s04",
        "faults_under_sys_trace",
        "no GPU memory fault, crash or wrong loss of a training run under system, HIP runtime or kernel trace",
        ("pt", "{o}", "faults"),
        "s04",
        timeout=5400.0,
        stall=1200.0,
        runtime="soak",
    ),
    _lab(
        195,
        "mp09",
        "ddp_counters",
        "--pmc in a 2-rank DDP job: one counter group on every rank gives exact losses (several groups recorded only)",
        ("pt", "{o}", "ddp"),
        "mp09",
        timeout=7200.0,
        stall=1800.0,
        gpus=2,
        runtime="soak",
    ),
    _lab(
        196,
        "i11",
        "loaded_libraries",
        "ROCm libraries a PyTorch process loads",
        ("batch", "{o}", "libs"),
        "i11",
        ci="weekly",
        runtime="fast",
    ),
    _lab(
        197,
        "p12",
        "cu_carveout",
        "PyTorch CU carve-out keeps its effect under kernel, system and HIP runtime trace",
        ("batch", "{o}", "carveout"),
        "p12",
        ci="weekly",
        runtime="fast",
    ),
    _lab(
        198,
        "at06",
        "attach_pytorch",
        "rocprofv3 --attach to a PyTorch process started attach-ready records its kernels",
        ("batch", "{o}", "attach"),
        "at06",
        root=True,
        attach=True,
    ),
    _lab(
        199,
        "cb09",
        "container_feature_set",
        "rocprofv3 feature set (tracing, counters, SPM, thread trace, PC sampling, formats, combinations) inside the "
        "framework environment: kernel trace complete, the rest reported",
        ("feat", "{o}", "{feat_app}", *FEAT_CONFIGS),
        "cb09",
        timeout=7200.0,
        binaries=("feat_app",),
        runtime="soak",
    ),
    _lab(
        200,
        "com01b",
        "allreduce_per_process",
        "all-reduce bus bandwidth per message size, one process per GPU, per profiler mode: cost at the larger half of "
        "the message sizes within 5% (paired interval over 5 rounds after a warm-up run), trace rows in "
        "every profiled run",
        ("c1b", "{o}", "{repeats}", "none", "kernel", "rccl", "sys"),
        "com01b",
        timeout=5400.0,
        stall=1200.0,
        gpus="all",
        runtime="soak",
    ),
    _lab(
        201,
        "s06b",
        "collection_period_collectives",
        "collection periods and selected regions during collectives, one process per GPU: every job exits",
        ("c1b", "{o}", "{repeats}", "none", "kt_cp", "kt_sel"),
        "s06b",
        timeout=7200.0,
        stall=1200.0,
        gpus="all",
        runtime="soak",
    ),
    _lab(
        202,
        "s09",
        "vllm_profiler_windows",
        "vLLM engine profiler started and stopped 20 times",
        ("vllm", "{o}"),
        "s09",
        timeout=5400.0,
        stall=1200.0,
        py=("torch", "vllm"),
        runtime="soak",
    ),
    _lab(
        203,
        "mp11",
        "vllm_engine_tprof_under_rocprofv3",
        "vLLM engine torch.profiler trace with and without rocprofv3 --kernel-trace",
        ("vllm", "{o}"),
        "mp11",
        timeout=5400.0,
        stall=1200.0,
        py=("torch", "vllm"),
        runtime="soak",
    ),
    _lab(
        204,
        "s10",
        "vllm_hip_compiler_trace",
        "vLLM under --hip-compiler-trace with CSV and rocpd output, and with spawned workers (control)",
        ("vllm_compiler_trace", "{o}"),
        "s10",
        timeout=3600.0,
        py=("torch", "vllm"),
    ),
    TorchCase(
        "rpo_350_profiler_interaction",
        DRIVER,
        "interaction probe: 18 self-checking HIP cases (cross-stream kernels, host functions, stream churn, CU masks, "
        "event chains, blocking sync, queue wrap, threads, module unload, fork, signals, exit, cooperative launch, "
        "stream pool, big copies) without a profiler and under 10 modes including live attach sessions",
        binaries=("interaction_probe", "interaction_module.hsaco"),
        driver="interaction_driver.py",
        driver_args=("{out}",),
        driver_timeout=7200.0,
        stall=600.0,
        runtime="soak",
        known=(
            "attach_new_queue",
            "attach_signal_handlers",
            "blocking_sync_waits_spin",
            "cu_mask_dropped_queue_replacement",
            "fork_handler_deadlock",
            "module_unload_waits",
            "signal_handlers_replaced",
            "signal_flush_exit_race",
            "signal_pool_crash_pmc",
            "stream_create_pending_callback_hang",
        ),
    ),
    TorchCase(
        "rpo_360_pytorch_profiling_features",
        DRIVER,
        "PyTorch profiling features with known counts (eager, markers, torch.compile modes, @triton.jit, memory "
        "snapshot, execution trace, Kineto event limit, 2-rank all_reduce, device labels): torch.profiler, rocprofv3, "
        "Proton and their combinations report the same work",
        torch=True,
        driver="torch_features_driver.py",
        driver_args=("{out}", "{python}"),
        driver_timeout=7200.0,
        stall=1800.0,
        gpus=2,
        gpu2=True,
        runtime="soak",
        known=(
            "inductor_kernel_file_missing",
            "kineto_buffer_full_silent",
            "kineto_under_rocprofv3",
            "proton_late_exit_abort",
            "proton_late_no_data",
            "proton_late_rocprofv3",
            "tprof_device_index",
            "tprof_kernel_name_kd_suffix",
        ),
    ),
    TorchCase(
        "rpo_361_pytorch_interaction",
        DRIVER,
        "PyTorch runtime machinery under each profiler mode: DataLoader dead-worker detection, torchrun SIGTERM, "
        "Inductor autotune subprocesses, allocator stream reuse, expandable segments, graph capture, recompile while "
        "running, event timing, a GPU memory fault and a GPU trap, overlap cases",
        torch=True,
        driver="torch_interaction_driver.py",
        driver_args=("{out}", "{python}"),
        ci="weekly",  # a real GPU memory fault can disturb another process's job on the same GPU
        driver_timeout=10800.0,
        stall=1800.0,
        runtime="soak",
        known=(
            "fault_exit_hang",
            "fork_handler_deadlock",
            "pytorch_no_attach_thread",
            "shared_output_database",
            "signal_handlers_replaced",
            "tprof_fault_stop_raises",
        ),
    ),
    TorchCase(
        "rpo_362_attach_interaction",
        DRIVER,
        "attach and detach at chosen moments of a running HIP program (kernel in flight, streams churning, modules "
        "loading, graph capture open, threads launching), attacher killed or stopped, gdb, stopped targets, cycles",
        binaries=("attach_probe", "interaction_module.hsaco"),
        root=True,
        driver="attach_interaction_driver.py",
        driver_args=("{out}",),
        driver_timeout=7200.0,
        stall=1800.0,
        runtime="soak",
        known=(
            "attach_children_profiled",
            "attach_getenv_crash",
            "attach_pmc_long_kernel_abort",
            "attach_rss_growth",
            "attach_signal_handlers",
            "attach_stopped_or_traced_target",
            "attacher_killed_kills_target",
            "reattach_missing_state_abort",
        ),
    ),
    TorchCase(
        "rpo_363_torch_profiler_moments",
        DRIVER,
        "torch.profiler started and stopped at chosen moments (compiling, inside a graph capture, collective in "
        "flight, DataLoader workers, kernel running at stop, another thread launching, toggled replays) and a live "
        "attach at the same moments",
        torch=True,
        driver="torch_moments_driver.py",
        driver_args=("{out}", "{python}"),
        driver_timeout=7200.0,
        stall=1800.0,
        gpus=2,
        gpu2=True,
        runtime="soak",
        known=("profiler_start_stop_other_thread", "pytorch_no_attach_thread"),
    ),
    TorchCase(
        "rpo_367_framework_image_profiler_env",
        DRIVER,
        "profiler-relevant settings of the framework environment: preset tool libraries judged; queue interposition, "
        "debug logging, SDK switch, engine-profiler presets and whether torch loads rocprofiler-sdk reported",
        # the node's own interpreter (the environment under test); the probe reports a missing torch, so the case
        # needs no provisioned PyTorch
        py_modules=(),
        driver="image_env.py",
        driver_args=("{python}",),
        driver_timeout=600.0,
        stall=300.0,
        ci="nightly",
        runtime="fast",
    ),
)

# Known product defects and known results of this sub-area, by the key findings are tagged with (plain English).
KNOWN_DEFECTS: dict[str, str] = {
    "kineto_under_rocprofv3": (
        "torch.profiler inside rocprofv3 records no GPU activity: rocprofv3 configures rocprofiler-sdk before torch "
        "loads, and Kineto then does not register as a second tool (also the vLLM engine's torch.profiler trace)"
    ),
    "spawned_child_tprof_no_events": (
        "torch.profiler in a child started with the spawn method after the parent used the GPU records no GPU events "
        "(a known PyTorch limitation, stated in PyTorch's own tests)"
    ),
    "tprof_graph_last_replay_lost": (
        "torch.profiler can lose the last CUDA-graph replay's kernels when it stops right after the final synchronize "
        "(Kineto in torch 2.15 flushes once; a 20 ms wait before the stop avoids it)"
    ),
    "carveout_lost_queue_replacement": (
        "PyTorch's CU carve-out has no effect under rocprofv3 modes on the queue-replacement path (--sys-trace, "
        "--hip-runtime-trace): that path drops the CU masks of the application's queues; --kernel-trace keeps them"
    ),
    "pytorch_no_attach_thread": (
        "a PyTorch process started with ROCP_TOOL_ATTACH=1 has no rocp-bg-attach thread, so a live rocprofv3 --attach "
        "is refused: Kineto's exported rocprofiler_configure makes rocprofiler-register treat the process as already "
        "having a tool"
    ),
    "tprof_kernel_name_kd_suffix": (
        "torch.profiler kernel names keep the code-object descriptor suffix (.kd or ' [clone .kd]') that other tools "
        "remove"
    ),
    "tprof_device_index": (
        "torch.profiler labels kernels with the node GPU index instead of the torch device under any visible-devices "
        "mask (ROCR_ or HIP_VISIBLE_DEVICES), while the memory events and deviceProperties of the same trace use the "
        "torch device"
    ),
    "kineto_buffer_full_silent": (
        "a full Kineto buffer (ROCTRACER_MAX_EVENTS) drops records with no message at the default log level, and the "
        "limit counts kernel and launch-call records together"
    ),
    "inductor_kernel_file_missing": (
        "Inductor's Triton GEMM template kernels (triton_tem_*, max-autotune) have neither kernel_file nor kernel_hash "
        "in their torch.profiler launch ranges and an empty kernel_file in the execution trace"
    ),
    "profiler_start_stop_other_thread": (
        "kernels another thread launches while a profiler context starts or stops are lost (they never run) or a "
        "synchronize hangs; seen with torch.profiler starting and stopping and with rocprofv3 --selected-regions"
    ),
    "signal_handlers_replaced": (
        "rocprofv3 replaces the application's signal handlers: a handler the application installed does not run, "
        "sigaction reports another previous handler, SA_RESETHAND and the latest handler are not honoured"
    ),
    "tprof_fault_stop_raises": (
        "after a GPU fault under torch.profiler the profiler's stop raises the fault a second time, no trace is "
        "written and the process often crashes at exit; a CPU-only torch.profiler left running at exit can crash it "
        "with no fault at all"
    ),
    "fault_exit_hang": (
        "after a GPU fault under rocprofv3 --kernel-trace the process never exits: the profiler's completion monitor "
        "waits forever for the faulted work"
    ),
    "shared_output_database": (
        "with a fixed rocprofv3 -o, child processes of a compile job write the same rocpd database: the write fails "
        "or a compile worker is left running (intermittent)"
    ),
    "cu_mask_dropped_queue_replacement": (
        "on rocprofv3's queue-replacement path (system or HIP runtime trace, counters, PC sampling, attach-ready "
        "processes) a CU-masked HIP stream runs on every CU: the mask is dropped"
    ),
    "blocking_sync_waits_spin": (
        "under rocprofiler-sdk a blocking-sync wait (hipDeviceScheduleBlockingSync) spins a CPU core: the SDK's signal "
        "pool fills the process's KFD event table"
    ),
    "stream_create_pending_callback_hang": (
        "on rocprofv3's queue-replacement path creating a HIP stream while a host callback is pending can deadlock"
    ),
    "signal_pool_crash_pmc": (
        "rare SIGSEGV in rocprofiler-sdk's signal pool (pool<>::release) under --pmc with many launching threads"
    ),
    "attach_signal_handlers": (
        "a live rocprofv3 --attach installs its own failure-signal handlers in the target, so the target's signal "
        "handling changes"
    ),
    "attach_rss_growth": (
        "each rocprofv3 attach and detach cycle keeps about 9 MB of the target's host memory (RSS grows per cycle)"
    ),
    "reattach_missing_state_abort": (
        "a second rocprofv3 attach with other tracing options aborts the target when the first session's state file "
        "is missing"
    ),
    "attacher_killed_kills_target": (
        "an attacher killed during its injected call kills the target (SIGTRAP); an attacher ended by SIGTERM or "
        "Ctrl+C exits without detaching, so the session stays attached and later launches are traced"
    ),
    "attach_children_profiled": (
        "children the application execs after a detach, or during a session with --attach-children=false, load the "
        "profiler tool and can overwrite the session's output"
    ),
    "attach_stopped_or_traced_target": (
        "gdb hangs during a rocprofv3 attach session; an attach or detach to a stopped target waits without a message, "
        "can report ':: success' after a failed detach and loses the session's records"
    ),
    "attach_pmc_long_kernel_abort": (
        "rocprofv3 --attach with --pmc or thread trace while a kernel runs longer than about 1 s aborts the target"
    ),
    "spm_stuck_session": (
        "an SPM session can leave a process stuck in the driver (zombie or uninterruptible) until a reboot"
    ),
    "collection_period_hang": (
        "a job under rocprofv3 --collection-period may not exit: launches made while the period timer starts or stops "
        "the context are lost"
    ),
    "cu_mask_stream_exit_segv": (
        "a process that loads HIP with dlopen (Python, PyTorch) and keeps a CU-masked stream until exit is killed by "
        "SIGSEGV at exit under rocprofv3: rocprofiler-sdk's queue teardown syncs the stream's queue after the runtime "
        "is gone (PyTorch's CU carve-out keeps such a stream)"
    ),
    "signal_flush_exit_race": (
        "a program that raises SIGQUIT or SIGTERM and returns from main while rocprofv3's signal flush is still "
        "writing hangs forever or aborts reading the rocpd schema, and the profile is lost"
    ),
    "sys_trace_allreduce_bandwidth": (
        "rocprofv3 --sys-trace lowers the all-reduce bus bandwidth of a multi-GPU PyTorch job well beyond the per-call "
        "tracing cost (several times at small messages, erratically by up to half at large ones); kernel trace costs "
        "about 1%"
    ),
}

# Tagged by the lab runner after any lab run that left a process stuck in an SPM session (rare, after many SPM sessions
# on one boot), not by a case's own check: not among the cases' expected keys.
CONDITIONAL_KNOWN: tuple[str, ...] = ("spm_stuck_session",)
