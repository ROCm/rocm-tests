# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Case table and known-defect descriptions of the perturbation and stability sub-area.

Perturbation: what a profiler changes for the profiled application or its neighbours (counter values, CU masks, queue
priority, clocks, CPU use of waits, speed of other processes). Stability: hangs, crashes and data loss when profiled
processes are stopped, forked, oversubscribed or run for long. Each case id carries a fixed scenario number
(``rpo_<n>_<name>``).
"""

from __future__ import annotations

from tests.e2e.profiler._constants import ProfilerCase

CASES: tuple[ProfilerCase, ...] = (
    ProfilerCase(
        "rpo_12_pmc_two_process",
        "_case_pmc_two_process",
        "per-dispatch counters (--pmc) in two processes on one GPU; preempted dispatches (restored waves) separated",
        binaries=("pmc_fixed",),
        ci="nightly",
        runtime="fast",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_13_cu_mask_queue_path",
        "_case_cu_mask_queue_path",
        "HIP stream CU masks, ROC_GLOBAL_CU_MASK and HSA_CU_MASK under the inline and queue-replacement paths",
        binaries=("cumask_filter_bench",),
        runtime="medium",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_14_sys_trace_stream_deadlock",
        "_case_stream_deadlock",
        "stream create/destroy cycles under --sys-trace and --hip-runtime-trace: hangs, classified by thread stacks "
        "(gdb with root or sudo); streams-kept-alive control",
        binaries=("stream_cycle_repro",),
        runtime="soak",
        stall=900.0,
    ),
    ProfilerCase(
        "rpo_19_blocking_wait_spin",
        "_case_blocking_wait_spin",
        "CPU use of hipDeviceScheduleBlockingSync waits under --kernel-trace and --sys-trace",
        binaries=("event_wait_bench",),
        ci="nightly",
        runtime="fast",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_21_pmc_idle_clock",
        "_case_pmc_idle_clock",
        "GPU clock and power while a profiled process holds the GPU idle (measurement; needs an idle GPU)",
        binaries=("opt_app",),
        runtime="fast",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_23_signal_stop",
        "_case_signal_stop",
        "stopping a profiled run with SIGTERM, SIGINT and SIGKILL: exit, and the trace up to the signal",
        binaries=("opt_app",),
        ci="weekly",
        runtime="fast",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_34_pcs_two_settings",
        "_case_pcs_two_settings",
        "two processes PC-sampling with different settings, on one GPU and on two",
        binaries=("opt_app",),
        runtime="medium",
        stall=600.0,
        gpus=2,
    ),
    ProfilerCase(
        "rpo_35_pcs_attach_recovery",
        "_case_pcs_attach_recovery",
        "application speed and samples across 10 PC-sampling attach and detach cycles (root or sudo)",
        binaries=("attach_target",),
        root=True,
        attach=True,
        runtime="medium",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_36_pcs_stop_under_preemption",
        "_case_pcs_stop_under_preemption",
        "PC-sampled process stopped with SIGTERM while neighbours oversubscribe the hardware queues, 20 times",
        binaries=("opt_app",),
        runtime="soak",
        stall=600.0,
    ),
    ProfilerCase(
        "rpo_39_pmc_oversubscription",
        "_case_pmc_oversubscription",
        "--pmc under hardware-queue oversubscription: every off-value dispatch explained by restored waves",
        binaries=("pmc_fixed", "opt_app"),
        ci="weekly",  # per-dispatch counts depend on preemption timing and the board: not for one GPU of a shared node
        runtime="fast",
        stall=600.0,
    ),
    ProfilerCase(
        "rpo_40_mqd_restored_after_profiling",
        "_case_mqd_restored",
        "queue MQD settings restored after --pmc and PC-sampling attach and detach; observer counters before and after "
        "(CDNA, root or sudo)",
        binaries=("attach_target", "pmc_fixed"),
        root=True,
        attach=True,
        runtime="fast",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_42_att_with_debugger",
        "_case_att_with_debugger",
        "thread trace with rocgdb attached: agents listed or the conflict named; trace written (root or sudo)",
        binaries=("attach_target",),
        root=True,
        runtime="fast",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_45_pmc_pcs_one_process",
        "_case_pmc_pcs_one_process",
        "PC sampling and --pmc in one process: refused, or exact counters with no hang or GPU fault (can hang the GPU)",
        binaries=("pmc_fixed",),
        root=True,
        runtime="medium",
        stall=600.0,
        risky=True,
    ),
    ProfilerCase(
        "rpo_46_concurrent_collectives",
        "_case_concurrent_collectives",
        "DDP with concurrent all-reduces on several streams, 4 to 8 GPUs, under kernel + RCCL trace and system trace",
        torch=True,
        runtime="soak",
        stall=1800.0,
        gpus="all",
    ),
    ProfilerCase(
        "rpo_49_tprof_start_stop",
        "_case_tprof_start_stop",
        "torch.profiler started and stopped 20 times: after-window recovery and lasting cost against control processes",
        torch=True,
        runtime="medium",
        stall=900.0,
    ),
    ProfilerCase(
        "rpo_51_tprof_queue_priority",
        "_case_tprof_queue_priority",
        "torch.profiler keeps a high-priority stream's queue priority and the queue count (KFD debugfs; root or sudo)",
        torch=True,
        root=True,
        runtime="fast",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_52_device_counter_lock_victim",
        "_case_device_counter_lock_victim",
        "device-counter session (KFD device lock) next to an unprofiled victim: victim slowdown (idle node; root or "
        "sudo)",
        binaries=("pmc_fixed", "opt_app"),
        root=True,
        runtime="medium",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_55_priority_under_sys_trace",
        "_case_priority_under_sys_trace",
        "a high-priority HIP stream's queue priority (KFD debugfs mqds) without a profiler and under --sys-trace "
        "(root or sudo, CDNA)",
        binaries=("prio_stream",),
        root=True,
        runtime="fast",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_56_pending_commands",
        "_case_pending_commands",
        "more than 256 pending commands per queue under system, HIP runtime and forced queue-replacement tracing",
        binaries=("s07_pending",),
        ci="nightly",
        runtime="fast",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_57_basic_gpu_probe",
        "_case_basic_gpu_probe",
        "basic GPU work (properties, memory info, allocations, memset) on the first visible GPU, no profiler loaded "
        "(order-independent node check)",
        binaries=("hip_mem_probe",),
        runtime="fast",
        stall=300.0,
        gpus="all",
    ),
    ProfilerCase(
        "rpo_63_pcs_neighbour_buslocks",
        "_case_pcs_neighbour_buslocks",
        "PC sampling (host trap, stochastic) in a launch-heavy process: CPU bus locks and an unprofiled victim on "
        "another GPU (idle node; root or sudo, perf)",
        binaries=("opt_app",),
        root=True,
        runtime="medium",
        stall=600.0,
        gpus=2,
    ),
    ProfilerCase(
        "rpo_64_attach_ready_collectives",
        "_case_attach_ready_collectives",
        "attach-ready all-reduce over every GPU (4 to 8), nobody attached: no GPU memory faults (rccl-tests)",
        runtime="soak",
        stall=900.0,
        gpus="all",
    ),
    ProfilerCase(
        "rpo_70_ptl_state_pmc",
        "_case_ptl_state_pmc",
        "peak-throughput limiter state before, during and after --pmc and device counting (needs an idle GPU)",
        binaries=("pmc_fixed",),
        runtime="fast",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_78_site_counter_daemon_node",
        "_case_site_counter_daemon",
        "device-counter daemon on every GPU next to users' --pmc: right, or the conflict reported (idle node; root or "
        "sudo)",
        binaries=("pmc_fixed",),
        root=True,
        runtime="medium",
        stall=900.0,
        gpus="all",
    ),
    ProfilerCase(
        "rpo_81_vllm_attach_cycles",
        "_case_vllm_attach_cycles",
        "20 rocprofv3 attach/detach captures and rocprof-sys-attach per worker on a vLLM tensor-parallel server under "
        "load (root or sudo)",
        torch=True,
        root=True,
        attach=True,
        runtime="soak",
        stall=1800.0,
        gpus="all",
    ),
    ProfilerCase(
        "rpo_82_ckpt_flight_recorder",
        "_case_ckpt_flight_recorder",
        "DDP with async checkpoints under kernel trace and a torch.profiler window, then a forced collective hang: "
        "flight-recorder dumps and traces",
        torch=True,
        runtime="soak",
        stall=1200.0,
        gpus="all",
    ),
    ProfilerCase(
        "rpo_85_training_soak_windows",
        "_case_training_soak",
        "8-hour 7B FSDP2 training with a torch.profiler and a ROCTx window every 1,000 steps: recovery, drift, memory",
        torch=True,
        runtime="soak",
        stall=5400.0,
        gpus="all",
    ),
    ProfilerCase(
        "rpo_86_serving_soak_windows",
        "_case_serving_soak",
        "8-hour vLLM tensor-parallel serving soak with a daily load curve and an engine-profiler window every 15 "
        "minutes",
        torch=True,
        runtime="soak",
        stall=3600.0,
        gpus="all",
    ),
    ProfilerCase(
        "rpo_89_large_solver_counters",
        "_case_large_solver_counters",
        "rocSOLVER LU and eigensolver on every GPU (up to 8) under --kernel-trace --pmc: completes, correct",
        optional=("solver_big",),
        runtime="soak",
        stall=3600.0,
        gpus="all",
    ),
    ProfilerCase(
        "rpo_94_fork_child_exit",
        "_case_fork_child_exit",
        "fork-without-exec children (shell substitution, Python fork) exit under kernel trace, system trace and --pmc",
        ci="nightly",
        runtime="fast",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_97_kfd_process_visibility",
        "_case_kfd_process_visibility",
        "a running GPU program exec'd from a multi-threaded parent keeps its KFD sysfs entry and amd-smi row (host "
        "pid namespace, Linux 6.17+)",
        binaries=("gpu_visibility",),
        ci="weekly",
        runtime="fast",
        stall=300.0,
    ),
)

# Known product defects of this sub-area's cases (plain-English descriptions). Cases may also use the area's keys
# (tests/e2e/profiler/_constants.py), e.g. concurrent_counter_sessions and kineto_clock_gap.
KNOWN_DEFECTS: dict[str, str] = {
    "stream_cycle_deadlock": (
        "under rocprofv3 --sys-trace or --hip-runtime-trace a HIP stream created while a completion callback of a "
        "destroyed stream is pending deadlocks the process: ROCr's async-events thread waits on a HIP lock while the "
        "main thread waits in hipStreamCreate"
    ),
    "queue_replacement_queue_properties": (
        "rocprofv3's queue-replacement path (--sys-trace, --hip-runtime-trace, --pmc) drops the queue properties HIP "
        "passes at queue creation: the stream CU mask, ROC_GLOBAL_CU_MASK and the queue priority (HSA_CU_MASK, applied "
        "by ROCr below the interception, is kept); the only message is a generic queue-replacement warning"
    ),
    "blocking_wait_spin": (
        "with hipDeviceScheduleBlockingSync, waits under rocprofv3 spin instead of sleeping once rocprofiler-sdk's "
        "signal pool has taken every KFD event of the process"
    ),
    "attach_skipped_in_pytorch_processes": (
        "rocprofv3 --attach records nothing from PyTorch processes (here vLLM's workers): PyTorch's Kineto configures "
        "rocprofiler-sdk at start-up and the attach-ready mode (ROCP_TOOL_ATTACH) is then not started"
    ),
    "rocprof_sys_attach_vllm_workers": (
        "rocprof-sys-attach to the GPU processes of a running vLLM server fails or records no kernels"
    ),
    "pcs_second_session_message": (
        "a second process asking for PC sampling with other settings on a GPU that is already sampled is refused with "
        "the generic 'configuration is not supported on any of the agents' message, which does not name the active "
        "session"
    ),
    "pcs_session_on_hidden_gpu": (
        "rocprofv3 PC sampling opens a session on every GPU of the node, also those hidden by ROCR_VISIBLE_DEVICES, so "
        "a process sampling another GPU with other settings is refused"
    ),
    "pmc_detach_leaves_perfcount": (
        "after a rocprofv3 --attach --pmc session detaches, compute_perfcount_enable stays set in the target's queue, "
        "and another --pmc process on the same GPU then over-counts SQ_WAVES on every dispatch"
    ),
    "pcs_neighbour_bus_locks": (
        "PC sampling in a launch-heavy process slows unprofiled processes elsewhere on the node (other GPUs, CPU-only "
        "work) through CPU bus locks"
    ),
    "kfd_duplicate_process_registration": (
        "on Linux 6.17 and later a process exec'd by a child of a multi-threaded process that had /dev/kfd open "
        "registers a second KFD process for the same pid: the kernel logs 'cannot create duplicate filename "
        ".../kfd/proc/<pid>', and the running program has no KFD sysfs entry and no amd-smi row"
    ),
}
