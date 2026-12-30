# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Case table and known-defect descriptions of the profiler fidelity and measurement cases.

Fidelity cases check that the records a profiler writes are complete and right (every kernel, copy, sample and event
the workload produced, in every output format and process); measurement cases report a cost or a driver-side count and
pass when it was measured. ``ci`` is ``nightly`` only for cases that need no privileges, one GPU and a few minutes.
"""

from __future__ import annotations

from tests.e2e.profiler._constants import ProfilerCase

# controller variables forwarded to every node command of this sub-area
FORWARDED = (
    "ROCM_TEST_PROFILER_TRACE_PROCESSOR",
    "ROCM_TEST_PROFILER_PCS_HUGE_INTERVALS",
    "ROCM_TEST_PROFILER_ROCPROF_SYS_DIR",
    "ROCM_TEST_PROFILER_UM_MIB",
    "ROCM_TEST_PROFILER_SRIOV_FORCE",
    "ROCM_TEST_PROFILER_HF_HUB",
    "ROCM_TEST_PROFILER_VLLM_MODEL",
    "ROCM_TEST_PROFILER_VLLM_PORT",
    "ROCM_TEST_PROFILER_VLLM_TP",
)

CASES: tuple[ProfilerCase, ...] = (
    ProfilerCase(
        "rpo_10_kernel_trace_completeness",
        "_case_kernel_trace_completeness",
        "every kernel and copy of a known-count workload recorded under kernel, system and inline system trace",
        binaries=("feat_app",),
        ci="nightly",
        runtime="fast",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_11_output_format_domains",
        "_case_output_format_domains",
        "the same kernel, copy and PC-sample records in csv, json, pftrace, otf2 and rocpd output",
        binaries=("feat_app",),
        ci="nightly",
        runtime="fast",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_15_child_processes",
        "_case_child_processes",
        "which child processes (spawned, spawned with _exit, forked without exec) are profiled with per-process output",
        binaries=("mp_children",),
        known=("fork_handler_deadlock",),
        ci="nightly",
        runtime="medium",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_16_perfetto_fill_policy",
        "_case_perfetto_fill_policy",
        "--perfetto-buffer-fill-policy reaches the tool and a ring buffer gives a readable file",
        binaries=("opt_app",),
        ci="nightly",
        runtime="fast",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_17_perfetto_buffer_loss",
        "_case_perfetto_buffer_loss",
        "Perfetto output that does not fit its buffer: every kernel kept or the loss reported",
        binaries=("opt_app",),
        ci="weekly",
        runtime="fast",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_18_selected_regions_nested",
        "_case_selected_regions_nested",
        "nested ROCTx profiler resume/pause with --selected-regions, with and without reference counting",
        binaries=("opt_app",),
        ci="nightly",
        runtime="fast",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_22_graph_node_types",
        "_case_graph_node_types",
        "HIP graph with kernel, copy, memset and event nodes, updated between 100 replays: every node recorded",
        binaries=("graph_nodes",),
        ci="nightly",
        runtime="fast",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_25_child_clean_env",
        "_case_child_clean_env",
        "a child started with a cleaned environment runs and is not profiled, as documented",
        binaries=("mp_children",),
        ci="nightly",
        runtime="fast",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_27_dispatch_rate_stress",
        "_case_dispatch_rate_stress",
        "500,000 tiny kernels from one thread under kernel and system trace: no record lost",
        binaries=("opt_app",),
        ci="nightly",
        runtime="medium",
        stall=600.0,
    ),
    ProfilerCase(
        "rpo_26_children_loaded_not_collecting",
        "_case_children_loaded_not_collecting",
        "children of a parent with the profiler loaded but idle (attach-ready, PyTorch) behave as with the SDK off",
        binaries=("mp_children",),
        ci="nightly",
        runtime="fast",
        stall=600.0,
    ),
    ProfilerCase(
        "rpo_28_pc_sample_loss",
        "_case_pc_sample_loss",
        "PC-sample delivery against the interval; exit and new-process start-up around long and huge intervals",
        binaries=("opt_app",),
        runtime="medium",
        stall=900.0,
    ),
    ProfilerCase(
        "rpo_29_kfd_fault_storm",
        "_case_kfd_fault_storm",
        "KFD page-fault records under a fault storm against the driver's own count",
        binaries=("feat_app",),
        ci="nightly",
        runtime="fast",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_37_pcs_xcc_and_code",
        "_case_pcs_xcc_and_code",
        "PC samples from every XCC, each inside a recorded dispatch with a decoded instruction",
        binaries=("opt_app",),
        ci="weekly",
        runtime="medium",
        stall=900.0,
    ),
    ProfilerCase(
        "rpo_38_att_preemption",
        "_case_att_preemption",
        "thread trace of long kernels while a neighbour process starts and exits on the same GPU",
        binaries=("opt_app",),
        runtime="medium",
        stall=1200.0,
    ),
    ProfilerCase(
        "rpo_41_rocprof_sys_kfd_events",
        "_case_rocprof_sys_kfd_events",
        "rocprof-sys KFD events in its rocpd database",
        binaries=("feat_app",),
        ci="nightly",
        runtime="fast",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_43_baseline_vs_baseline",
        "_case_baseline_vs_baseline",
        "harness check: two identical unprofiled configurations in alternating rounds do not differ",
        binaries=("api_overhead_bench",),
        runtime="fast",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_20_interrupts_per_kernel",
        "_case_interrupts_per_kernel",
        "GPU interrupts per kernel by source (amdgpu_iv tracepoint) without a profiler and per trace mode",
        binaries=("opt_app",),
        root=True,
        runtime="fast",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_24_image_profiler_env",
        "_case_image_profiler_env",
        "profiler-related environment set by the images of the node's running containers",
        runtime="fast",
        stall=120.0,
    ),
    ProfilerCase(
        "rpo_44_hang_fault_detection",
        "_case_hang_fault_detection",
        "harness check: the run wrapper stops a profiled program that blocks on purpose and records its thread stacks",
        binaries=("attach_queues",),
        root=True,
        runtime="fast",
        stall=900.0,
    ),
    ProfilerCase(
        "rpo_50_kineto_with_rocprof_sys",
        "_case_kineto_with_rocprof_sys",
        "torch.profiler and rocprof-sys in one process: both record GPU work or the conflict is reported",
        torch=True,
        runtime="medium",
        stall=900.0,
    ),
    ProfilerCase(
        "rpo_58_host_memory_per_mode",
        "_case_host_memory_per_mode",
        "peak host memory of the profiled process per profiling mode",
        binaries=("feat_app",),
        runtime="medium",
        stall=600.0,
    ),
    ProfilerCase(
        "rpo_58_host_memory_pcs_all_gpus",
        "_case_host_memory_per_mode",
        "peak host memory of host-trap PC sampling with every GPU of the node visible (holds every GPU)",
        binaries=("feat_app",),
        runtime="medium",
        stall=600.0,
        gpus="all",
        ci="weekly",
    ),
    ProfilerCase(
        "rpo_59_output_write_cost",
        "_case_output_write_cost",
        "output writing cost and fsync calls per short profiled process (rocpd and CSV, disk and /dev/shm)",
        binaries=("opt_app",),
        ci="nightly",
        runtime="fast",
        stall=300.0,
    ),
    ProfilerCase(
        "rpo_60_rss_growth",
        "_case_rss_growth",
        "host memory growth with 1, 2 and 4 million traced HIP calls: no per-call leak",
        binaries=("api_overhead_bench",),
        runtime="medium",
        stall=900.0,
    ),
    ProfilerCase(
        "rpo_61_launch_threads",
        "_case_launch_threads",
        "per-launch cost against 1 to 64 submitting threads, without a profiler and under kernel trace",
        binaries=("api_overhead_bench",),
        runtime="medium",
        stall=600.0,
    ),
    ProfilerCase(
        "rpo_62_profiled_processes_per_node",
        "_case_profiled_processes_per_node",
        "1 to 8 profiled processes on the node, one per GPU: run time against the number of processes",
        binaries=("opt_app",),
        runtime="medium",
        stall=600.0,
        gpus="all",
    ),
    ProfilerCase(
        "rpo_65_discard_buffer_policy",
        "_case_discard_buffer_policy",
        "rocprofiler-sdk tool with the discard buffer policy: delivered plus dropped records equal the dispatches",
        binaries=("opt_app", "libdiscard_client.so"),
        ci="nightly",
        runtime="fast",
        stall=600.0,
    ),
    ProfilerCase(
        "rpo_71_rocshmem_trace",
        "_case_rocshmem_trace",
        "rocSHMEM host-stream API records under --rocshmem-trace on two MPI ranks",
        optional=("rocshmem-demo",),
        runtime="medium",
        stall=900.0,
        gpus=2,
    ),
    ProfilerCase(
        "rpo_73_known_bad_control_graph",
        "_case_known_bad_control_graph",
        "known-bad control: in a ROCm 7.2.0 PyTorch environment the HIP-graph completeness check reports the loss",
        torch=True,
        runtime="medium",
        stall=1200.0,
    ),
    ProfilerCase(
        "rpo_80_vllm_graph_decode",
        "_case_vllm_graph_decode",
        "vLLM decode through ~1,000-node GPU graphs (70B, tensor parallel 8): equal kernels per step on every worker",
        torch=True,
        runtime="soak",
        stall=2700.0,
        gpus="all",
    ),
    ProfilerCase(
        "rpo_72_cpx_feature_set",
        "_case_cpx_feature_set",
        "19 rocprofv3 feature configurations in SPX and in CPX (partition 0, and 8 partitions visible): same records",
        binaries=("feat_app",),
        root=True,
        runtime="soak",
        stall=1800.0,
        risky=True,
        gpus="all",
    ),
    ProfilerCase(
        "rpo_93_sriov_guest_features",
        "_case_sriov_guest_features",
        "inside an SR-IOV guest every rocprofv3 feature produces its data or fails with an error",
        binaries=("feat_app",),
        runtime="medium",
        stall=900.0,
    ),
    ProfilerCase(
        "rpo_95_apu_unified_memory",
        "_case_apu_unified_memory",
        "unified memory with XNACK: KFD page-fault and unmap records against the handled faults; cost per mode",
        binaries=("um_app",),
        runtime="medium",
        stall=900.0,
    ),
)

# Known product defects, by the key the cases tag findings with (plain-English descriptions).
KNOWN_DEFECTS: dict[str, str] = {
    "discard_buffer_abort": (
        "a rocprofiler-sdk tool buffer with the discard policy aborts the application with 'buffer ... too small "
        "(size=0)' (the second internal buffer is never allocated)"
    ),
    "discard_large_buffer_segv": (
        "a rocprofiler-sdk tool buffer with the discard policy and a 1 MiB buffer kills the application with SIGSEGV "
        "(seen on Strix Halo)"
    ),
    "kineto_under_rocprof_sys": (
        "torch.profiler records no GPU events in a process that runs under rocprof-sys-run --rocm (rocprof-sys records "
        "the kernels)"
    ),
    "perfetto_fill_policy": (
        "rocprofv3 --perfetto-buffer-fill-policy is not passed to the tool (its configuration keeps the default), and "
        "a ring-buffer Perfetto trace set through the SDK variable has no readable kernel slices"
    ),
    "pcs_long_interval": (
        "host-trap PC sampling with a long interval: the process exits only after the sampling thread's sleep, and "
        "after SIGKILL of such a process every new GPU process on the node waits for the interval to end; the driver "
        "keeps only 32 bits of the interval, so 2^32 + 1,000 us samples like 1,000 us and 2^32 us is refused with a "
        "generic message; a process sampling at an interval the driver honours can stay unkillable for that interval"
    ),
    "perfetto_silent_loss": (
        "rocprofv3 Perfetto output with a small --perfetto-buffer-size or --perfetto-shmem-size-hint drops kernel "
        "records without reporting the loss (the size limits are documented; the missing report is the defect)"
    ),
}
