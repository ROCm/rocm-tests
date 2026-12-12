# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The workloads and the combinations that cover the rocprofv3 options.

The options themselves, their constraints and interactions are the one list in
``tests/common/profiler/node_helper/rocprofv3_options.py`` (F, GROUPS, TRACING, CONSTRAINTS, INTERACTIONS, re-exported
here); node-side and controller-side code both import this module, so it uses the standard library only.
``tests/e2e/profiler/combinations/_plan.py`` checks the combinations against the constraints.

WORKLOADS: what each workload provides (the ``needs`` of an option name these properties).
RISKY_COMBOS: combinations that are risky as a whole although they contain no risky constraint.
COMBOS: the planned runs. Each combo names a workload and its options (with values); ``standalone`` combos test a
refusal, a known break or a risky feature on its own.
"""

from __future__ import annotations

import _node_helper_path
from rocprofv3_options import CONSTRAINTS, GROUPS, INTERACTIONS, TRACING, F, feat, flag

__all__ = ["CONSTRAINTS", "GROUPS", "INTERACTIONS", "TRACING", "F", "feat", "flag"]  # the option list, re-exported
NODE_HELPER = _node_helper_path.HELPER  # where the option list was imported from

# workloads: what each provides (the program that runs it)
WORKLOADS = {
    "feat_app": {
        "desc": "feat_app: kernels, copies, allocations, scratch, HIP graph, events, managed memory, 7 ROCTx ranges "
        "(one GPU)",
        "has": {
            "kernels",
            "copies",
            "allocs",
            "scratch",
            "graph",
            "events",
            "markers",
            "managed",
            "hip",
            "hsa",
            "one_gpu",
        },
    },
    "combo_mgpu": {
        "desc": "combo_mgpu: same 18 dispatches on every visible GPU, copies, ROCTx ranges, roctxProfilerResume/Pause",
        "has": {"kernels", "copies", "markers", "regions", "hip", "hsa", "multi_gpu", "one_gpu"},
    },
    "feat_app_xnack": {
        "desc": "feat_app with HSA_XNACK=1 (page migration and faults on managed memory)",
        "has": {"kernels", "copies", "managed", "page_faults", "hip", "hsa", "markers", "one_gpu"},
    },
    "attach_target": {
        "desc": "attach_target started with ROCP_TOOL_ATTACH=1, profiled with --pid",
        "has": {"kernels", "hip", "hsa", "attach", "one_gpu"},
    },
    "mpi_app": {
        "desc": "feat_app on 2 OpenMPI ranks; custom rank variables set in reverse rank order",
        "has": {"kernels", "hip", "hsa", "mpi", "one_gpu"},
    },
    "omp_app": {"desc": "omp_app, OpenMP offload (amdclang), 10 target regions", "has": {"kernels", "ompt", "one_gpu"}},
    "rccl_app": {
        "desc": "rccl_allreduce: one process, 2 GPUs, 20 grouped all-reduce rounds, self-checking",
        "has": {"kernels", "rccl", "hip", "hsa", "multi_gpu"},
    },
    "kokkos_app": {
        "desc": "LAMMPS Kokkos HIP build (ROCM_TEST_PROFILER_LAMMPS), Lennard-Jones melt, 200 steps",
        "has": {"kernels", "kokkos", "markers", "one_gpu"},
    },
    "rocshmem_app": {
        "desc": "rocSHMEM host-stream demo from the SDK tests, 2 MPI ranks",
        "has": {"kernels", "rocshmem", "mpi"},
    },
    "torch_app": {
        "desc": "torch_steps.py: 10 training-like steps in NVTX ranges step_<i> (needs PyTorch)",
        "has": {"kernels", "markers", "hip", "one_gpu"},
    },
    "rocdecode_app": {
        "desc": "ROCm samples videodecoderaw (H.264 sample video) and jpegdecode (sample images), one run each",
        "has": {"rocdecode", "rocjpeg", "kernels"},
    },
    "hipfile_app": {
        "desc": "hipfile_roundtrip: GPU buffer to file and back, 8 rounds, verified on the GPU",
        "has": {"hipfile", "kernels"},
    },
    "none": {"desc": "no application", "has": set()},
}


# combinations that are risky as a whole although they contain no risky set (short name up to the first ':'); they run
# only when the risky gate is open, like the risky stand-alone checks
RISKY_COMBOS = {
    "MX6": "att_per_dispatch_multi_gpu: per-dispatch thread trace on three GPUs with --pmc and selected regions; on "
    "MI350X a run hung after a queue-preemption timeout and the driver reset every GPU of the node",
}
T_ALL = [
    "kernel_trace",
    "memory_copy_trace",
    "marker_trace",
    "hip_runtime_trace",
    "hip_compiler_trace",
    "hsa_core_trace",
    "hsa_amd_trace",
    "hsa_image_trace",
    "hsa_finalizer_trace",
    "memory_allocation_trace",
    "scratch_memory_trace",
    "hip_graph_trace",
    "hip_event_trace",
    "kfd_queue_trace",
    "kfd_dropped_events_trace",
]
SUMMARY = ["stats", "summary", "summary_per_domain", "summary_groups", "summary_output_file", "summary_units"]
COMMON = ["output_file", "output_dir", "output_config", "log_level", "process_sync", "disable_signal_handlers"]


def _none(*groups):
    return {f: None for g in groups for f in g}


# (id, workload, features {fid: value or None}, purpose, standalone)
COMBOS = [
    (
        "MX1",
        "feat_app",
        {
            **_none(T_ALL, SUMMARY, COMMON),
            "pmc": "single pass",
            "extra_counters": None,
            "att": None,
            "att_target_cu": "0",
            "att_simd_select": "0xF",
            "att_se_mask": "0xFFFFFFFF",
            "att_buffer_size": "default 384 MB",
            "att_resource_mode": "code-object",
            "att_serialize_all": None,
            "att_library_path": None,
            "include_regex": None,
            "exclude_regex": None,
            "iteration_range": "[2-4]",
            "kernel_rename": None,
            "format": "all five",
            "perfetto_backend": "inprocess",
            "perfetto_buffer_size": "default 1 GB",
            "perfetto_shmem_hint": "64 KB",
            "group_by_queue": None,
            "agent_index": "type-relative",
            "preload": None,
            "rocm_root": None,
        },
        "every tracing domain of feat_app + counters + thread trace with its selection options + filters + summaries + "
        "all formats",
        False,
    ),
    (
        "MX2",
        "feat_app",
        {
            **_none(T_ALL, COMMON),
            "sys_trace": None,
            "pcs_beta": None,
            "pcs_unit": "time",
            "pcs_method": "host_trap",
            "pcs_interval": "1 ms",
            "att": None,
            "att_perfcounters": "SQ_WAVES",
            "att_perfcounter_ctrl": "4",
            "att_perfcounter_target_only": None,
            "att_no_detail": None,
            "att_se_mask": "0x11111111",
            "truncate": None,
            "format": "csv rocpd",
            "minimum_output_data": None,
            "agent_index": "absolute",
        },
        "PC sampling + thread trace with perfcounters + system trace",
        False,
    ),
    (
        "MX3",
        "feat_app",
        {
            **_none(T_ALL, COMMON),
            "runtime_trace": None,
            "spm_beta": None,
            "spm": "two counters",
            "spm_interval": None,
            "spm_interval_unit": "sclk_cycles",
            "att": None,
            "att_activity": "8",
            "att_gpu_index": "one GPU",
            "mangled": None,
            "format": "rocpd",
            "agent_index": "relative",
        },
        "SPM + thread trace activity counters + runtime trace",
        False,
    ),
    (
        "MX4",
        "feat_app",
        {
            **_none(T_ALL, SUMMARY),
            "hip_trace": None,
            "hsa_trace": None,
            "pmc": "multi-pass",
            "replay_mode": "kernel",
            "kernel_replay_beta": None,
            "format": "csv",
        },
        "kernel replay with multi-pass counters + tracing",
        False,
    ),
    (
        "MX5",
        "feat_app_xnack",
        {
            "kfd_trace": None,
            "kfd_page_migration_trace": None,
            "kfd_page_mapping_trace": None,
            "memory_copy_trace": None,
            "pmc": "single pass",
            "format": "rocpd",
            "collection_period": "one period repeated",
            "collection_period_unit": None,
        },
        "KFD page faults and migration (XNACK) + counters + collection periods without kernel trace",
        False,
    ),
    (
        "MX6",
        "combo_mgpu",
        {
            "kernel_trace": None,
            "memory_copy_trace": None,
            "marker_trace": None,
            "pmc": "single pass",
            "att": None,
            "att_gpu_index": "three GPUs",
            "att_se_mask": "0x11111111",
            "selected_regions": None,
            "selected_regions_ref_count": None,
            "format": "csv",
        },
        "every GPU, shuffled ROCR_VISIBLE_DEVICES: selected regions + counters + marker-controlled thread trace",
        False,
    ),
    (
        "MX7",
        "attach_target",
        {
            "attach": None,
            "attach_duration": None,
            "attach_children": None,
            "attach_sync_output": None,
            "kernel_trace": None,
            "hip_runtime_trace": None,
            "pmc": "single pass",
            "format": "rocpd",
        },
        "attach and detach with tracing and counters",
        False,
    ),
    (
        "MX8",
        "mpi_app",
        {
            "profile_mpi_ranks": "0",
            "mpi_rank_var": None,
            "mpi_size_var": None,
            "kernel_trace": None,
            "pmc": "single pass",
            "output_file": "%pid%/%rank% keys",
            "format": "csv",
        },
        "MPI ranks: selected-rank output with custom rank variables",
        False,
    ),
    (
        "MX9",
        "omp_app",
        {"ompt_trace": "all", "kernel_trace": None, "format": "all five"},
        "OpenMP offload tracing (OMPT is documented rocpd-only: the other formats need a run-time warning)",
        False,
    ),
    (
        "MX10",
        "rccl_app",
        {"rccl_trace": None, "kernel_trace": None, "hip_runtime_trace": None, "format": "all five"},
        "RCCL tracing",
        False,
    ),
    ("MX11", "kokkos_app", {"kokkos_trace": None, "kernel_trace": None, "format": "csv"}, "Kokkos tracing", False),
    (
        "MX12",
        "rocshmem_app",
        {"rocshmem_trace": None, "kernel_trace": None, "format": "rocpd"},
        "rocSHMEM tracing",
        False,
    ),
    (
        "MX13",
        "rocdecode_app",
        {"rocdecode_trace": None, "rocjpeg_trace": None, "kernel_trace": None, "format": "all five"},
        "rocDecode (videodecoderaw, H.264 sample video) and rocJPEG (jpegdecode, sample images) tracing",
        False,
    ),
    (
        "MX14",
        "hipfile_app",
        {"hipfile_trace": None, "kernel_trace": None, "format": "all five"},
        "hipFILE round trip (GPU buffer to file and back, verified): exact API counts",
        False,
    ),
    (
        "MX15",
        "feat_app",
        {
            "kernel_trace": None,
            "memory_copy_trace": None,
            "format": "pftrace",
            "perfetto_backend": "system",
            "perfetto_buffer_size": "2 MB",
            "perfetto_fill_policy": "ring_buffer",
            "perfetto_shmem_hint": "4 KB",
            "input": "yaml",
            "sdk_version": None,
            "sdk_soversion": None,
        },
        "Perfetto options, input file, SDK version options (system backend judged only with traced running)",
        False,
    ),
    (
        "MX16",
        "feat_app_xnack",
        {
            "sys_trace": None,
            "hip_trace": None,
            "hsa_trace": None,
            "kfd_trace": None,
            "runtime_trace": None,
            "att": None,
            "att_se_mask": "0x11111111",
            "att_no_detail": None,
            "att_serialize_all": None,
            "att_buffer_size": "16 MB",
            "att_resource_mode": "hsa",
            "collection_period": "one cycle per period",
            "collection_period_unit": None,
            "include_regex": None,
            "exclude_regex": None,
            "truncate": None,
            "kernel_rename": None,
            **_none(SUMMARY),
            "format": "json",
        },
        "aggregate tracing + KFD + thread trace + collection periods + filters + summaries (no --pmc)",
        False,
    ),
    (
        "MX17",
        "feat_app",
        {
            "hip_trace": None,
            "hsa_trace": None,
            "kernel_trace": None,
            "memory_copy_trace": None,
            "pcs_beta": None,
            "pcs_unit": "cycles",
            "pcs_method": "stochastic",
            "pcs_interval": "10 ms",
            "att": None,
            "att_activity": "8",
            "att_perfcounter_target_only": None,
            "att_se_mask": "0x1",
            "att_target_cu": "1",
            "att_simd_select": "0x1",
            "iteration_range": "[1-2],[4-5]",
            "collection_period": "one cycle per period",
            "mangled": None,
            **_none(SUMMARY),
            "format": "csv",
        },
        "stochastic PC sampling + thread trace activity + collection period + summaries",
        False,
    ),
    (
        "MX18",
        "feat_app",
        {
            "sys_trace": None,
            "kfd_trace": None,
            "spm_beta": None,
            "spm": "one counter",
            "spm_interval": None,
            "spm_interval_unit": "sclk_cycles",
            "att": None,
            "att_perfcounters": "SQ_WAVES",
            "att_perfcounter_ctrl": "4",
            "att_no_detail": None,
            "include_regex": None,
            "kernel_rename": None,
            "collection_period": "one period repeated",
            **_none(SUMMARY),
            "format": "rocpd",
        },
        "SPM + thread trace perfcounters + system and KFD trace + collection periods + summaries",
        False,
    ),
    # stand-alone checks
    (
        "S1",
        "none",
        {"help": None, "version": None, "list_avail": None, "doctor": None},
        "information commands, one run each",
        True,
    ),
    (
        "S2",
        "feat_app",
        {"pmc": "single pass", "kernel_trace": None, "collection_period": "one cycle per period"},
        "counters + kernel trace + collection period (aborted the application on earlier builds)",
        True,
    ),
    (
        "S3",
        "combo_mgpu",
        {"att": None, "att_consecutive": "3", "att_gpu_index": "one GPU", "kernel_trace": None, "format": "csv"},
        "risky: consecutive-kernel thread trace (can reset every GPU of the node)",
        True,
    ),
    (
        "S4",
        "feat_app",
        {
            "pcs_beta": None,
            "pcs_unit": "cycles",
            "pcs_method": "stochastic",
            "pcs_interval": None,
            "pmc": "single pass",
        },
        "risky: PC sampling with counters in one process, documented unsupported: a refusal with a message passes; an "
        "accepted run is judged on its data and reported",
        True,
    ),
    (
        "S5",
        "feat_app",
        {"att": None, "att_no_intercept": None, "att_se_mask": "0xFFFFFFFF"},
        "risky: --att-no-intercept with every SE (aborts, or overflows every SE buffer, hangs at exit and resets every "
        "GPU of the node)",
        True,
    ),
    (
        "S6",
        "feat_app",
        {"benchmark_mode": ["execution-profile", "disabled-sdk-contexts"], "kernel_trace": None, "format": "csv"},
        "benchmark modes (hidden option), one run per mode: the run completes",
        True,
    ),
    (
        "S7",
        "feat_app",
        {
            "spm_beta": None,
            "spm": "one counter",
            "spm_interval": None,
            "spm_interval_unit": "refclk_cycles",
            "kernel_trace": None,
        },
        "SPM with refclk_cycles, documented for gfx1200 and later only: a refusal before the application starts is "
        "expected; it aborts the running application on gfx94x",
        True,
    ),
    (
        "S8",
        "feat_app",
        {"pmc": "too large", "kernel_trace": None, "format": "csv"},
        "documented one-pass limit: a group that does not fit one pass fails the job with error 38; an application "
        "abort instead of a usage error is reported as an enhancement",
        True,
    ),
]
REFUSAL_RUNS = [c for c in CONSTRAINTS if c[0] == "refused"]

# Profiling recipes: the small option subsets users run to answer one question, each with the checks that question
# depends on (in addition to the per-option checks). (id, workload, features, question, recipe checks)
RECIPES = [
    (
        "UC1",
        "feat_app",
        {"runtime_trace": None, "stats": None, "summary": None, "format": "csv rocpd"},
        "first look: where does the time go (runtime trace, statistics, summary on the console)",
        ["summary_matches_trace"],
    ),
    (
        "UC2",
        "feat_app",
        {"kernel_trace": None, "stats": None, "truncate": None, "format": "csv"},
        "kernel hot spots: calls and time per kernel",
        ["kernel_stats_match_trace"],
    ),
    (
        "UC3",
        "feat_app",
        {
            "memory_copy_trace": None,
            "memory_allocation_trace": None,
            "hip_runtime_trace": None,
            "stats": None,
            "format": "csv rocpd",
        },
        "host-device transfers: copies per direction and size, allocations, copy statistics",
        ["copy_directions_and_bytes"],
    ),
    (
        "UC4",
        "feat_app",
        {"hip_runtime_trace": None, "kernel_trace": None, "format": "csv"},
        "launch latency: every kernel tied to the HIP call that launched it",
        ["kernel_api_correlation"],
    ),
    (
        "UC5",
        "combo_mgpu",
        {
            "selected_regions": None,
            "kernel_trace": None,
            "memory_copy_trace": None,
            "marker_trace": None,
            "format": "csv",
        },
        "region of interest on every GPU: only the dispatches and copies between roctxProfilerResume and Pause",
        [],
    ),
    (
        "UC6",
        "feat_app",
        {
            "pmc": "memory",
            "replay_mode": "kernel",
            "kernel_replay_beta": None,
            "include_regex": "k_compute",
            "iteration_range": "[2-4]",
            "kernel_trace": None,
            "format": "csv",
        },
        "counter deep dive on one kernel: memory traffic of selected launches, groups checked with rocprofv3-avail "
        "pmc-check",
        ["pmc_check_agrees", "memory_counters_plausible"],
    ),
    (
        "UC7",
        "feat_app",
        {
            "pcs_beta": None,
            "pcs_unit": "time",
            "pcs_method": "host_trap",
            "pcs_interval": "1 ms",
            "kernel_trace": None,
            "truncate": None,
            "format": "csv",
        },
        "PC-sampling hot spots: the most sampled kernel is the one with the most GPU time",
        ["pcs_hotspot_matches_time"],
    ),
    (
        "UC8",
        "feat_app",
        {"sys_trace": None, "format": "pftrace otf2"},
        "timeline export for viewers: kernels and ROCTx ranges complete in Perfetto, OTF2 written",
        ["pftrace_markers"],
    ),
    (
        "UC9",
        "torch_app",
        {"kernel_trace": None, "marker_trace": None, "kernel_rename": None, "format": "csv"},
        "PyTorch step attribution: NVTX step ranges, kernels renamed after their step, the same kernels in every "
        "steady step",
        ["torch_step_attribution"],
    ),
]
