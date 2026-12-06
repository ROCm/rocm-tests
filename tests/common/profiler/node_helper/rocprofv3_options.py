# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""rocprofv3 options, the constraints between them and the interactions that change each other's results.

The one list of rocprofv3 options the profiler tests use (every entry of ``rocprofv3 --help`` of the ROCm release under
test, plus the hidden --benchmark-mode); the feature-combination catalog (``tests/e2e/profiler/combinations``) and the
feature-coverage drivers (``tests/e2e/profiler/coverage``) build on it. Node-side and controller-side code both import
it, so it uses the standard library only.

F: one entry per command-line option.
  opt       the option's spellings
  group     what the option belongs to (GROUPS)
  needs     workload properties the option needs to produce checkable data (the combination catalog's workloads)
  requires  options that must be in the same run (any one of a tuple)
  values    value variants worth covering (one per run)
  helper    the option only configures another option (not counted separately in pair coverage)
CONSTRAINTS: pairs or sets that must not share a run, with the kind:
  refused   rocprofv3 refuses with a message (source line in rocprofv3 or the tool library)
  broken    accepted but failed in the past: kept out of the maximal combinations, tested on its own
  risky     can hang or reset the GPU: own combination, on a node with nothing else on it
INTERACTIONS: compatible options that change each other's results; a combination with both checks the effect.
flag(fid): the option's first long spelling (``--kernel-trace`` for ``kernel_trace``).
"""

from __future__ import annotations

GROUPS = {
    "info": "Information commands (exit without profiling)",
    "io": "Input and output",
    "trace": "Tracing domains",
    "trace_lib": "Tracing of optional libraries (need a workload that uses them)",
    "counters": "Per-dispatch counters",
    "replay": "Kernel replay",
    "spm": "Streaming performance monitor (SPM)",
    "pcs": "PC sampling",
    "att": "Thread trace (ATT)",
    "summary": "Statistics and summaries",
    "naming": "Kernel naming",
    "filter": "Kernel filters",
    "window": "Collection windows",
    "mpi": "MPI ranks",
    "perfetto": "Perfetto output",
    "attach": "Attach to a running process",
    "advanced": "Process and tool behaviour",
}


F: dict[str, dict] = {}


def feat(fid, opt, group, needs=(), requires=(), values=(), note="", helper=False):
    F[fid] = {
        "opt": opt,
        "group": group,
        "needs": set(needs),
        "requires": list(requires),
        "values": list(values),
        "note": note,
        "helper": helper,
    }


# info commands
feat("help", "-h/--help", "info")
feat("version", "-v/--version", "info")
feat("list_avail", "-L/--list-avail", "info", note="counters, PC sampling and SPM configurations per GPU")
feat("doctor", "--doctor", "info")
# input and output
feat(
    "input",
    "-i/--input",
    "io",
    values=["json", "yaml", "txt counters"],
    note="run configuration file; pmc_groups only from here",
)
feat("output_file", "-o/--output-file", "io", values=["name", "%pid%/%rank% keys"])
feat("output_dir", "-d/--output-directory", "io", values=["path", "%hostname%/%pid% keys"])
feat(
    "format",
    "-f/--output-format",
    "io",
    values=["csv", "json", "pftrace", "otf2", "rocpd", "all five", "csv rocpd", "pftrace otf2"],
    note="domains per format differ: no KFD records in CSV, no SPM data in CSV; OMPT only in rocpd (documented)",
)
feat("output_config", "--output-config", "io")
feat("log_level", "--log-level", "io", values=["fatal", "error", "warning", "info", "trace", "env", "config"])
feat("extra_counters", "-E/--extra-counters", "io", requires=[("pmc",)], note="YAML with derived counter definitions")
# tracing
for _fid, _opt, _needs in [
    ("runtime_trace", "-r/--runtime-trace", ["kernels"]),
    ("sys_trace", "-s/--sys-trace", ["kernels"]),
    ("hip_trace", "--hip-trace", ["hip"]),
    ("marker_trace", "--marker-trace", ["markers"]),
    ("kernel_trace", "--kernel-trace", ["kernels"]),
    ("hip_graph_trace", "--hip-graph-trace", ["graph"]),
    ("hip_event_trace", "--hip-event-trace", ["events"]),
    ("memory_copy_trace", "--memory-copy-trace", ["copies"]),
    ("memory_allocation_trace", "--memory-allocation-trace", ["allocs"]),
    ("kfd_trace", "--kfd-trace", ["managed"]),
    ("scratch_memory_trace", "--scratch-memory-trace", ["scratch"]),
    ("hsa_trace", "--hsa-trace", ["hsa"]),
    ("hip_runtime_trace", "--hip-runtime-trace", ["hip"]),
    ("hip_compiler_trace", "--hip-compiler-trace", ["hip"]),
    ("hsa_core_trace", "--hsa-core-trace", ["hsa"]),
    ("hsa_amd_trace", "--hsa-amd-trace", ["hsa"]),
    ("hsa_image_trace", "--hsa-image-trace", ["hsa"]),
    ("hsa_finalizer_trace", "--hsa-finalizer-trace", ["hsa"]),
    ("kfd_page_migration_trace", "--kfd-page-migration-trace", ["page_faults"]),
    ("kfd_page_mapping_trace", "--kfd-page-mapping-trace", ["page_faults"]),
    ("kfd_queue_trace", "--kfd-queue-trace", ["kernels"]),
    ("kfd_dropped_events_trace", "--kfd-dropped-events-trace", ["kernels"]),
]:
    feat(_fid, _opt, "trace", _needs)
feat("rccl_trace", "--rccl-trace", "trace_lib", ["rccl"])
feat(
    "ompt_trace",
    "--ompt-trace",
    "trace_lib",
    ["ompt"],
    values=["all", "parallel task target"],
    note="records only in rocpd, as documented; no run-time warning for the other formats",
)
feat("kokkos_trace", "--kokkos-trace", "trace_lib", ["kokkos"], note="implies --marker-trace and --kernel-rename")
feat("rocdecode_trace", "--rocdecode-trace", "trace_lib", ["rocdecode"])
feat("rocjpeg_trace", "--rocjpeg-trace", "trace_lib", ["rocjpeg"], note="no rocJPEG records in rocpd")
feat("rocshmem_trace", "--rocshmem-trace", "trace_lib", ["rocshmem"])
feat("hipfile_trace", "--hipfile-trace", "trace_lib", ["hipfile"])
# counters, replay, SPM, PC sampling
feat(
    "pmc",
    "--pmc",
    "counters",
    ["kernels"],
    values=["single pass", "multi-pass", "memory", "too large"],
    note="single pass: SQ_WAVES GRBM_GUI_ACTIVE; multi-pass: two --pmc groups; memory: SQ_WAVES FETCH_SIZE and "
    "WRITE_SIZE (FETCH_SIZE and WRITE_SIZE do not fit one pass on gfx942); too large: FETCH_SIZE WRITE_SIZE in one "
    "group fails the job (documented one-pass limit)",
)
feat(
    "replay_mode",
    "--replay-mode",
    "replay",
    requires=[("pmc",), ("kernel_replay_beta",)],
    values=["kernel", "application"],
)
feat("kernel_replay_beta", "--kernel-replay-beta-enabled", "replay", requires=[("replay_mode",)])
feat("spm_beta", "--spm-beta-enabled", "spm", requires=[("spm",)])
feat(
    "spm",
    "--spm",
    "spm",
    ["kernels"],
    requires=[("spm_beta",), ("spm_interval",), ("spm_interval_unit",)],
    values=["one counter", "two counters"],
    note="without an interval or a unit the application aborts",
)
feat("spm_interval", "--spm-sample-interval", "spm", requires=[("spm",)])
feat(
    "spm_interval_unit",
    "--spm-sample-interval-unit",
    "spm",
    requires=[("spm_interval",)],
    values=["sclk_cycles", "refclk_cycles"],
    note="refclk_cycles works only on gfx1200, gfx1201 and gfx1250; elsewhere, like an interval outside the advertised "
    "32-65,504 sclk cycles on gfx942 and gfx950, the application aborts with 'Invalid input parameter'",
)
feat("pcs_beta", "--pc-sampling-beta-enabled", "pcs", requires=[("pcs_unit",), ("pcs_method",), ("pcs_interval",)])
feat(
    "pcs_unit",
    "--pc-sampling-unit",
    "pcs",
    ["kernels"],
    requires=[("pcs_beta",)],
    values=["time", "cycles", "instructions"],
)
feat(
    "pcs_method",
    "--pc-sampling-method",
    "pcs",
    ["kernels"],
    requires=[("pcs_beta",)],
    values=["host_trap", "stochastic"],
)
feat("pcs_interval", "--pc-sampling-interval", "pcs", requires=[("pcs_beta",)], values=["100 us", "1 ms", "10 ms"])
# thread trace
feat("att", "--att/--advanced-thread-trace", "att", ["kernels"])
for _fid, _opt, _vals in [
    ("att_no_intercept", "--att-no-intercept", []),
    ("att_library_path", "--att-library-path", []),
    ("att_target_cu", "--att-target-cu", ["0", "1"]),
    ("att_simd_select", "--att-simd-select", ["0x1", "0xF"]),
    ("att_buffer_size", "--att-buffer-size", ["16 MB", "default 384 MB"]),
    ("att_resource_mode", "--att-resource-mode", ["default", "hsa", "code-object"]),
    ("att_se_mask", "--att-shader-engine-mask", ["0x1", "0x11111111", "0xFFFFFFFF"]),
    ("att_gpu_index", "--att-gpu-index", ["one GPU", "three GPUs"]),
    ("att_perfcounters", "--att-perfcounters", ["SQ_WAVES"]),
    ("att_perfcounter_ctrl", "--att-perfcounter-ctrl", ["4"]),
    ("att_perfcounter_target_only", "--att-perfcounter-target-only", []),
    ("att_activity", "--att-activity", ["8"]),
    ("att_serialize_all", "--att-serialize-all", []),
    ("att_no_detail", "--att-no-detail", []),
]:
    feat(_fid, _opt, "att", requires=[("att",)], values=_vals)
F["att_perfcounters"]["requires"].append(("att_perfcounter_ctrl",))
F["att_perfcounter_ctrl"]["requires"].append(("att_perfcounters",))
F["att_perfcounter_target_only"]["requires"].append(("att_perfcounters", "att_activity"))
feat(
    "att_consecutive",
    "--att-consecutive-kernels",
    "att",
    ["kernels"],
    requires=[("att",)],
    values=["1", "3"],
    note="can reset every GPU of the node; batches can overfill",
)
# options that only configure another option: not counted separately in pair coverage
for _h in (
    "kernel_replay_beta",
    "spm_beta",
    "spm_interval",
    "spm_interval_unit",
    "pcs_unit",
    "pcs_method",
    "pcs_interval",
    "att_perfcounter_ctrl",
    "att_library_path",
):
    F[_h]["helper"] = True
# summaries
TRACING = (
    "runtime_trace",
    "sys_trace",
    "hip_trace",
    "marker_trace",
    "kernel_trace",
    "memory_copy_trace",
    "hsa_trace",
    "hip_runtime_trace",
    "kfd_trace",
    "memory_allocation_trace",
    "scratch_memory_trace",
)
feat("stats", "--stats", "summary", requires=[TRACING])
feat("summary", "-S/--summary", "summary", requires=[TRACING])
feat("summary_per_domain", "-D/--summary-per-domain", "summary", requires=[TRACING])
feat("summary_groups", "--summary-groups", "summary", requires=[TRACING], values=["KERNEL_DISPATCH|MEMORY_COPY"])
feat(
    "summary_output_file",
    "--summary-output-file",
    "summary",
    requires=[("summary", "summary_per_domain", "summary_groups")],
    values=["file", "stdout", "stderr"],
    note="X.txt is written as X.txt.txt",
    helper=True,
)
feat(
    "summary_units",
    "-u/--summary-units",
    "summary",
    requires=[("summary", "summary_per_domain", "summary_groups")],
    values=["sec", "msec", "usec", "nsec"],
    helper=True,
)
# naming and filters
feat("mangled", "-M/--mangled-kernels", "naming")
feat("truncate", "-T/--truncate-kernels", "naming")
feat("kernel_rename", "--kernel-rename", "naming", ["markers"])
feat(
    "include_regex",
    "--kernel-include-regex",
    "filter",
    requires=[("pmc", "att")],
    note="filters counters and thread trace only",
)
feat("exclude_regex", "--kernel-exclude-regex", "filter", requires=[("pmc", "att")])
feat(
    "iteration_range", "--kernel-iteration-range", "filter", requires=[("pmc", "att")], values=["[2-4]", "[1-2],[4-5]"]
)
# windows
feat(
    "collection_period",
    "-P/--collection-period",
    "window",
    values=["one cycle per period", "one period repeated"],
    note="values name the period syntax; the arguments are built by the combination runner",
)
feat("collection_period_unit", "--collection-period-unit", "window", requires=[("collection_period",)], helper=True)
feat("selected_regions", "--selected-regions", "window", ["regions"])
feat(
    "selected_regions_ref_count",
    "--selected-regions-ref-count",
    "window",
    ["regions"],
    requires=[("selected_regions",)],
)
# MPI
feat("profile_mpi_ranks", "--profile-mpi-ranks", "mpi", ["mpi"], values=["0", "0-1"])
feat("mpi_rank_var", "--mpi-world-rank-variable", "mpi", ["mpi"], requires=[("mpi_size_var",)])
feat("mpi_size_var", "--mpi-world-size-variable", "mpi", ["mpi"], requires=[("mpi_rank_var",)])
# perfetto
feat(
    "perfetto_backend",
    "--perfetto-backend",
    "perfetto",
    requires=[("format",)],
    values=["inprocess", "system"],
    note="system without the Perfetto daemons writes an empty trace",
)
feat(
    "perfetto_buffer_size",
    "--perfetto-buffer-size",
    "perfetto",
    requires=[("format",)],
    values=["2 MB", "default 1 GB"],
)
feat(
    "perfetto_fill_policy",
    "--perfetto-buffer-fill-policy",
    "perfetto",
    requires=[("format",)],
    values=["discard", "ring_buffer"],
    note="not forwarded to the tool",
)
feat("perfetto_shmem_hint", "--perfetto-shmem-size-hint", "perfetto", requires=[("format",)], values=["4 KB", "64 KB"])
# display and advanced
feat("group_by_queue", "--group-by-queue", "advanced")
feat("preload", "--preload", "advanced")
feat("rocm_root", "--rocm-root", "advanced")
feat("sdk_soversion", "--sdk-soversion", "advanced", note="bogus values are ignored without a message")
feat("sdk_version", "--sdk-version", "advanced", note="bogus values are ignored without a message")
feat("agent_index", "-A/--agent-index", "advanced", values=["absolute", "relative", "type-relative"])
feat("disable_signal_handlers", "--disable-signal-handlers", "advanced")
feat("process_sync", "--process-sync", "advanced")
feat("minimum_output_data", "--minimum-output-data", "advanced")
feat("benchmark_mode", "--benchmark-mode (hidden)", "advanced", values=["execution-profile", "disabled-sdk-contexts"])
# attach
feat("attach", "-p/--pid/--attach", "attach", ["attach"])
feat("attach_duration", "--attach-duration-msec", "attach", ["attach"], requires=[("attach",)])
feat("attach_children", "--attach-children", "attach", ["attach"], requires=[("attach",)])
feat("attach_sync_output", "--attach-sync-output", "attach", ["attach"], requires=[("attach",)])

# (kind, set of features, source). A set of two or more features must not all share a run. The source of a risky
# constraint starts with its short name (up to the first ':'), which the runner reports.
CONSTRAINTS = [
    ("refused", {"spm", "pmc"}, "rocprofv3:2380 SPM cannot be enabled along with pc sampling or pmc"),
    ("refused", {"spm", "pcs_beta"}, "rocprofv3:2380"),
    ("refused", {"att_perfcounters", "pmc"}, "rocprofv3:2493 ATT perfcounters cannot be enabled with PMC"),
    ("refused", {"att_perfcounter_ctrl", "pmc"}, "rocprofv3:2502"),
    ("refused", {"att_activity", "pmc"}, "rocprofv3:2517"),
    ("refused", {"att_activity", "att_perfcounters"}, "rocprofv3:2519"),
    ("refused", {"att_activity", "att_perfcounter_ctrl"}, "rocprofv3:2519"),
    ("refused", {"selected_regions", "att_consecutive"}, "rocprofv3:2673, tool.cpp:3609"),
    ("refused", {"selected_regions", "collection_period"}, "rocprofv3:2679, tool.cpp:3935"),
    ("refused", {"replay_mode", "att"}, "rocprofv3:1466 kernel replay cannot be combined with --att"),
    ("refused", {"replay_mode", "pcs_beta"}, "rocprofv3:1469"),
    ("refused", {"replay_mode", "spm"}, "rocprofv3:1475"),
    ("refused", {"attach", "collection_period"}, "rocprofv3:2778"),
    (
        "refused",
        {"pmc", "input"},
        "rocprofv3:2251 --pmc with input-file pmc_groups (only when the file has pmc_groups)",
    ),
    ("refused", {"mangled", "truncate"}, "semantic: truncation works on demangled names"),
    (
        "broken",
        {"pmc", "kernel_trace", "collection_period"},
        "pmc_kernel_trace_period: the application aborted (stable_vector::at) on earlier builds",
    ),
    (
        "risky",
        {"att_no_intercept", "att_se_mask"},
        "att_no_intercept_all_se: --att-no-intercept with a multi-SE mask aborted (error 19) on earlier builds; later "
        "every SE buffer overflowed, the application hung at exit and the driver reset every GPU of the node",
    ),
    ("risky", {"att_consecutive"}, "att_consecutive: can reset every GPU of the node"),
    (
        "risky",
        {"pcs_beta", "pmc"},
        "pcs_with_pmc: documented unsupported (pc_sampling.h:95-96); counter collection re-enables clock gating under "
        "PC sampling, which can hang the GPU (pc_sampling/service.cpp:155-166)",
    ),
]
INTERACTIONS = [
    (
        {"att", "pmc"},
        "with --att, --pmc collects only the first launch of each kernel unless --kernel-iteration-range is given "
        "(one first-launch filter shared with SPM)",
    ),
    (
        {"att", "spm"},
        "with --att (also armed for another GPU), SPM samples only the first launch of each kernel unless "
        "--kernel-iteration-range is given",
    ),
    ({"include_regex", "kernel_trace"}, "filters apply to counters and thread trace only; kernel trace stays complete"),
    ({"collection_period", "marker_trace"}, "roctxProfilerPause/Resume are ignored while collection periods are set"),
    ({"selected_regions", "att"}, "marker-controlled thread trace uses the device-wide trace of consecutive mode"),
    (
        {"kernel_rename", "marker_trace"},
        "kernel names become ROCTx range names in every format; rocpd convert keeps them only with --kernel-rename",
    ),
    ({"att_gpu_index", "att"}, "node-order GPU index, the same numbering as ROCR_VISIBLE_DEVICES"),
    ({"group_by_queue", "kernel_trace"}, "records show HIP streams instead of HSA queues"),
    ({"agent_index", "kernel_trace"}, "agent ids in every record follow the chosen numbering"),
    ({"minimum_output_data", "kernel_trace"}, "files below the size are not written"),
]


def flag(fid: str) -> str:
    """The first long spelling of option *fid* (``--att`` for ``--att/--advanced-thread-trace``)."""
    forms = [x for x in F[fid]["opt"].split()[0].split("/") if x.startswith("--")]
    return forms[0] if forms else F[fid]["opt"].split("/")[0]
