# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Case table of the feature-coverage sub-area: one row per scenario, run by a node-side driver.

Each case names its driver (``drivers/<driver>``), the driver's arguments (placeholders in ``_lab.py``), its oracle
(``_oracles.py``) and its gates. Cases whose driver command is the same share one run per session (``share``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from tests.e2e.profiler._constants import ProfilerCase
from tests.e2e.profiler.coverage import _oracles as o


@dataclass(frozen=True)
class LabCase(ProfilerCase):
    """A feature-coverage case: a driver command and the oracle that judges its console text."""

    sid: str = ""  # scenario id (lower case): the prefix of the case's metrics and findings
    driver: str = ""
    args: tuple[str, ...] = ()
    oracle: Callable = field(default=lambda text: ("INFRA_ERROR", {"reason": "no_oracle"}), compare=False, repr=False)
    timeout: float = 1800.0
    features: tuple[str, ...] = ()  # hardware-profile features the case is about: else not applicable
    needs: tuple[str, ...] = ()  # host tools that must exist on the node
    klog: bool = False  # the oracle reads the kernel log
    idle: bool = False  # node-wide numbers: INCONCLUSIVE when another process used a GPU during the run
    env: tuple[str, ...] = ()  # K=V for the driver
    share: bool = True  # reuse the console text of an identical driver command run earlier in the session
    torch_driver: bool = False  # the driver runs with the provisioned PyTorch interpreter
    then: tuple[tuple[str, tuple[str, ...]], ...] = ()  # further (driver, args) steps, each only after rc 0
    # (driver, args) steps run after the others whatever they did, also after a stall kill: restore node state
    always: tuple[tuple[str, tuple[str, ...]], ...] = ()
    as_root: bool = False  # the driver runs as root with named variables only (see _lab.py); implies root
    nonroot: bool = False  # needs a node user that is not root (the case checks what a normal user gets)
    needs_programs: tuple[str, ...] = ()  # optional programs the case cannot run without (else not applicable)


FEAT = ("--rocm", "{R}", "--out", "{O}", "--gpu", "{G}", "--hw", "{HW}", "--app", "{B}/feat_app")
TOOLS = ("--rocm", "{R}", "--out", "{O}", "--gpu", "{G}", "--app", "{B}/feat_app")
OPT = ("--rocm", "{R}", "--out", "{O}", "--gpu", "{G}", "--hw", "{HW}", "--bin", "{B}")
BIN = ("--rocm", "{R}", "--out", "{O}", "--gpu", "{G}", "--hw", "{HW}", "--bin", "{B}")


def feat_case(n: int, sid: str, desc: str, **kw) -> LabCase:
    configs = tuple(o.FEAT[sid])
    return LabCase(
        f"rpo_{n}_{sid}",
        "_lab",
        desc,
        sid=sid,
        driver="feat_matrix.py",
        args=(*FEAT, *configs),
        oracle=o.feat_oracle(sid),
        binaries=("feat_app",),
        stall=600.0,
        **kw,
    )


def tools_case(
    n: int,
    sid: str,
    desc: str,
    names: tuple[str, ...],
    two: tuple[str, ...] = (),
    runs: tuple[str, ...] = (),
    oracle: Callable | None = None,
    **kw,
) -> LabCase:
    """runs: the driver's runs when they are more than the judged *names* (cases that share one run)."""
    return LabCase(
        f"rpo_{n}_{sid}",
        "_lab",
        desc,
        sid=sid,
        driver="tools_matrix.py",
        args=(*TOOLS, *(runs or names)),
        oracle=oracle or o.tools_oracle(names, two, sid),
        binaries=("feat_app",),
        **kw,
    )


# rocprof-compute runs of fc_11 and x_06 (one shared driver run) and the unprofiled program x_06 compares them with
RC_RUNS = ("rc_list", "rc_default", "rc_roofline", "rc_kernel_filter", "rc_iter_mux", "app_base")


def opt_case(n: int, sid: str, desc: str, names: str, check: Callable, **kw) -> LabCase:
    return LabCase(
        f"rpo_{n}_{sid}",
        "_lab",
        desc,
        sid=sid,
        driver="opt_cov.py",
        args=(*OPT, *names.split()),
        oracle=o.opt_oracle(names, check, shipped_apps=sid == "opt_09"),
        binaries=("feat_app", "opt_app", "libpreload_probe.so"),
        optional=("omp_app",),
        timeout=2400.0,
        stall=900.0,
        **kw,
    )


def lab(n: int, sid: str, desc: str, driver: str, args: tuple[str, ...], oracle: Callable, **kw) -> LabCase:
    return LabCase(f"rpo_{n}_{sid}", "_lab", desc, sid=sid, driver=driver, args=args, oracle=oracle, **kw)


BD = (*BIN, "--src", "{S}")
BG_BIN = ("feat_app", "attach_target", "pmc_fixed", "vram_evict")
GRAPH = ("--rocm", "{R}", "--out", "{O}", "--gpu", "{G}", "--bin", "{B}", "--tools", "{D}")

CASES: tuple[LabCase, ...] = (
    feat_case(
        101,
        "fc_01",
        "every rocprofv3 tracing domain once with known counts (kernels, HIP, HSA, markers, copies, "
        "allocations, scratch, graphs, events, runtime, system)",
        ci="nightly",
        runtime="fast",
    ),
    feat_case(
        102,
        "fc_02",
        "KFD event tracing: --kfd-trace, page migration and mapping with XNACK, queue and dropped " "events",
        ci="nightly",
        runtime="fast",
    ),
    feat_case(
        103,
        "fc_04",
        "kernel filters and renaming: include and exclude regex, iteration range, ROCTx kernel " "rename",
        ci="nightly",
        runtime="fast",
    ),
    feat_case(
        104,
        "fc_05",
        "summary options: --stats, --summary-groups, --summary-output-file at the given path and "
        "on stderr (also the default and the how-to's own example)",
        ci="nightly",
        runtime="fast",
        known=("summary_output_path",),
    ),
    feat_case(
        105,
        "cb_01",
        "every tracing option at once with every output format: exact kernel, copy and marker " "counts",
        ci="nightly",
        runtime="fast",
    ),
    feat_case(
        106,
        "cb_02",
        "counters (--pmc) with kernel trace, system trace, markers with rename, and kernel replay",
        ci="nightly",
        runtime="fast",
    ),
    feat_case(
        107,
        "fc_06",
        "PC sampling: host trap at 100 us, 1 ms and 10 ms, and stochastic; samples in rocpd",
        features=("pcs",),
        ci="weekly",
        runtime="fast",
    ),
    feat_case(
        108,
        "fc_08",
        "thread trace on CU 0 of SE 0 of every XCC: trace data and decoded stats, no detail, " "with perf counters",
        features=("att",),
        ci="weekly",
        runtime="fast",
    ),
    feat_case(
        109,
        "cb_03",
        "counters with kernel trace inside a --collection-period window (the same option set as the nightly "
        "feature combination S2, so this case is weekly)",
        runtime="fast",
    ),
    feat_case(
        110,
        "cb_04",
        "PC sampling with kernel and copy trace, and with system trace",
        features=("pcs",),
        ci="weekly",
        runtime="fast",
    ),
    feat_case(
        111,
        "cb_05",
        "thread trace with kernel and copy trace, and with counters",
        features=("att",),
        ci="weekly",
        runtime="fast",
    ),
    feat_case(
        112,
        "cb_06",
        "SPM with kernel trace; SPM with counters or with PC sampling must be refused before the " "application starts",
        features=("spm",),
        runtime="fast",
    ),
    feat_case(
        113,
        "fc_09",
        "output options: minimum output data, process sync, no signal handlers, output config, Perfetto per queue",
        ci="nightly",
        runtime="fast",
    ),
    feat_case(
        114,
        "fc_09b",
        "the system Perfetto backend (needs the traced service on the node: BLOCKED without it)",
        ci="weekly",
        runtime="fast",
    ),
    tools_case(
        115,
        "fc_10",
        "rocpd convert (csv, pftrace, otf2), summary, merge and query on fresh databases",
        (
            "rocpd_make",
            "rocpd_make2",
            "rocpd_csv",
            "rocpd_pftrace",
            "rocpd_otf2",
            "rocpd_summary",
            "rocpd_merge",
            "rocpd_query",
        ),
        runtime="fast",
    ),
    tools_case(
        116,
        "fc_11",
        "rocprof-compute profile modes: list, default, roofline only, kernel filter, iteration " "multiplexing",
        ("rc_list", "rc_default", "rc_roofline", "rc_kernel_filter", "rc_iter_mux"),
        runs=RC_RUNS,
        timeout=3600.0,
        stall=1200.0,
        runtime="medium",
    ),
    tools_case(
        117,
        "fc_12",
        "rocprof-sys run, sample, GPU metrics, binary instrumentation (the instrumented program run under "
        "rocprof-sys-run) and causal profiling",
        (
            "rs_presets",
            "rs_trace",
            "rs_sample",
            "rs_gpu_metrics",
            "rs_sample_tool",
            "rs_instrument",
            "rs_run_instrumented",
            "rs_causal",
        ),
        timeout=2400.0,
        runtime="medium",
    ),
    tools_case(
        118,
        "cb_07",
        "two profiling tools in one process: rocprofv3 around rocprof-sys, rocprof-sys around "
        "rocprofv3, rocprofv3 around rocprofv3",
        ("two_v3_outer_sys_inner", "two_sys_outer_v3_inner", "two_v3_twice"),
        two=("two_v3_outer_sys_inner", "two_sys_outer_v3_inner", "two_v3_twice"),
        runtime="fast",
    ),
    tools_case(
        119,
        "x_06",
        "rocprof-compute replay modes run to their end; wall time against the unprofiled program reported",
        ("rc_default", "rc_roofline", "rc_iter_mux"),
        runs=RC_RUNS,
        oracle=o.tools_cost_oracle(("rc_default", "rc_roofline", "rc_iter_mux")),
        timeout=3600.0,
        stall=1200.0,
        runtime="medium",
    ),
    lab(
        178,
        "fc_07b",
        "cost of thread trace on the traced dispatch and of SPM (SQ_WAVES, SQ_BUSY_CYCLES) on the run",
        "att_spm_cost.py",
        (*FEAT,),
        o.spm_cost_oracle,
        binaries=("feat_app",),
        timeout=2400.0,
        runtime="medium",
    ),
    opt_case(
        166,
        "opt_01",
        "kernel naming (mangled, truncated), kernel-name filters on them, an invalid regex with "
        "kernel trace alone, summary units",
        "units mangled truncate trunc_pmc_regex mangled_pmc_regex kt_bad_include kt_bad_exclude",
        o.opt01,
        ci="nightly",
        runtime="fast",
        known=("invalid_kernel_regex_abort",),
    ),
    opt_case(
        167,
        "opt_02",
        "agent numbering (absolute, relative, type-relative) with one GPU visible",
        "agent_absolute agent_relative agent_type-relative",
        o.opt02,
        ci="nightly",
        runtime="fast",
    ),
    opt_case(
        168,
        "opt_06",
        "--preload and SDK library selection: an unknown --sdk-version / --sdk-soversion falls "
        "back to the default library",
        "preload sdk_version_bad sdk_soversion_bad sdk_soversion_1",
        o.opt06,
        ci="nightly",
        runtime="fast",
    ),
    opt_case(
        169,
        "opt_07",
        "thread-trace options: default buffer, resource modes, 1 MB buffer with every SE, serialize and "
        "no-serialize: each run exits 0 and writes trace data",
        " ".join(o.OPT07_NAMES),
        o.opt07,
        features=("att",),
        runtime="fast",
        known=("att_buffer_full_silent", "att_small_buffer_abort"),
    ),
    opt_case(
        169,
        "opt_07_risky",
        "thread-trace options that can reset every GPU of the node: --att-no-intercept with every SE, "
        "--att-consecutive-kernels (risky: a host reserved for it)",
        " ".join(o.OPT07_RISKY_NAMES),
        o.opt07_risky,
        features=("att",),
        runtime="fast",
        risky=True,
        known=("att_buffer_full_silent", "att_consecutive_reset", "att_no_intercept_all_se"),
    ),
    opt_case(
        170,
        "opt_08",
        "OMPT tracing per output format (rocpd only, documented): records in rocpd, a warning for a " "CSV-only run",
        "ompt_csv ompt_rocpd ompt_kt_csv",
        o.opt08,
        needs_programs=("omp_app",),
        runtime="fast",
        known=("ompt_rocpd_only_no_warning",),
    ),
    opt_case(
        171,
        "opt_09",
        "rocDecode and rocJPEG tracing in CSV and rocpd (sample programs of the ROCm install)",
        "rocdecode_csv rocdecode_rocpd rocjpeg_csv rocjpeg_rocpd rocjpeg_sys_rocpd",
        o.opt09,
        runtime="fast",
        known=("rocjpeg_rocpd_missing",),
    ),
    lab(
        138,
        "g_01",
        "HIP graph replay records per graph size and mode: every graph kernel recorded, no end<=start",
        "bm_graph.py",
        GRAPH,
        o.graph_oracle("g_01"),
        binaries=("graph_bench",),
        timeout=2400.0,
        runtime="medium",
        known=("signal_pool_release_crash",),
    ),
    lab(
        139,
        "g_04",
        "graphs whose branches run on several queues (out-of-order completion): every record kept",
        "bm_graph.py",
        GRAPH,
        o.graph_oracle("g_04"),
        binaries=("graph_bench",),
        timeout=2400.0,
        runtime="medium",
        known=("signal_pool_release_crash",),
    ),
    lab(
        140,
        "g_06",
        "graph branch overlap under --pmc: every record kept (cost reported)",
        "bm_graph.py",
        GRAPH,
        o.graph_oracle("g_06"),
        binaries=("graph_bench",),
        timeout=2400.0,
        runtime="medium",
        known=("signal_pool_release_crash",),
    ),
    lab(
        142,
        "cb_03b",
        "a process ending while --collection-period windows are still pending: no hang at exit",
        "exit_hang.py",
        (*BIN, "--runs", "5", "kt_cp", "sys_cp", "kt"),
        o.exit_hang_oracle,
        binaries=("attach_target",),
        timeout=3600.0,
        runtime="medium",
    ),
    lab(
        157,
        "a_01",
        "cost of one HIP API call and one launch, without and under kernel trace",
        "bm_hyp.py",
        BIN,
        o.hyp_oracle("api"),
        binaries=(
            "api_overhead_bench",
            "hyp_copy_timing",
            "hyp_ext_event_timing",
            "hyp_startup",
            "hyp_module_load",
            "k200.hsaco",
        ),
        timeout=2400.0,
        runtime="medium",
    ),
    lab(
        158,
        "i_05",
        "HIP debug logging (AMD_LOG_LEVEL=7) cost, the same in profiled and unprofiled runs",
        "bm_hyp.py",
        BIN,
        o.hyp_oracle("log7"),
        binaries=(
            "api_overhead_bench",
            "hyp_copy_timing",
            "hyp_ext_event_timing",
            "hyp_startup",
            "hyp_module_load",
            "k200.hsaco",
        ),
        timeout=2400.0,
        runtime="medium",
    ),
    lab(
        159,
        "i_09",
        "memory-copy records against the application's own copy timing",
        "bm_hyp.py",
        BIN,
        o.hyp_oracle("copy"),
        binaries=(
            "api_overhead_bench",
            "hyp_copy_timing",
            "hyp_ext_event_timing",
            "hyp_startup",
            "hyp_module_load",
            "k200.hsaco",
        ),
        timeout=2400.0,
        runtime="medium",
    ),
    lab(
        160,
        "i_07",
        "time per code-object load against modules already loaded (200 kernels each)",
        "bm_hyp.py",
        BIN,
        o.hyp_oracle("load"),
        binaries=(
            "api_overhead_bench",
            "hyp_copy_timing",
            "hyp_ext_event_timing",
            "hyp_startup",
            "hyp_module_load",
            "k200.hsaco",
        ),
        timeout=2400.0,
        runtime="medium",
    ),
    lab(
        161,
        "mp_02",
        "child processes writing to one fixed output name: child kernel records per trace file " "(reported)",
        "bm_children.py",
        (*BIN, "--style", "fixed", "--tools", "{D}"),
        o.children_oracle,
        binaries=("mp_children",),
        runtime="fast",
    ),
    lab(
        137,
        "c_08",
        "--pmc on all kernels against a kernel filter (cost), and co-dependent kernels filtered out of "
        "counter collection as documented (CLI regex and input file) must run together",
        "bm_all.py",
        (*BIN, "cumask", "codep"),
        o.bm_cumask_filter,
        binaries=("cumask_filter_bench", "c08_codependent"),
        timeout=2400.0,
        runtime="medium",
        known=("pmc_filter_still_serialized",),
    ),
    lab(
        174,
        "ob_12",
        "per-process CU occupancy (KFD cu_occupancy) per profiler mode (reported)",
        "obs_check.py",
        (*BIN, "occ"),
        o.obs_oracle("occ ", o.ob12),
        binaries=("opt_app",),
        runtime="fast",
    ),
    lab(
        175,
        "ob_13",
        "CPU time of the profiled process tree per mode from a cgroup v2 scope (reported)",
        "obs_check.py",
        (*BIN, "cg"),
        o.obs_oracle("cg ", o.ob13),
        binaries=("opt_app",),
        needs=("systemd-run",),
        runtime="fast",
    ),
    lab(
        176,
        "ob_15",
        "a busy victim's KFD evicted_ms while neighbours start and exit, plain and profiled (reported)",
        "obs_check.py",
        (*BIN, "evict"),
        o.obs_oracle("evict ", o.ob15),
        binaries=("opt_app",),
        runtime="fast",
    ),
    lab(
        136,
        "ob_08",
        "HSA_TOOLS_LIB with a second tool (the debug agent) under rocprofv3, and a tool library that fails " "to load",
        "batch_g.py",
        (*BIN, "tools"),
        o.g_tools,
        binaries=BG_BIN,
        runtime="fast",
    ),
    lab(
        120,
        "c_11",
        "kernel durations under kernel and system trace for compute, L2-sized and DRAM-sized kernels; L2 "
        "hit rate per mode (reported)",
        "batch_d.py",
        (*BD, "--runs", "3", "dur", "l2legacy"),
        o.d_dur,
        binaries=("pmc_fixed",),
        timeout=2400.0,
    ),
    lab(
        173,
        "cmb_02",
        "every rocprofv3 feature in every output format: records kept, no crash",
        "combo_matrix.py",
        (*FEAT, "formats"),
        o.combo_oracle("formats"),
        binaries=("feat_app",),
        timeout=3600.0,
        stall=1200.0,
        known=("spm_output_rocpd_only",),
    ),
    lab(
        172,
        "cmb_01",
        "every pair of 24 rocprofv3 features against the features alone: records kept or refused "
        "before start, no crash (SPM pairs only with ROCM_TEST_PROFILER_SPM_PAIRS=1)",
        "combo_matrix.py",
        (*FEAT, "pairs"),
        o.combo_oracle("pairs"),
        binaries=("feat_app",),
        timeout=7200.0,
        stall=1200.0,
        runtime="soak",
        known=("att_multi_kernel_fault",),
    ),
    lab(
        205,
        "t_22",
        "window APIs in PyTorch: torch.cuda.profiler.start/stop against ROCTx roctxProfilerResume/Pause "
        "with --selected-regions; the ROCTx window holds exactly its 80 kernels",
        "ct_window.py",
        ("--rocm", "{R}", "--out", "{O}", "--gpu", "{G}", "--python", "{PY}"),
        o.t22,
        torch=True,
        runtime="fast",
    ),
)

# Known product defects of this sub-area, by the key the oracles tag findings with (plain-English descriptions). The
# defects the feature combinations report too (summary_output_path, att_no_intercept_all_se, ompt_rocpd_only_no_warning,
# rocjpeg_rocpd_missing, spm_output_rocpd_only) have one key each, in the area's table.
KNOWN_DEFECTS: dict[str, str] = {
    "invalid_kernel_regex_abort": (
        "an invalid --kernel-include-regex / --kernel-exclude-regex with --kernel-trace alone aborts the application "
        "before main() (uncaught std::runtime_error) instead of being refused with a message or ignored"
    ),
    "pmc_filter_still_serialized": (
        "co-dependent kernels filtered out of rocprofv3 --pmc counter collection (the documented workaround, by CLI "
        "regex or input file) are still serialized, so a kernel waiting for another one times out"
    ),
    "spm_session_stuck": (
        "an SPM session can leave a process stuck in the driver's SPM release (zombie or D state) until a reboot"
    ),
}

# Tagged by the lab runner after any driver run that left a process stuck in an SPM session (rare, after many SPM
# sessions on one boot), not by a case's own check: not among the cases' expected keys.
CONDITIONAL_KNOWN: tuple[str, ...] = ("spm_session_stuck",)
