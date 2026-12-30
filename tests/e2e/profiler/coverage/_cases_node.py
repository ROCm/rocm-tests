# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Feature-coverage cases that need root, several GPUs or the whole node (device-level counting, driver-side
observations, process churn next to a victim, live attach, interfaces per mode, full-node collectives, partitions, the
opt-in endurance case). Same table format as ``_cases.py``."""

from __future__ import annotations

from tests.e2e.profiler.coverage import _oracles_node as o
from tests.e2e.profiler.coverage._cases import BD, BG_BIN, BIN, LabCase, lab

BIN2 = (*BIN, "--gpu2", "{G2}")
BD2 = (*BIN2, "--src", "{S}")
BD_REV = ("--rocm", "{R}", "--out", "{O}/rev", "--gpu", "{G}", "--hw", "{HW}", "--bin", "{B}", "--src", "{S}")
NODE = ("--rocm", "{R}", "--out", "{O}", "--gpu", "{G}", "--hw", "{HW}")
AT_BIN = ("attach_target", "cumask_filter_bench")
PG_BIN = ("attach_target", "cumask_filter_bench")

CASES: tuple[LabCase, ...] = (
    lab(
        126,
        "ob_01",
        "driver work per profiler mode (bpftrace on KFD functions and tracepoints, reported)",
        "batch_g.py",
        (*BIN, "drv"),
        o.g_measure("drv mode=", ["q_create", "runlist", "bo_create", "map_mem"], require=o.DRV_MODES),
        binaries=BG_BIN,
        root=True,
        needs=("bpftrace",),
        idle=True,
    ),
    lab(
        127,
        "q_03",
        "completion-path driver work per profiler mode (event interrupts, events; reported)",
        "batch_g.py",
        (*BIN, "drv"),
        o.g_measure("drv mode=", ["event_irq", "events"], require=o.DRV_MODES),
        binaries=BG_BIN,
        root=True,
        needs=("bpftrace",),
        idle=True,
    ),
    lab(
        128,
        "cw_05",
        "run-list update count and time per profiler mode (execute_queues_cpsch; reported)",
        "batch_g.py",
        (*BIN, "drv"),
        o.g_measure("drv mode=", ["runlist_total_us", "runlist"], require=o.DRV_MODES),
        binaries=BG_BIN,
        root=True,
        needs=("bpftrace",),
        idle=True,
    ),
    lab(
        129,
        "ob_02",
        "GPU and host footprint per profiler mode (KFD sysfs, debugfs mqds; reported)",
        "batch_g.py",
        (*BIN, "fp"),
        o.unavailable_gate(
            "fp ", o.g_measure("fp mode=", ["vram_mib", "host_rss_mib", "kfd_queues"], require=o.FP_MODES)
        ),
        binaries=BG_BIN,
        root=True,
    ),
    lab(
        130,
        "ob_03",
        "host CPU cost per profiler mode (perf stat; reported)",
        "batch_g.py",
        (*BIN, "perf"),
        o.g_measure("perf mode=", ["task-clock", "context-switches"], o.perf_extra, require=o.PERF_MODES),
        binaries=BG_BIN,
        root=True,
        needs=("perf",),
    ),
    lab(
        131,
        "ob_04",
        "two processes PC-sampling one GPU and two GPUs: both get samples",
        "batch_g.py",
        (*BIN2, "pcs2"),
        o.g_pcs2,
        binaries=BG_BIN,
        root=True,
        gpus=2,
        features=("pcs_host_trap",),
    ),
    lab(
        132,
        "ob_05",
        "queue evictions under device-memory pressure with --kfd-trace: queue records when the driver evicted "
        "queues (the driver's count is node-wide and reported, not an exact reference)",
        "batch_g.py",
        (*BIN, "evict"),
        o.g_evict,
        binaries=BG_BIN,
        root=True,
        needs=("bpftrace",),
    ),
    lab(
        133,
        "ob_06",
        "driver messages when the profiler fills the KFD event table (kfd_events.c dynamic debug)",
        "batch_g.py",
        (*BIN, "dyndbg"),
        o.g_dyndbg,
        binaries=BG_BIN,
        root=True,
        klog=True,
        idle=True,
        known=("kfd_event_limit",),
        always=(("batch_g.py", (*BIN, "dyndbg_off")),),
    ),
    lab(
        134,
        "i_01",
        "KFD event table use under the profiler: no 'limit was reached' in a profiled run",
        "batch_g.py",
        (*BIN, "dyndbg"),
        o.g_dyndbg,
        binaries=BG_BIN,
        root=True,
        klog=True,
        idle=True,
        known=("kfd_event_limit",),
        always=(("batch_g.py", (*BIN, "dyndbg_off")),),
    ),
    lab(
        135,
        "ob_07",
        "rocgdb attached during PC sampling, and PC sampling started under rocgdb: refused with a message "
        "that names the debugger",
        "batch_g.py",
        (*BIN, "gdb"),
        o.g_gdb,
        binaries=BG_BIN,
        root=True,
        needs=("rocgdb",),
        features=("pcs_host_trap",),
        known=("pcs_under_debugger_message",),
    ),
    lab(
        125,
        "c_12",
        "--pmc while a neighbour starts and exits: SQ_WAVES - SQ_WAVES_RESTORED per dispatch equals the "
        "kernel's waves; doubled values (restored waves) recorded",
        "batch_g.py",
        (*BIN, "c12"),
        o.g_c12,
        binaries=BG_BIN,
        root=True,
        idle=True,
        needs=("bpftrace",),
        known=("rdna_restored_waves_zero",),
    ),
    lab(
        121,
        "p_08b",
        "the user's L2 request counters next to an unprofiled memory-heavy neighbour on the same GPU and "
        "on another GPU: unchanged",
        "batch_d.py",
        (*BD2, "--runs", "3", "tcc"),
        o.d_tcc,
        binaries=("pmc_fixed",),
        gpus=2,
    ),
    lab(
        123,
        "dc_03",
        "device-counter session (root) next to a user's --pmc, both orders: the session total within 5% of the "
        "waves launched, the user's --pmc values exact (restored-wave doubles allowed), both exit 0",
        "batch_d.py",
        (*BD, "--runs", "2", "dc"),
        o.d_dc,
        binaries=("pmc_fixed",),
        root=True,
        timeout=3600.0,
        idle=True,
        then=(("batch_e.py", (*BD_REV, "--runs", "2", "dcrev")),),
        known=("concurrent_counter_sessions",),
    ),
    lab(
        164,
        "dc_01",
        "device-level counting (root rocprof-sys session): the total equals the waves an unprofiled user " "launched",
        "batch_d.py",
        (*BD, "--runs", "2", "dc"),
        o.dc_plain,
        binaries=("pmc_fixed",),
        root=True,
        timeout=3600.0,
        idle=True,
    ),
    lab(
        165,
        "dc_02",
        "device-level counters see another process's work (root session, unprofiled user)",
        "batch_d.py",
        (*BD, "--runs", "2", "dc"),
        o.dc_plain,
        binaries=("pmc_fixed",),
        root=True,
        timeout=3600.0,
        idle=True,
    ),
    lab(
        124,
        "mt_01",
        "victim kernels and counters while a neighbour starts and exits processes on the same GPU and on "
        "another GPU; no-profiler control timed on the GPU; neighbour queues attributed per GPU",
        "batch_e.py",
        (*BD2, "--runs", "3", "churn"),
        o.e_churn,
        binaries=("pmc_fixed", "self_time"),
        gpus=2,
        timeout=3000.0,
        idle=True,
        known=("cross_gpu_process_exit_stall",),
    ),
    lab(
        145,
        "at_01",
        "attach-ready (ROCP_TOOL_ATTACH=1) process never attached: cost, and HIP CU masks still apply",
        "at_bm.py",
        (*BIN, "at01"),
        o.at_oracle("at01", o.at01),
        binaries=AT_BIN,
        root=True,
        known=("attach_ready_cu_mask",),
    ),
    lab(
        146,
        "at_02",
        "attach to a running process and detach (kernel and system trace, target and attach as root); "
        "once as root to a normal user's target",
        "at_bm.py",
        (*BIN, "at02"),
        o.at_oracle("at02", o.at02),
        binaries=AT_BIN,
        root=True,
        attach=True,
        known=("root_attach_user_target",),
    ),
    lab(
        147,
        "at_03",
        "20 attach/detach cycles on one process: every cycle attaches and records kernels, no heap kept per cycle",
        "at_bm.py",
        (*BIN, "at03"),
        o.at_oracle("at03", o.at03),
        binaries=AT_BIN,
        root=True,
        attach=True,
        known=("attach_cycle_heap",),
    ),
    lab(
        148,
        "at_04",
        "attach to a process tree: rocprofv3 traces every worker; rocprof-sys-attach takes one process",
        "at_bm.py",
        (*BIN, "at04"),
        o.at_oracle("at04", o.at04),
        binaries=AT_BIN,
        root=True,
        attach=True,
    ),
    lab(
        149,
        "at_07",
        "attach without permission (ptrace_scope=1, normal user): refused with a message that names the "
        "cause, target unharmed",
        "at_bm.py",
        (*BIN, "at07"),
        o.at_oracle("at07", o.at07),
        binaries=AT_BIN,
        root=True,
        nonroot=True,
    ),
    lab(
        150,
        "at_08",
        "counters by attach: rocprofv3 --attach --pmc and rocprof-compute --attach-pid (root) to a user's "
        "and a root target",
        "at_bm.py",
        (*BIN, "at08"),
        o.at_oracle("at08", o.at08),
        binaries=AT_BIN,
        root=True,
        attach=True,
        known=("rocprof_compute_attach_abort", "root_attach_user_target"),
    ),
    lab(
        151,
        "at_09",
        "SIGTERM to the target during an attach capture: records written",
        "at_bm.py",
        (*BIN, "at09"),
        o.at_oracle("at09", o.at09),
        binaries=AT_BIN,
        root=True,
        attach=True,
        known=("attach_sigterm_no_records",),
    ),
    lab(
        162,
        "i_04",
        "driver calls and interfaces per profiler mode: system calls, KFD ioctls, threads, libraries, "
        "queues, tracepoints (reported)",
        "bm_interfaces.py",
        (*BIN, "bare", "kernel", "hip_runtime", "sys", "pmc", "pcs"),
        o.interfaces_oracle,
        binaries=("api_overhead_bench",),
        root=True,
        as_root=True,
        needs=("strace",),
        timeout=3600.0,
    ),
    lab(
        163,
        "i_03",
        "CPU per thread while a blocking wait runs under the profiler (reported)",
        "bm_evwait.py",
        BIN,
        o.evwait_threads_oracle,
        binaries=("event_wait_bench",),
        root=True,
    ),
    lab(
        141,
        "s_06",
        "kernel trace switched on and off by --collection-period during a full-node single-process RCCL "
        "all-reduce and a launch-counting loop without RCCL; controls: no profiler, kernel trace, system trace with "
        "periods",
        "s06_repro.py",
        (*BIN, "--runs", "10", "none", "kt", "kt_cp", "sys_cp"),
        o.s06_oracle,
        binaries=("s06_lcount",),
        optional=("s06_sweep",),
        gpus="all",
        timeout=7200.0,
        stall=900.0,
        runtime="soak",
        known=("collection_period_lost_launches",),
    ),
    lab(
        143,
        "com_01",
        "RCCL all-reduce bus bandwidth sweep on every GPU of the node per profiler mode, 5 rounds plus extra rounds "
        "while an interval straddles the limit: bandwidth cost within 5% at 32 MB and above (paired interval), traces "
        "written",
        "gpu8_tests.py",
        (*NODE, "com01"),
        o.com01_oracle,
        needs=("all_reduce_perf",),
        gpus="all",
        timeout=7200.0,
        stall=1200.0,
    ),
    lab(
        144,
        "at_05",
        "attach during a full-node all-reduce (target and attach as root): records, both exit 0",
        "gpu8_tests.py",
        (*NODE, "at05"),
        o.at05_oracle,
        needs=("all_reduce_perf",),
        root=True,
        attach=True,
        gpus="all",
        timeout=3600.0,
    ),
    lab(
        152,
        "pg_01",
        "partitions: an aggressor on one partition, victims on a sibling partition and on another GPU "
        "(current partition mode; reported)",
        "pg_tests.py",
        (*BIN, "pg03"),
        o.pg_oracle("pg03"),
        binaries=PG_BIN,
        root=True,
        gpus="all",
        timeout=3600.0,
    ),
    lab(
        153,
        "pg_02",
        "partitions: counters on two partitions of one GPU at once equal those of one partition alone",
        "pg_tests.py",
        (*BIN, "pg02"),
        o.pg_oracle("pg02"),
        binaries=PG_BIN,
        root=True,
        gpus="all",
        timeout=3600.0,
    ),
    lab(
        154,
        "pg_04",
        "partitions: one process seeing 1, 8 and all partitions (start-up and host memory; reported)",
        "pg_tests.py",
        (*BIN, "pg04"),
        o.pg_oracle("pg04"),
        binaries=PG_BIN,
        root=True,
        gpus="all",
        timeout=3600.0,
    ),
    lab(
        155,
        "pg_05",
        "partitions: one profiled process per partition at once, every trace complete",
        "pg_tests.py",
        (*BIN, "pg05"),
        o.pg_oracle("pg05"),
        binaries=PG_BIN,
        root=True,
        gpus="all",
        timeout=3600.0,
    ),
    lab(
        156,
        "pg_06",
        "partitions: enumeration and record attribution per partition",
        "pg_tests.py",
        (*BIN, "pg06"),
        o.pg_oracle("pg06"),
        binaries=PG_BIN,
        root=True,
        gpus="all",
        timeout=3600.0,
    ),
    lab(
        177,
        "cb_10",
        "PC sampling in one process and --pmc in another on the same GPU for 10 minutes: no hang, both "
        "work (can hang the GPU: opt-in)",
        "h8.py",
        (*BIN, "--secs", "600"),
        o.h8_oracle,
        binaries=("attach_target", "pmc_fixed"),
        risky=True,
        klog=True,
        features=("pcs_host_trap",),
        timeout=2400.0,
        stall=900.0,
        runtime="soak",
    ),
)

# Known product defects of these cases (plain-English descriptions).
KNOWN_DEFECTS: dict[str, str] = {
    "cross_gpu_process_exit_stall": (
        "a process that starts or exits on another GPU stalls kernels on this GPU, also without a profiler: the "
        "driver's run-list update at process exit preempts the queues of every GPU the process could use"
    ),
    "kfd_event_limit": (
        "the profiler fills the per-process KFD event table: the driver logs 'limit was reached' in a profiled run"
    ),
    "pcs_under_debugger_message": (
        "PC sampling started under rocgdb is refused as 'not supported' on every GPU without naming the debugger (the "
        "SDK documents that PC sampling is not available within ROCgdb)"
    ),
    "collection_period_lost_launches": (
        "rocprofv3 --kernel-trace --collection-period loses kernel launches that returned success (launches made while "
        "the period timer starts or stops the context), and a single-process RCCL all-reduce then hangs"
    ),
    "attach_ready_cu_mask": (
        "a process started attach-ready (ROCP_TOOL_ATTACH=1) runs on the profiler's queue-replacement path from "
        "start-up and drops HIP CU masks"
    ),
    "root_attach_user_target": (
        "a root rocprofv3 --attach makes a normal user's target abort at exit (temporary files the target cannot use)"
    ),
    "attach_cycle_heap": (
        "every rocprofv3 attach/detach cycle keeps live heap in the target (about 57 bytes per collected kernel "
        "record), so its memory grows linearly with the cycles"
    ),
    "rdna_restored_waves_zero": (
        "on RDNA GPUs a preempted dispatch counts its waves again in SQ_WAVES while SQ_WAVES_RESTORED reads 0, so "
        "SQ_WAVES - SQ_WAVES_RESTORED overcounts"
    ),
    "rocprof_compute_attach_abort": "rocprof-compute --attach-pid as root aborts a normal user's target",
    "attach_sigterm_no_records": (
        "a target killed with SIGTERM during a rocprofv3 attach capture leaves no records; rocprofv3 reports the kill "
        "and the failed detach, not that nothing was written"
    ),
}
