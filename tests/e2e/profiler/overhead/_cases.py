# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Case table of the overhead sub-area: what profiling costs real workloads, measured baseline against profiled.

Every case keeps the environment of its baseline and profiled runs identical except for the profiler prefix (or the
in-process profiler it measures). ``args`` carries each case's own parameters (workload, modes, limits, profile).
"""

from __future__ import annotations

from dataclasses import dataclass

from tests.e2e.profiler._constants import ProfilerCase

# controller variables forwarded to every node command (none: the cases pass locations on their command lines)
#
# The no-SDK reference (no_sdk, ROCPROFILER_REGISTER_ENABLED=0) is in the default modes (02-05) and in 01 and 30; 06-09
# leave it out: 06 runs counters and PC sampling only (report-only), 07 and 08 are nightly path variants of the
# launch-bound loop (the 15-minute nightly budget; the loop is report-only), and 09 is 05's workload with logging on in
# every run (05 measures the no-SDK reference of that workload).
FORWARDED_ENV: tuple[str, ...] = ()


@dataclass(frozen=True)
class OverheadCase(ProfilerCase):
    """An overhead case; ``args`` are its own parameters."""

    args: tuple[str, ...] = ()


def _ovh(n: int, name: str, workload: str, modes=(), extra=(), ci="weekly", runtime="medium", description=""):
    """One run_overhead.py measurement (drivers/run_overhead.py), judged as the case module describes."""
    args = (workload, *(("--modes", *modes) if modes else ()), *extra)
    return OverheadCase(
        f"rpo_{n:02d}_overhead_{name}",
        "_case_overhead",
        description,
        torch=True,
        ci=ci,
        runtime=runtime,
        stall=1800.0,
        args=args,
    )


def _case(n: int, name: str, module: str, description: str, **kw) -> OverheadCase:
    return OverheadCase(f"rpo_{n}_{name}", module, description, **kw)


CASES: tuple[OverheadCase, ...] = (
    _ovh(
        1,
        "launch_bound",
        "launch_bound",
        modes=(
            "baseline",
            "no_sdk",
            "sdk_idle",
            "marker",
            "kernel",
            "kernel_buffer_only",
            "hip_runtime",
            "sys",
            "sys_inline",
        ),
        extra=("--threshold", "launch_bound:sdk_idle=1"),
        description="host dispatch of tiny kernels: per-dispatch cost of each mode (report-only), except the SDK "
        "loaded but not collecting (limit 1%)",
    ),
    _ovh(
        2,
        "hip_graph",
        "hip_graph",
        extra=("--threshold", "hip_graph:sdk_idle=1"),
        description="HIP graph replay of tiny kernels: graph tracing cost (report-only), except the SDK loaded but not "
        "collecting (limit 1%)",
    ),
    _ovh(
        3,
        "memcpy",
        "memcpy",
        extra=("--threshold", "memcpy:sdk_idle=1"),
        description="large and small copies: copy tracing cost (report-only), except the SDK loaded but not "
        "collecting (limit 1%)",
    ),
    _ovh(
        4,
        "gemm",
        "gemm",
        description="GPU-bound GEMM: noise floor, gated (Kineto's always-loaded SDK against no SDK 1%, SDK loaded but "
        "not collecting 1%, kernel trace 5%, HIP runtime and system trace 15%)",
    ),
    _ovh(
        5,
        "transformer_train",
        "transformer_train",
        description="decoder training step: end-user throughput, gated (Kineto's always-loaded SDK against no SDK "
        "1%, SDK loaded but not collecting 1%, kernel trace 5%, HIP runtime and system trace 15%)",
    ),
    _ovh(
        6,
        "counters_pc_sampling",
        "transformer_train",
        modes=("baseline", "pmc", "pc_sampling"),
        runtime="soak",
        description="counters and host-trap PC sampling on the training step (report-only)",
    ),
    _ovh(
        7,
        "host_queue_buffer",
        "launch_bound",
        modes=("baseline", "kernel"),
        extra=("--env", "DEBUG_CLR_AQL_DEV_QUEUE=0"),
        ci="weekly",
        description="kernel trace cost with HIP queue buffers in host memory (DEBUG_CLR_AQL_DEV_QUEUE=0 in every run)",
    ),
    _ovh(
        8,
        "forced_queue_replacement",
        "launch_bound",
        modes=("baseline", "kernel"),
        extra=("--env", "ROCPROFILER_QUEUE_INTERPOSITION=0"),
        ci="weekly",
        description="kernel trace cost on the forced queue-replacement path (ROCPROFILER_QUEUE_INTERPOSITION=0)",
    ),
    _ovh(
        9,
        "debug_logging",
        "transformer_train",
        modes=("baseline", "kernel"),
        extra=("--env", "AMD_LOG_LEVEL=7"),
        description="kernel trace overhead with AMD_LOG_LEVEL=7 in both the baseline and the profiled runs",
    ),
    _ovh(
        30,
        "graph_launch_idle_sdk",
        "hip_graph",
        modes=("baseline", "no_sdk", "sdk_idle"),
        extra=("--threshold", "hip_graph:sdk_idle=1"),
        description="hipGraphLaunch cost with the SDK loaded but not collecting (limit 1%), against plain PyTorch and "
        "against a run without the SDK (ROCPROFILER_REGISTER_ENABLED=0)",
    ),
)

CASES += (
    _case(
        31,
        "tprof_vs_rocprofv3",
        "_case_tprof_vs_rocprofv3",
        "torch.profiler against rocprofv3 on the same training step: step time and kernels recorded by each",
        torch=True,
        ci="weekly",
        runtime="medium",
        stall=900.0,
    ),
    _case(
        32,
        "torch_compile_training",
        "_case_torch_compile_training",
        "torch.compile training under kernel trace and system trace: added step time within twice the per-event cost "
        "measured in the same session (5%/15% tiers reported)",
        torch=True,
        runtime="soak",
        stall=1800.0,
    ),
    _case(
        33,
        "rocprof_sys_threads",
        "_case_rocprof_sys_threads",
        "rocprof-sys trace cost per kernel launch from 1, 4 and 16 threads (measurement)",
        binaries=("api_overhead_bench",),
        ci="nightly",
        runtime="medium",
        stall=900.0,
    ),
    _case(
        66,
        "hpc_miniapps",
        "_case_hpc_miniapps",
        "stencil and Monte Carlo mini-apps under kernel trace: step time (limit 2%), results, records, durations",
        binaries=("hpc_miniapps",),
        runtime="medium",
        stall=600.0,
    ),
    _case(
        67,
        "hpc_solvers",
        "_case_hpc_solvers",
        "CG solver iteration rate (limit 2%) and 4-stream concurrency (90% kept) under kernel and system trace",
        binaries=("hpc_solvers",),
        runtime="medium",
        stall=600.0,
    ),
    _case(
        68,
        "hf_models",
        "_case_hf_models",
        "BERT and TinyLlama fine-tune steps under kernel trace (limit 5%) and system trace (limit 15%), finite losses",
        torch=True,
        runtime="soak",
        stall=1500.0,
    ),
)

CASES += (
    _case(
        53,
        "vllm_prefill",
        "_case_vllm_prefill",
        "vLLM prefill of long prompts under kernel trace (limit 5%) on each queue path",
        torch=True,
        runtime="soak",
        stall=1800.0,
    ),
    _case(
        54,
        "vllm_serving",
        "_case_vllm_serving",
        "vLLM serving throughput with HIP graphs on and off under kernel trace (limit 5%) on each queue path",
        torch=True,
        runtime="soak",
        stall=1800.0,
    ),
)

CASES += tuple(
    _case(n, name, module, desc, torch=True, runtime="soak", stall=stall, gpus="all")
    for n, name, module, desc, stall in (
        (
            47,
            "ddp_overhead",
            "_case_ddp_overhead",
            "DDP training on every GPU with kernel trace and system trace on every rank: added step time within twice "
            "the per-event cost measured in the same session (5%/15% tiers reported); losses unchanged",
            1800.0,
        ),
        (
            48,
            "tprof_every_rank",
            "_case_tprof_every_rank",
            "torch.profiler window on every DDP rank: GPU events on every rank; the area's window rules on the slowest "
            "rank's steps (15% inside, 1% before and after, recovery, start/stop stall)",
            1800.0,
        ),
        (
            76,
            "resnet_ddp_loaders",
            "_case_resnet_ddp_loaders",
            "ResNet-50 DDP with 8 loader workers per GPU (fork, "
            "forkserver): kernel trace 5%, torch.profiler window 1%",
            1200.0,
        ),
        (
            77,
            "llm_fsdp",
            "_case_llm_fsdp",
            "7B LLM FSDP2 pre-training, compile off and on: kernel trace 5%, ROCTx and "
            "torch.profiler windows, paused and recovery 1%",
            2700.0,
        ),
        (
            83,
            "moe_expert_parallel",
            "_case_moe_expert_parallel",
            "MoE with expert parallelism and all-to-all: kernel "
            "trace 5%, ROCTx and torch.profiler windows, paused and recovery 1%",
            1800.0,
        ),
        (
            84,
            "long_context_cp",
            "_case_long_context_cp",
            "64K and 131K-token context-parallel training: kernel trace 5%, "
            "ROCTx and torch.profiler windows, paused and recovery 1%",
            1800.0,
        ),
    )
)

CASES += (
    _case(
        69,
        "hpc_fft_mpi",
        "_case_hpc_fft_mpi",
        "MPI 2D FFT (rocFFT, host-staged all-to-all) on every GPU under kernel trace: time per transform (limit 2%)",
        optional=("hpc_fft_mpi",),
        runtime="soak",
        stall=900.0,
        gpus="all",
    ),
    _case(
        74,
        "ensemble_output_locations",
        "_case_ensemble_output_locations",
        "one rocprofv3 job per GPU writing to local disk, memory disk and a shared filesystem: complete traces, "
        "start-up 1 s",
        binaries=("opt_app",),
        runtime="medium",
        stall=900.0,
        gpus="all",
    ),
)
CASES += tuple(
    _case(
        n,
        name,
        module,
        desc,
        runtime="soak",
        stall=stall,
        gpus="all",
        optional=opt,
        binaries=("api_overhead_bench",) if n == 92 else (),  # built unconditionally: a missing one is a broken build
    )
    for n, name, module, desc, stall, opt in (
        (
            87,
            "hpcg_ranks",
            "_case_hpcg_ranks",
            "rocHPCG on every GPU: kernel trace on every rank (limit 5%), " "rocprof-compute counters on rank 0",
            1800.0,
            (),
        ),
        (
            88,
            "hpl_node",
            "_case_hpl_node",
            "rocHPL on every GPU: kernel trace (limit 5%), rank-0 counters, telemetry " "(limit 0.5%)",
            2400.0,
            (),
        ),
        (
            90,
            "lammps_kokkos",
            "_case_lammps_kokkos",
            "LAMMPS Kokkos LJ on every GPU: kernel trace (5%), periodic windows " "(1%), one profiled rank",
            3600.0,
            (),
        ),
        (
            91,
            "warpx_ranks",
            "_case_warpx_ranks",
            "WarpX uniform plasma on every GPU: kernel trace (5%), system trace "
            "(15%), inline system trace, HPCToolkit",
            2400.0,
            (),
        ),
        (
            92,
            "openmp_offload_tools",
            "_case_openmp_offload_tools",
            "OpenMP-offload walkers on every GPU: kernel trace " "(5%), OMPT, rocprof-sys sampling, TAU",
            1800.0,
            ("omp_walkers",),
        ),
    )
)

CASES += (
    _case(
        75,
        "vllm_replicas",
        "_case_vllm_replicas",
        "one 7B vLLM replica per GPU behind a round-robin router: throughput under kernel trace (limit 5%), traces",
        torch=True,
        runtime="soak",
        stall=1200.0,
        gpus="all",
    ),
    *(
        _case(
            79,
            f"vllm_tp8_{p}",
            "_case_vllm_tp8_serving",
            f"vLLM 70B FP8 TP8 serving, {d}: decode latency under kernel trace (5%), engine torch.profiler window",
            torch=True,
            runtime="soak",
            stall=2700.0,
            gpus="all",
            args=(p,),
        )
        for p, d in (("chat", "1K/1K streaming load"), ("long", "8K and 32K prompts with chunked prefill"))
    ),
)

CASES += tuple(
    _case(
        96,
        f"laghos_caliper_{v}",
        "_case_laghos_caliper",
        f"Laghos with Caliper on every GPU, {d}: Caliper (2%), its ROCTx regions under marker trace with telemetry "
        "(5%), two SDK clients",
        runtime="soak",
        stall=1800.0,
        gpus="all",
        args=(v,),
    )
    for v, d in (("apu", "MI300A unified memory"), ("dgpu", "discrete Instinct GPU, explicit device memory"))
)

# Known product defects of this sub-area (plain-English descriptions); the area's keys (for example kineto_clock_gap)
# are known here too.
# forkserver_workers_crash (76) is shared with the pytorch sub-area: area table
KNOWN_DEFECTS: dict[str, str] = {
    "ompt_trace_target_reduction_abort": (
        "rocprofv3 --ompt-trace aborts at an OpenMP target region with a reduction (exit 134 with a fatal "
        "'pop_latest_correlation_id is happening out of order' line); reported by others"
    ),
    "rocprof_sys_multithread_segv": (
        "rocprof-sys-run --trace --rocm kills a program launching kernels from 16 threads with SIGSEGV now and then "
        "(rocprofiler-systems reports the signal; seen on Strix Halo)"
    ),
    "sys_trace_api_cost": (
        "rocprofv3 --sys-trace makes a launch-heavy fine-tune step (about 40,000 HIP API calls per step) 1.7-1.9x "
        "slower: HIP API tracing alone costs about 0.6 us per call, and the inline queue path does not help"
    ),
    "kernel_trace_dispatch_cost": (
        "rocprofv3 --kernel-trace adds about 3.7-3.8 us per kernel dispatch, so an 8-GPU MoE expert-parallel training "
        "step with about 10,000 dispatches is about 15% slower, also inside a --selected-regions window"
    ),
}
