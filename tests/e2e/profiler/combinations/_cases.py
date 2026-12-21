# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Case table and known-defect descriptions of the rocprofv3 feature-combination cases.

One case per combination (MX: maximal combinations, S: stand-alone checks, RF: every refused pair) and per profiling
recipe (UC) of ``drivers/rocprofv3_features.py``, numbered in catalog order (combinations and RF from 311, recipes
from 341), plus the multi-GPU combination case 310. The node-side runner ``drivers/feature_combo_run.py`` runs and
checks one combination; ``_case_feature_combo.py`` turns its result into the verdict.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import pathlib
import sys

from tests.e2e.profiler._constants import ProfilerCase

DRIVERS = pathlib.Path(__file__).resolve().parent / "drivers"


def _catalog():
    # the catalog imports the node_helper option list through drivers/_node_helper_path.py, as on the node
    sys.path.insert(0, str(DRIVERS))
    try:
        spec = importlib.util.spec_from_file_location("_combo_catalog", DRIVERS / "rocprofv3_features.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(DRIVERS))
    return mod


CATALOG = _catalog()


@dataclass(frozen=True)
class ComboCase(ProfilerCase):
    """A feature-combination case: ``combo`` is the combination or recipe id of the catalog (empty for 310)."""

    combo: str = ""
    timeout: float = 5400.0


# programs each workload of the catalog runs (required; optional ones are built only when their libraries exist)
WORKLOAD_PROGRAMS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "feat_app": (("feat_app",), ()),
    "feat_app_xnack": (("feat_app",), ()),
    "combo_mgpu": (("combo_mgpu",), ()),
    "attach_target": (("attach_target",), ()),
    "mpi_app": (("feat_app",), ()),
    "omp_app": ((), ("omp_app",)),
    "rccl_app": ((), ("rccl_allreduce",)),
    "kokkos_app": ((), ()),
    "rocshmem_app": ((), ("rocshmem-demo",)),
    "torch_app": ((), ()),
    "rocdecode_app": ((), ()),
    "hipfile_app": ((), ("hipfile_roundtrip",)),
    "none": ((), ()),
}
# workloads on two GPUs (the second acquired GPU is the runner's second GPU) or on every GPU of the node
WORKLOAD_GPUS: dict[str, int | str] = {"combo_mgpu": "all", "rccl_app": 2, "rocshmem_app": 2}
# measured on one GPU in under a minute each (MI325X, Strix Halo), unprivileged, without thread trace, SPM sessions,
# PC sampling, PyTorch or tools outside the ROCm install (UC8 reads a Perfetto trace: weekly); the others run weekly
NIGHTLY: set[str] = {
    "rpo_314_feature_combo_MX4",
    "rpo_315_feature_combo_MX5",
    "rpo_319_feature_combo_MX9",
    "rpo_324_feature_combo_MX14",
    "rpo_329_feature_combo_S1",
    "rpo_330_feature_combo_S2",
    "rpo_334_feature_combo_S6",
    "rpo_336_feature_combo_S8",
    "rpo_337_feature_combo_RF",
    "rpo_341_profiling_recipe_UC1",
    "rpo_342_profiling_recipe_UC2",
    "rpo_343_profiling_recipe_UC3",
    "rpo_344_profiling_recipe_UC4",
    "rpo_346_profiling_recipe_UC6",
}


def _risky(cid: str, features) -> bool:
    """A risky set in the combination, or the combination risky as a whole (CATALOG.RISKY_COMBOS)."""
    return cid in CATALOG.RISKY_COMBOS or any(k == "risky" and s <= set(features) for k, s, _ in CATALOG.CONSTRAINTS)


def _case(n: int, kind: str, cid: str, wl: str, features: dict, purpose: str) -> ComboCase:
    progs, optional = WORKLOAD_PROGRAMS[wl]
    if "preload" in features:
        progs = (*progs, "libpreload_probe.so")
    if cid == "RF":
        progs = ("feat_app", "attach_target")
    recipe = kind == "profiling_recipe"
    case_id = f"rpo_{n}_{kind}_{cid}"
    return ComboCase(
        case_id,
        "_case_feature_combo",
        f"rocprofv3 {'profiling recipe' if recipe else 'feature combination'} {cid} ({wl}): {purpose}",
        binaries=progs,
        optional=optional,
        torch=wl == "torch_app",
        root=wl == "attach_target",
        attach="attach" in features,
        ci="nightly" if case_id in NIGHTLY else "weekly",
        runtime="fast",
        stall=1200.0 if recipe else 1500.0,
        risky=_risky(cid, features),
        known=COMBO_KNOWN.get(cid, ()),
        gpus=WORKLOAD_GPUS.get(wl, 1),
        combo=cid,
        timeout=3600.0 if recipe else 5400.0,
    )


def _cases() -> tuple[ComboCase, ...]:
    out = [
        ComboCase(
            "rpo_310_feature_combinations_multi_gpu",
            "_case_combinations_multi_gpu",
            "tracing, counters, thread trace (3 of all GPUs, shuffled ROCR_VISIBLE_DEVICES), selected regions, PC "
            "sampling and SPM combined on every GPU: exact counts per GPU; refused pairs reported",
            binaries=("combo_mgpu",),
            root=True,
            runtime="medium",
            stall=1500.0,
            risky=True,
            gpus="all",
        )
    ]
    combos = [
        *CATALOG.COMBOS,
        ("RF", "feat_app", {}, "every refused pair of options: refused with a message, no abort", True),
    ]
    for n, (cid, wl, features, purpose, _standalone) in enumerate(combos, start=311):
        out.append(_case(n, "feature_combo", cid, wl, features, purpose))
    for n, (rid, wl, features, question, _checks) in enumerate(CATALOG.RECIPES, start=341):
        out.append(_case(n, "profiling_recipe", rid, wl, features, question))
    return tuple(out)


# Known product defects, by the key the runner tags failed checks with (plain-English descriptions). Keys the area
# already defines with the same defect (spm_first_launch_only, attach_exit_during_detach, att_consecutive_reset, and the
# keys the coverage sub-area reports too: summary_output_path, spm_output_rocpd_only, ompt_rocpd_only_no_warning,
# rocjpeg_rocpd_missing, att_no_intercept_all_se) are taken from the area's table.
KNOWN_DEFECTS: dict[str, str] = {
    "kfd_csv_empty": (
        "rocprofv3 --kfd-trace writes no KFD event records to the CSV output (the CSV writer for KFD events writes "
        "nothing); the rocpd and JSON outputs of the same run have them"
    ),
    "pmc_first_launch_only": (
        "with thread trace (--att) in the same run, rocprofv3 --pmc collects counters only for the first launch of "
        "each kernel unless --kernel-iteration-range is given"
    ),
    "att_buffer_loss_unreported": (
        "a thread trace that loses data (the decoder reports 'Data Lost' or 'Wave incomplete') prints no message that "
        "the thread-trace buffer was full"
    ),
    "perfetto_small_buffer_loss": (
        "rocprofv3 Perfetto output: --perfetto-buffer-fill-policy is not passed on to the tool, and a small "
        "--perfetto-buffer-size or --perfetto-shmem-size-hint keeps only a fraction of the kernels (or an unreadable "
        "trace) without reporting the loss"
    ),
    "spm_unit_refclk_abort": (
        "rocprofv3 SPM with --spm-sample-interval-unit refclk_cycles (documented for gfx1200 and later only) aborts "
        "the running application at its first profiled dispatch instead of being refused before it starts"
    ),
    "sq_waves_sporadic_miscount": (
        "rocprofv3 --pmc on Strix Halo (gfx1151): now and then one or two dispatches of a run read a wrong SQ_WAVES (0 "
        "or another value) that restored waves do not explain"
    ),
    "spm_collection_period_abort": (
        "rocprofv3 SPM with --collection-period and kernel tracing aborts while writing the rocpd database "
        "(std::out_of_range from unordered_map::at, exit 134, no database) when an SPM-sampled dispatch falls outside "
        "the periods"
    ),
    "collection_period_counters_not_windowed": (
        "rocprofv3 --pmc with --collection-period collects and writes counters for every kernel dispatch of the run, "
        "also before, between and after the periods (the kernel trace of the same run keeps only the dispatches inside "
        "them), and nothing tells the user"
    ),
}

# The known defects each combination can report, by combination or recipe id (the others report none): the runner
# (drivers/feature_combo_run.py) tags a failed check by the combination's features and output formats, so its cases
# share one module and list their keys here. Left out: spm_first_launch_only for MX3 and MX18 (their SPM check counts
# records, which the first-launch filter does not make zero). No key without a filed issue: the S2 abort (counters,
# kernel trace and collection period) and the MX7 attach-parent traceback stopped reproducing before they were filed,
# so a recurrence fails as new.
COMBO_KNOWN: dict[str, tuple[str, ...]] = {
    "MX1": ("att_multi_kernel_fault", "summary_output_path"),
    "MX4": ("sq_waves_sporadic_miscount", "summary_output_path"),
    "MX5": ("collection_period_counters_not_windowed", "sq_waves_sporadic_miscount"),
    "S2": ("sq_waves_sporadic_miscount",),
    "MX6": ("pmc_first_launch_only",),
    "MX7": ("attach_exit_during_detach",),
    "MX9": ("ompt_rocpd_only_no_warning",),
    "MX13": ("rocjpeg_rocpd_missing",),
    "MX15": ("perfetto_small_buffer_loss",),
    "MX16": ("att_buffer_loss_unreported", "summary_output_path"),
    "MX17": ("summary_output_path",),
    "MX18": ("spm_collection_period_abort", "summary_output_path"),
    "S3": ("att_consecutive_reset",),
    "S5": ("att_no_intercept_all_se",),
    "S7": ("spm_unit_refclk_abort",),
}

CASES: tuple[ComboCase, ...] = _cases()
