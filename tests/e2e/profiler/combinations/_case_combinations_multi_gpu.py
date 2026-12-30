# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""rocprofv3 features combined in one run, on every acquired GPU (multi-GPU feature combinations).

ROCR_VISIBLE_DEVICES lists the GPUs in a seeded random order (ROCM_TEST_PROFILER_SEED, default 1) and --att-gpu-index
selects 3 of them (node-order indexes, as in ROCR_VISIBLE_DEVICES). combo_mgpu runs the same work on every visible GPU,
one thread and stream each: 18 dispatches of six GPU-filling kernels (2,432 workgroups of 256 threads), 4 memory copies,
one ROCTx range; the program checks its own results. ``drivers/combo_check.py`` maps every record to its node-order GPU
and compares it with these counts. Combinations (rocprofv3 refuses SPM with --pmc or PC sampling, ATT perfcounters with
--pmc, and --selected-regions with consecutive kernels or --collection-period, so these run separately):

  K1  kernel, copy, marker and HIP runtime trace + --pmc SQ_WAVES GRBM_GUI_ACTIVE + thread trace on 3 GPUs (SE 0 of
      every die), CSV and rocpd: every count exact, SQ_WAVES = waves of the grid on every dispatch, 6 one-kernel
      thread-trace outputs on each selected GPU only, rocpd kernel count = CSV;
  K1b K1's counters and thread trace with --kernel-iteration-range [1-100]: counters on all 18 dispatches of every GPU;
  K2  kernel trace + --pmc + thread trace with every SE, --att-target-cu 0, --att-simd-select 0xF,
      --kernel-include-regex "beta|omega" --kernel-iteration-range [1-2]: counters and thread trace only for the first
      two beta and omega launches of each GPU (4), thread trace on the 3 GPUs only;
  K3  kernel, copy and marker trace + thread trace with --att-perfcounters SQ_WAVES --att-perfcounter-ctrl 4;
  K4  kernel and HIP runtime trace + --att-no-detail, every SE, 16 MB buffer: raw traces for 6 dispatches per GPU;
  K5  --selected-regions + kernel and copy trace + --pmc + marker-controlled thread trace on 3 GPUs: only the window's
      dispatches, copies and counters (6, 2, 6 per GPU); thread trace on 3 agents with only the window's kernels;
  K6  host-trap PC sampling (1 ms) + kernel, copy, marker and HIP runtime trace: samples on every GPU;
  K7  SPM (SQ_WAVES, 8,192 sclk cycles) + kernel, copy and marker trace, CSV and rocpd: SPM samples in both formats;
  R1-R4 the refused pairs: refused with a message, not run without a message or aborted.

Consecutive-kernel thread trace is not combined (it can reset the node). Per-dispatch thread trace with --pmc on 3 of 8
GPUs has reset a whole node, so the case is risky (own opt-in) and needs the whole node.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re

from tests.common.profiler import hw_profile
from tests.common.profiler.command import join
from tests.common.profiler.node_helper.refusal import refusal_outcome
from tests.common.profiler.priv import require_root_or_sudo
from tests.common.profiler.verdict import INFRA_ERROR, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.combinations._case_feature_combo import acquired_gpus
from tests.e2e.profiler.combinations._cases import DRIVERS

COUNTERS = ("GRBM_GUI_ACTIVE", "SQ_WAVES")


def _gpu_plan():
    spec = importlib.util.spec_from_file_location("_combo_gpu_plan", DRIVERS / "gpu_plan.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def plan(gpus: list[int], seed: int) -> tuple[list[int], list[int]]:
    """(order, selected): the node runner's plan (drivers/gpu_plan.py), so 310 and MX6 trace the same GPUs."""
    return _GPU_PLAN.plan(gpus, seed)


_GPU_PLAN = _gpu_plan()


def combos(
    n: int, sel: list[int], waves: int, se_first: str, se_all: str
) -> list[tuple[str, list[str], dict, list[str]]]:
    """(name, program args, combo_check expectations, rocprofv3 options) of K1-K7."""
    tr = ["--kernel-trace", "--memory-copy-trace", "--marker-trace"]
    att = ["--att", "--att-gpu-index", ",".join(map(str, sel))]
    pmc = ["--pmc", "SQ_WAVES", "GRBM_GUI_ACTIVE"]
    return [
        (
            "K1_traces_counters_att",
            ["2432", "2000", "0"],
            {
                "gpus": n,
                "dispatches": 18,
                "copies": 4,
                "markers": n,
                "launches": 18 * n,
                "pmc": 18,
                "waves": waves,
                "att_gpus": sel,
                "att_outputs": 6,
                "rocpd": 1,
            },
            [*tr, "--hip-runtime-trace", *pmc, *att, "--att-shader-engine-mask", se_first, "-f", "csv", "rocpd"],
        ),
        (
            "K1b_counters_att_iteration_range",
            ["2432", "2000", "0"],
            {"gpus": n, "dispatches": 18, "pmc": 18, "waves": waves},
            [
                "--kernel-trace",
                *pmc,
                *att,
                "--att-shader-engine-mask",
                se_first,
                "--kernel-iteration-range",
                "[1-100]",
                "-f",
                "csv",
            ],
        ),
        (
            "K2_att_selection_params",
            ["2432", "2000", "0"],
            {
                "gpus": n,
                "dispatches": 18,
                "pmc": 4,
                "waves": waves,
                "att_gpus": sel,
                "att_outputs": 4,
                "att_kernels": ["B", "O"],
            },
            [
                "--kernel-trace",
                *pmc,
                *att,
                "--att-shader-engine-mask",
                se_all,
                "--att-target-cu",
                "0",
                "--att-simd-select",
                "0xF",
                "--kernel-include-regex",
                "beta|omega",
                "--kernel-iteration-range",
                "[1-2]",
                "-f",
                "csv",
            ],
        ),
        (
            "K3_att_perfcounters",
            ["2432", "2000", "0"],
            {"gpus": n, "dispatches": 18, "copies": 4, "markers": n, "att_gpus": sel, "att_outputs": 6},
            [
                *tr,
                *att,
                "--att-shader-engine-mask",
                se_first,
                "--att-perfcounters",
                "SQ_WAVES",
                "--att-perfcounter-ctrl",
                "4",
                "-f",
                "csv",
            ],
        ),
        (
            "K4_att_nodetail_buffer",
            ["2432", "2000", "0"],
            {"gpus": n, "dispatches": 18, "launches": 18 * n, "att_gpus": sel, "att_outputs": 6, "att_raw": 1},
            [
                "--kernel-trace",
                "--hip-runtime-trace",
                *att,
                "--att-no-detail",
                "--att-shader-engine-mask",
                se_all,
                "--att-buffer-size",
                "16777216",
                "-f",
                "csv",
            ],
        ),
        (
            "K5_selected_regions",
            ["2432", "2000", "1"],
            {
                "gpus": n,
                "dispatches": 6,
                "copies": 2,
                "pmc": 6,
                "waves": waves,
                "att_gpus": sel,
                "att_device": 1,
                "att_kernels": ["A", "B", "V", "G2", "O"],
            },
            [
                "--selected-regions",
                "--kernel-trace",
                "--memory-copy-trace",
                *pmc,
                *att,
                "--att-shader-engine-mask",
                se_first,
                "-f",
                "csv",
            ],
        ),
        (
            "K6_pc_sampling_traces",
            ["2432", "20000", "0"],
            {"gpus": n, "dispatches": 18, "copies": 4, "markers": n, "launches": 18 * n, "pcs": 1},
            [
                *tr,
                "--hip-runtime-trace",
                "--pc-sampling-beta-enabled",
                "--pc-sampling-unit",
                "time",
                "--pc-sampling-method",
                "host_trap",
                "--pc-sampling-interval",
                "1000",
                "-f",
                "csv",
            ],
        ),
        (
            "K7_spm_traces",
            ["2432", "2000", "0"],
            {"gpus": n, "dispatches": 18, "copies": 4, "markers": n, "spm": 1},
            [
                *tr,
                "--spm-beta-enabled",
                "--spm",
                "SQ_WAVES",
                "--spm-sample-interval",
                "8192",
                "--spm-sample-interval-unit",
                "sclk_cycles",
                "-f",
                "csv",
                "rocpd",
            ],
        ),
    ]


REFUSALS = [
    (
        "R1_spm_with_pmc",
        ["--spm-beta-enabled", "--spm", "SQ_WAVES", "--spm-sample-interval", "8192", "--pmc", "SQ_WAVES"],
    ),
    (
        "R2_att_perfcounters_with_pmc",
        ["--att", "--att-perfcounters", "SQ_WAVES", "--att-perfcounter-ctrl", "4", "--pmc", "SQ_WAVES"],
    ),
    ("R3_regions_with_consecutive", ["--selected-regions", "--att", "--att-consecutive-kernels", "3"]),
    ("R4_regions_with_collection_period", ["--selected-regions", "--kernel-trace", "--collection-period", "0:1:1"]),
]


def combo_bad(name: str, rc: int, prog: str, check_line: str) -> list[str]:
    """Failures of one combination: its exit status and self-check, and combo_check's bad= list."""
    bad = []
    if rc != 0 or "ok=1" not in prog:
        bad.append(f"{name}_rc{rc}")
    if not check_line.endswith("bad=-"):
        bad.append(f"{name}:{check_line.rsplit('bad=', 1)[-1] if 'bad=' in check_line else 'checker_failed'}")
    return bad


def program_ran(output: str) -> bool:
    """combo_mgpu printed its result line: rocprofv3 let the program run (a refusal must stop it first)."""
    return any(ln.startswith("DONE ") for ln in output.splitlines())


def refusal_bad(name: str, rc: int, output: str) -> list[str]:
    """[] when rocprofv3 refused (the shared definition, node_helper/refusal.py), else why not."""
    out = refusal_outcome(rc, output, program_ran=program_ran(output))
    if out.refused:
        return []
    if out.why.startswith("no_message"):
        return [f"{name}_no_message"]
    if out.why.startswith("program_ran"):
        return [f"{name}_program_ran"]
    return [f"{name}_rc{rc}"]


def classify(bad: list[str]) -> list[tuple[str, str | None]]:
    """(failure, known-defect key or None): K1 short of counter rows while K1b (iteration range) is complete, and K5's
    counted window, are the counters' first-launch filter; no SPM data in CSV is the SPM CSV gap."""
    k1b_failed = any(b.startswith("K1b_") for b in bad)
    out = []
    for b in bad:
        if b == "K1_traces_counters_att:pmc_dispatch_count":
            out.append((b, None if k1b_failed else "pmc_first_launch_only"))
        elif b == "K5_selected_regions:pmc_dispatch_count":
            out.append((b, "pmc_first_launch_only"))
        elif b == "K7_spm_traces:spm_missing_in_csv":
            out.append((b, "spm_output_rocpd_only"))
        else:
            out.append((b, None))
    return out


def run(ctx: CaseContext) -> Verdict:
    require_root_or_sudo(ctx.facts(), "the case can reset the GPUs of the node")
    hw = ctx.hw()
    missing = [c for c in COUNTERS if hw_profile.counter(c, hw) != c]
    if missing:
        return Verdict(UNSUPPORTED, reason=f"counters {missing} not on {hw.get('gfx')}")
    gaps = [f for f in ("att", "spm", "pcs_host_trap") if not hw_profile.supports(f, hw)]
    if gaps:
        return Verdict(UNSUPPORTED, reason=f"{','.join(gaps)} not on {hw.get('gfx')}")
    gpus = acquired_gpus(ctx.facts())
    if len(gpus) < 2:
        return Verdict(UNSUPPORTED, reason=f"needs at least 2 GPUs (acquired {len(gpus)})")
    order, sel = plan(gpus, int(os.environ.get("ROCM_TEST_PROFILER_SEED", "1") or 1))
    env = {"ROCR_VISIBLE_DEVICES": ",".join(map(str, order))}
    waves = 2432 * 256 // int(hw.get("wave_size") or 64)
    n = len(order)
    exe = ctx.binaries["combo_mgpu"]
    ctx.log(f"GPUs={n} ROCR_VISIBLE_DEVICES={env['ROCR_VISIBLE_DEVICES']} --att-gpu-index {sel}")
    ref = ctx.run([exe, "2432", "200", "0"], cwd=ctx.work, timeout=600, env=env, label="no_profiler")
    if ref.rc != 0 or "ok=1" not in ref.output:
        return Verdict(INFRA_ERROR, reason=f"combo_mgpu fails without a profiler (rc {ref.rc}): {ref.output[-400:]}")
    bad: list[str] = []
    ev: dict = {"order": env["ROCR_VISIBLE_DEVICES"], "selected": sel}
    details: dict[str, str] = {}
    for name, args, exp, opts in combos(
        n, sel, waves, hw_profile.se_mask("first-per-xcc", hw), hw_profile.se_mask("all", hw)
    ):
        d = ctx.path(name)
        rr = ctx.run(
            [ctx.rocprofv3, *opts, "-d", d, "-o", "run", "--", exe, *args],
            cwd=ctx.work,
            timeout=1200,
            env=env,
            label=name,
        )
        rc = hw_profile.shell_rc(rr.rc)
        prog = next((ln for ln in rr.output.splitlines() if ln.startswith("DONE")), "")
        check = ctx.tool("combo_check.py", d, json.dumps(exp), base=ctx.staged["drivers"]).splitlines()
        line = check[-1] if check else ""
        lost = len(re.findall(r"data lost", rr.output, re.I))
        ctx.log(f"{name} rc={rc} [{prog}] {line} data_lost_messages={lost}")
        b = combo_bad(name, rc, prog, line)
        bad += b
        for x in b:
            details[x] = f"rc={rc} [{prog}] {line[-300:]}"
        ev[name] = "ok" if line.endswith("bad=-") else "fail"
        ctx.sh(f"find {join([d])} \\( -name '*.att' -o -name '*.json' \\) -size +1M -delete 2>/dev/null; true")
    for name, opts in REFUSALS:
        d = ctx.path(name)
        rr = ctx.run(
            [ctx.rocprofv3, *opts, "-d", d, "-o", "run", "--", exe, "2432", "200", "0"],
            cwd=ctx.work,
            timeout=300,
            env=env,
            label=name,
        )
        rc = hw_profile.shell_rc(rr.rc)
        ref = refusal_outcome(rc, rr.output, program_ran=program_ran(rr.output))
        ctx.log(f"{name} rc={rc} {ref.why} message={ref.message!r}")
        b = refusal_bad(name, rc, rr.output)
        bad += b
        for x in b:
            details[x] = f"rc={rc} {ref.why} message={'yes' if ref.message else 'none'}"
        ev[name] = f"rc{rc}"
        ctx.rm(d)
    findings = [Finding("310", b, details.get(b, ""), k) for b, k in classify(bad)]
    return Verdict.from_findings(findings, evidence=ev)
