# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""rocprofv3 option and combination coverage on one GPU with feat_app (known counts), node side.

  feat_matrix.py --rocm R --out O --gpu G --hw HW.json --app feat_app [config names...]

Every configuration runs feat_app once under rocprofv3 with its options (``base``: no profiler) and prints
``feat <config> rc=<exit> wall_s=<s> files[...] kernels[...] errors=N [first=...] done=True|False summary_bytes=<n|->``
(plus ``summary_rows_stdout=``/``summary_rows_stderr=`` for the summary-stream configs), or ``feat <config>
skipped=unsupported(<feature>)`` / ``skipped=no_tool(<what>)``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile
import time

import labcommon as lc

PCS = "--pc-sampling-beta-enabled --pc-sampling-unit time --pc-sampling-method host_trap"
# SPM-capable counters with an explicit interval (SPM without an interval aborts the application, and a counter that is
# not SPM-capable is dropped, so the combinations would never be reached otherwise)
SPM = (
    "--spm-beta-enabled --spm SQ_WAVES SQ_BUSY_CYCLES --spm-sample-interval 8192 --spm-sample-interval-unit sclk_cycles"
)


def att_mask(gpu: str) -> tuple[str, str]:
    """Thread trace records one CU per shader engine, so k_scratch (64 workgroups) is forced onto CU 0 of SE 0 of every
    XCC: HSA_CU_MASK bit i = XCC i % n_xcc, SE (i / n_xcc) % SEs per XCC, CU i / (n_xcc * SEs per XCC)."""
    nx, spx = 1, 4
    node = lc.gpu_node(gpu)
    if node is not None:
        p = lc.props_of(node)
        nx = max(1, p.get("num_xcc", 1))
        spx = p.get("array_count", 4) // nx
    sem = 0
    for x in range(nx):
        sem |= 1 << (x * spx)
    return f"--att --att-target-cu 0 --att-shader-engine-mask 0x{sem:x}", f"HSA_CU_MASK=0:0-{nx - 1}"


def configs(hw: lc.Hw, gpu: str) -> list[tuple[str, str, str]]:
    att, attenv = att_mask(gpu)
    kreplay = " ".join(x for x in ("SQ_WAVES", hw.counter("TCC_HIT_sum"), hw.counter("TA_BUSY_avr")) if x)
    return [
        ("base", "", ""),
        ("kt", "--kernel-trace", ""),
        ("hip", "--hip-trace", ""),
        ("hip_runtime", "--hip-runtime-trace", ""),
        ("hip_compiler", "--hip-compiler-trace", ""),
        ("hsa", "--hsa-trace", ""),
        ("hsa_parts", "--hsa-core-trace --hsa-amd-trace --hsa-image-trace --hsa-finalizer-trace", ""),
        ("marker", "--marker-trace", ""),
        ("copy", "--memory-copy-trace", ""),
        ("alloc", "--memory-allocation-trace", ""),
        ("scratch", "--kernel-trace --scratch-memory-trace", ""),
        ("graph", "--kernel-trace --hip-graph-trace", ""),
        ("event", "--kernel-trace --hip-event-trace", ""),
        ("kfd", "--kfd-trace", ""),
        ("kfd_pages_xnack", "--kfd-page-migration-trace --kfd-page-mapping-trace", "HSA_XNACK=1"),
        ("kfd_queue", "--kfd-queue-trace --kfd-dropped-events-trace", ""),
        ("runtime", "--runtime-trace", ""),
        ("sys", "--sys-trace", ""),
        (
            "stats",
            "--kernel-trace --memory-copy-trace --stats --summary --summary-per-domain --summary-output-file SUMMARY",
            "",
        ),
        (
            "summary_groups",
            "--kernel-trace --memory-copy-trace --summary --summary-groups KERNEL_DISPATCH|MEMORY_COPY "
            "--summary-output-file SUMMARY",
            "",
        ),
        ("summary_stderr", "--kernel-trace --summary --summary-output-file stderr", ""),
        ("summary_default", "--kernel-trace --summary", ""),
        ("summary_doc_name", "-S -D --summary-output-file filename --sys-trace", ""),
        ("rename", "--kernel-trace --marker-trace --kernel-rename", ""),
        ("iter_range", "--pmc SQ_WAVES --kernel-iteration-range [1,[3-5]]", ""),
        ("include", "--pmc SQ_WAVES --kernel-include-regex k_graph", ""),
        ("exclude", "--pmc SQ_WAVES --kernel-exclude-regex k_compute|k_graph", ""),
        ("fmt_json", "--kernel-trace --memory-copy-trace -f json", ""),
        ("fmt_pftrace", "--kernel-trace --memory-copy-trace -f pftrace", ""),
        ("fmt_otf2", "--kernel-trace --memory-copy-trace -f otf2", ""),
        ("fmt_rocpd", "--kernel-trace --memory-copy-trace -f rocpd", ""),
        ("fmt_all", "--sys-trace -f csv json pftrace otf2 rocpd", ""),
        ("group_queue", "--kernel-trace --memory-copy-trace --group-by-queue -f pftrace", ""),
        ("perfetto_system", "--kernel-trace -f pftrace --perfetto-backend system", ""),
        ("min_output", "--kernel-trace --memory-copy-trace --scratch-memory-trace --minimum-output-data 100", ""),
        ("process_sync", "--kernel-trace --process-sync", ""),
        ("no_signal", "--kernel-trace --disable-signal-handlers", ""),
        ("output_config", "--kernel-trace --output-config", ""),
        ("pmc", "--pmc SQ_WAVES GRBM_COUNT", ""),
        ("pmc_kreplay", f"--pmc {kreplay} --replay-mode kernel --kernel-replay-beta-enabled", ""),
        ("spm", SPM, ""),
        ("att", f"{att} --kernel-include-regex k_scratch", attenv),
        ("att_nodetail", f"{att} --att-no-detail --kernel-include-regex k_scratch", attenv),
        ("att_perfcounters", f"{att} --att-perfcounters SQ_WAVES --kernel-include-regex k_scratch", attenv),
        ("pcs_100us", f"{PCS} --pc-sampling-interval 100", ""),
        ("pcs_1ms", f"{PCS} --pc-sampling-interval 1000", ""),
        ("pcs_10ms", f"{PCS} --pc-sampling-interval 10000", ""),
        (
            "pcs_stochastic",
            "--pc-sampling-beta-enabled --pc-sampling-unit cycles --pc-sampling-method stochastic "
            "--pc-sampling-interval 1048576",
            "",
        ),
        (
            "c_all_trace",
            "--sys-trace --hsa-trace --memory-allocation-trace --scratch-memory-trace --kfd-trace --stats --summary "
            "--summary-output-file SUMMARY -f csv json pftrace otf2 rocpd",
            "",
        ),
        ("c_pmc_kt", "--pmc SQ_WAVES --kernel-trace --memory-copy-trace", ""),
        ("c_pmc_sys", "--pmc SQ_WAVES --sys-trace", ""),
        ("c_pmc_marker_rename", "--pmc SQ_WAVES --marker-trace --kernel-rename", ""),
        ("c_pmc_period", "--pmc SQ_WAVES --kernel-trace --collection-period 0:500:0 --collection-period-unit msec", ""),
        ("c_pcs_kt", f"{PCS} --pc-sampling-interval 1000 --kernel-trace --memory-copy-trace", ""),
        ("c_pcs_sys", f"{PCS} --pc-sampling-interval 1000 --sys-trace", ""),
        ("c_att_kt", "--att --kernel-trace --memory-copy-trace --kernel-include-regex k_scratch", ""),
        ("c_att_pmc", "--att --pmc SQ_WAVES --kernel-include-regex k_scratch", ""),
        ("c_spm_kt", f"{SPM} --kernel-trace", ""),
        ("c_spm_pmc", f"{SPM} --pmc SQ_WAVES", ""),
        ("c_spm_pcs", f"{SPM} {PCS} --pc-sampling-interval 1000", ""),
        ("c_att_pcs", f"--att --kernel-include-regex k_scratch {PCS} --pc-sampling-interval 1000", ""),
        (
            "spm_ok",
            "--spm-beta-enabled --spm SQ_WAVES --spm-sample-interval 8192 --spm-sample-interval-unit sclk_cycles",
            "",
        ),
        ("att_semask", f"--att --att-shader-engine-mask {hw.se_all} --kernel-include-regex k_scratch", ""),
        (
            "pcs_csv",
            "--pc-sampling-beta-enabled --pc-sampling-unit time --pc-sampling-method host_trap "
            "--pc-sampling-interval 1000 -f csv",
            "",
        ),
        (
            "pcs_stoch_csv",
            "--pc-sampling-beta-enabled --pc-sampling-unit cycles --pc-sampling-method stochastic "
            "--pc-sampling-interval 1048576 -f csv",
            "",
        ),
        (
            "c_pmc_kt_period",
            "--pmc SQ_WAVES --kernel-trace --collection-period 0:500:0 --collection-period-unit msec",
            "",
        ),
    ]


def summary_rows(text: str) -> int:
    return lc.count_lines(text, r"\|\s*KERNEL_DISPATCH\s*\|")


def start_traced(d: Path, env: dict) -> tuple[object | None, dict, Path | None]:
    """The system Perfetto backend needs the traced service (documented); a separate socket pair keeps this run off any
    traced already running on the host. ROCM_TEST_PROFILER_TRACED names traced or tracebox when neither is on PATH."""
    import subprocess

    tb = os.environ.get("ROCM_TEST_PROFILER_TRACED") or lc.which("traced", env) or lc.which("tracebox", env)
    if not tb:
        return None, env, None
    ps = Path(tempfile.mkdtemp(prefix="rocm_test_pf_"))
    env = dict(env, PERFETTO_PRODUCER_SOCK_NAME=f"{ps}/producer", PERFETTO_CONSUMER_SOCK_NAME=f"{ps}/consumer")
    argv = [tb, "traced"] if tb.endswith("tracebox") else [tb]
    log_f = open(d / "traced.log", "w")  # noqa: SIM115 - lives as long as the service
    p = lc.procs.spawn_group(argv, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    for _ in range(50):
        if (ps / "producer").exists():
            break
        time.sleep(0.1)
    return p, env, ps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rocm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--hw")
    ap.add_argument("--app", required=True)
    ap.add_argument("only", nargs="*")
    a = ap.parse_args()
    hw = lc.Hw(a.hw)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env0 = lc.base_env(a.rocm, a.gpu)
    rocprofv3 = f"{a.rocm}/bin/rocprofv3"
    for name, opts, envx in configs(hw, a.gpu):
        if a.only and name not in a.only:
            continue
        u = hw.unsupported(f"{opts} {envx}")
        if u:
            lc.log(f"feat {name} skipped=unsupported({u})")
            continue
        d = lc.fresh_dir(out / name)
        opts = opts.replace("SUMMARY", f"{d}/summary.txt")
        env = lc.with_env(env0, envx)
        traced, ps = None, None
        if " --perfetto-backend system " in f" {opts} ":
            traced, env, ps = start_traced(d, env)
            if traced is None:
                lc.log(f"feat {name} skipped=no_tool(traced_or_tracebox_not_installed)")
                continue
        od, sf, streams = d / "out", d / "summary.txt", ""
        t0 = time.time()
        if not opts:
            rc = lc.run([a.app], env=env, timeout=600, out=d / "app.log")
        elif name in ("summary_stderr", "summary_default"):
            # the summary's stream is judged (help and docs: stderr, also the default): stdout and stderr kept apart
            rc = lc.run(
                [rocprofv3, *opts.split(), "-d", str(od), "-o", "run", "--", a.app],
                env=env,
                timeout=600,
                out=d / "stdout.log",
                err=d / "stderr.log",
            )
            so, se = lc.read(d / "stdout.log"), lc.read(d / "stderr.log")
            (d / "app.log").write_text(so + se)
            streams = f" summary_rows_stdout={summary_rows(so)} summary_rows_stderr={summary_rows(se)}"
        elif name == "summary_doc_name":
            # the how-to's own example: no -d/-o, run in an empty directory, "an output file named filename"
            od = d / "cwd"
            sf = od / "filename"
            od.mkdir(parents=True, exist_ok=True)
            rc = lc.run([rocprofv3, *opts.split(), "--", a.app], env=env, timeout=600, cwd=od, out=d / "app.log")
        else:
            rc = lc.run(
                [rocprofv3, *opts.split(), "-d", str(od), "-o", "run", "--", a.app],
                env=env,
                timeout=600,
                out=d / "app.log",
            )
        wall = lc.wall_since(t0)
        if traced is not None:
            lc.kill_group(traced.pid)
            traced.wait()
            lc.rm(ps)
        if lc.spm_mode(opts):
            lc.spm_after()
        size = sf.stat().st_size if sf.is_file() else "-"
        lc.log(f"feat {name} rc={rc} wall_s={wall} {lc.feat_summary(od, d / 'app.log')} summary_bytes={size}{streams}")
        lc.drop_big(od, 2 << 20)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
