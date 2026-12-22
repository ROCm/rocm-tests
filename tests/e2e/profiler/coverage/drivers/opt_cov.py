# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""rocprofv3 options not reached by the feature and tools matrices, node side.

  opt_cov.py --rocm R --out O --gpu G --hw HW.json --bin BUILD_DIR [case names...]

Kernel naming, agent index, nested selected regions, Perfetto fill policy and shared memory, preload, SDK version
selection, thread-trace options, OMPT, rocDecode and rocJPEG tracing. Each case prints
``opt <name> rc=<exit> wall_s=<s> files=[name:rows ...] kernels=[name:count ...] agents=[...] note=[...]`` (plus
case-specific fields), or ``opt <name> skipped=risky(...)`` / ``skipped=unsupported(...)`` / ``missing_app=`` /
``missing_input=``. Thread-trace runs add ``att_files= att_nonempty= att_max_kb= att_at_max= att_full_msgs=``. Cases
that can hang or reset the GPUs (--att-no-intercept with every shader engine, consecutive kernel thread trace) run only
with PROFILER_TEST_ALLOW_RISKY=1 (their own risky case).
"""

from __future__ import annotations

import argparse
import collections
import os
from pathlib import Path
import re
import sqlite3
import time

import labcommon as lc

RISKY = {"att_no_intercept": "no_intercept_every_se_can_reset_the_node", "att_consecutive": "can_reset_the_node"}
NOTE = ("rror", "arning", "nvalid", "abort", "not supported", "PRELOAD_PROBE", "EXPECT")


def summ(d: Path, log_path: Path) -> str:
    files, kern, agents = [], collections.Counter(), collections.Counter()
    for f in sorted(d.rglob("*")) if d.is_dir() else []:
        if not f.is_file():
            continue
        if f.suffix == ".csv":
            rows = lc.csv_rows(f)
            files.append(f"{f.name.split('_', 1)[-1]}:{len(rows)}")
            if f.name.endswith("kernel_trace.csv"):
                for r in rows:
                    kern[(r.get("Kernel_Name") or "?")[:40]] += 1
                    agents[r.get("Agent_Id", "?")] += 1
        elif f.suffix == ".db":
            nz = []
            try:
                db = sqlite3.connect(f)
                for (t,) in db.execute("select name from sqlite_master where type='table'").fetchall():
                    n = db.execute(f'select count(*) from "{t}"').fetchone()[0]  # nosec B608 - table names of the db
                    if n and not t.startswith(("rocpd_info", "rocpd_metadata", "rocpd_string")):
                        nz.append(f"{t.split('_')[1] if t.count('_') > 1 else t}:{n}")
                db.close()
            except sqlite3.Error:
                nz.append("db_error")
            files.append(f"{f.name}:{{{' '.join(nz)}}}")
        else:
            files.append(f"{f.name}:{f.stat().st_size // 1024}KB")
    txt = lc.read(log_path)
    errs = [x for x in txt.splitlines() if any(k in x for k in NOTE)][:4]
    return (
        f"files=[{' '.join(files)[:700]}] kernels=[{' '.join(f'{k}:{v}' for k, v in kern.most_common(6))}] "
        f"agents=[{' '.join(f'{k}:{v}' for k, v in agents.items())}] note=[{' | '.join(e.strip()[:160] for e in errs)}]"
    )


def att_facts(d: Path, txt: str) -> str:
    """Thread-trace files of one run: count, non-empty ones, the largest size, how many share that exact size (per-SE
    files cut at the buffer's per-SE share are all the same size), and buffer-full messages in the run's output."""
    sizes = [f.stat().st_size for f in d.rglob("*.att") if f.is_file()] if d.is_dir() else []
    top = max(sizes, default=0)
    full = sum(1 for x in txt.splitlines() if re.search(r"(?i)buffer\W+(is\W+)?full|full\W+buffer", x))
    return (
        f" att_files={len(sizes)} att_nonempty={sum(1 for s in sizes if s > 0)} att_max_kb={top // 1024} "
        f"att_at_max={sum(1 for s in sizes if s == top) if top else 0} att_full_msgs={full}"
    )


class Cov:
    def __init__(self, a):
        self.a = a
        self.hw = lc.Hw(a.hw)
        self.out = Path(a.out)
        self.env = lc.base_env(a.rocm, a.gpu, llvm=True)
        self.v3 = f"{a.rocm}/bin/rocprofv3"

    def run(self, name: str, envs: str, opts: str, *app: str) -> None:
        if self.a.only and name not in self.a.only:
            return
        if name in RISKY and os.environ.get("PROFILER_TEST_ALLOW_RISKY") != "1":
            lc.log(f"opt {name} skipped=risky({RISKY[name]},set_ROCM_TEST_PROFILER_ALLOW_RISKY_to_run)")
            return
        u = self.hw.unsupported(opts)
        if u:
            lc.log(f"opt {name} skipped=unsupported({u})")
            return
        if not os.access(app[0], os.X_OK):
            lc.log(f"opt {name} missing_app={app[0]}")
            return
        for x in app:
            if x.endswith((".jpg", ".264")) and not os.access(x, os.R_OK):
                lc.log(f"opt {name} missing_input={x}")
                return
        d = lc.fresh_dir(self.out / name)
        opts = opts.replace("SUMMARY", f"{d}/summary.txt")
        t0 = time.time()
        rc = lc.run(
            [self.v3, *opts.split(), "-d", str(d / "out"), "-o", "run", "--", *app],
            env=lc.with_env(self.env, envs),
            timeout=300,
            cwd=d,
            out=d / "app.log",
        )
        wall = time.time() - t0
        txt = lc.read(d / "app.log")
        hf = re.search(r"^HIPFAIL step=(\S*)", txt, re.M)
        extra = ""
        if name.startswith("ompt"):
            # OMPT is documented as rocpd-only; a CSV/JSON-only run should get a run-time warning
            lines = [x for x in txt.splitlines() if re.search(r"ompt|openmp", x, re.I) and not x.startswith("EXPECT")]
            rx = r"rocpd|not supported|unsupported|ignored|only|no data|not written"
            extra = f" ompt_warning={sum(1 for x in lines if re.search(rx, x, re.I))}"
        if " --att " in f" {opts} ":
            extra += att_facts(d / "out", txt)
        if name.startswith("kt_bad_"):
            # an invalid kernel-name regex: did the application run to its end, did rocprofv3 name the regex, or abort
            other = [x for x in txt.splitlines() if not re.search(r"terminate called|what\(\)", x)]
            named = [x for x in other if re.search(r"warn|error|invalid|ignor", x, re.I)]
            extra = (
                f" app_done={lc.count_lines(txt, r'^DONE')} "
                f"names_regex={sum(1 for x in named if re.search(r'regex|regular expression', x, re.I))} "
                f"regex_exception={lc.count_lines(txt, r'terminate called|regex_error')}"
            )
        lc.log(
            f"opt {name} rc={rc} wall_s={wall:.1f} {summ(d / 'out', d / 'app.log')}"
            f"{' hipfail=' + hf.group(1) if hf else ''}{extra}"
        )
        lc.drop_big(d, 2 << 20)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rocm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--hw")
    ap.add_argument("--bin", required=True)
    ap.add_argument("only", nargs="*")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    c = Cov(a)
    r, b = a.rocm, a.bin
    sem = c.hw.se_all
    feat, opt, omp = f"{b}/feat_app", f"{b}/opt_app", f"{b}/omp_app"
    # kernel naming and summary units
    c.run("units", "", "--kernel-trace --stats --summary -u usec --summary-output-file SUMMARY -f csv", feat)
    c.run("mangled", "", "--kernel-trace -M -f csv", feat)
    c.run("truncate", "", "--kernel-trace -T -f csv", feat)
    c.run("trunc_pmc_regex", "", "--pmc SQ_WAVES -T --kernel-include-regex ^k_graph$ -f csv", feat)
    c.run("mangled_pmc_regex", "", "--pmc SQ_WAVES -M --kernel-include-regex ^_Z7k_graph -f csv", feat)
    # an invalid kernel-name regex with kernel trace alone: refused or ignored, not an abort
    c.run("kt_bad_include", "", "--kernel-trace --kernel-include-regex k_compute( -f csv", feat)
    c.run("kt_bad_exclude", "", "--kernel-trace --kernel-exclude-regex k_compute( -f csv", feat)
    # agent index with one GPU visible
    for x in ("absolute", "relative", "type-relative"):
        c.run(f"agent_{x}", "", f"--kernel-trace -A {x} -f csv", opt, "many", "10")
    # nested selected regions
    c.run("regions_norefcount", "", "--kernel-trace --selected-regions -f csv", opt, "nest")
    c.run("regions_refcount", "", "--kernel-trace --selected-regions --selected-regions-ref-count -f csv", opt, "nest")
    # Perfetto buffer policy and shared memory hint (40,000 kernels)
    pf = "--kernel-trace -f csv pftrace"
    c.run(
        "pf_discard",
        "",
        f"{pf} --perfetto-buffer-size 2048 --perfetto-buffer-fill-policy discard",
        opt,
        "many",
        "40000",
    )
    c.run(
        "pf_ring",
        "",
        f"{pf} --perfetto-buffer-size 2048 --perfetto-buffer-fill-policy ring_buffer",
        opt,
        "many",
        "40000",
    )
    c.run("pf_shmem_small", "", f"{pf} --perfetto-shmem-size-hint 4", opt, "many", "40000")
    c.run("pf_shmem_large", "", f"{pf} --perfetto-shmem-size-hint 65536", opt, "many", "40000")
    # preload and SDK library selection
    c.run("preload", "", f"--kernel-trace -f csv --preload {b}/libpreload_probe.so", opt, "many", "10")
    c.run("sdk_version_bad", "", "--kernel-trace -f csv --sdk-version 9.9.9", opt, "many", "10")
    c.run("sdk_soversion_bad", "", "--kernel-trace -f csv --sdk-soversion 99", opt, "many", "10")
    c.run("sdk_soversion_1", "", "--kernel-trace -f csv --sdk-soversion 1", opt, "many", "10")
    # thread trace options
    c.run("att_base", "", f"--att --att-shader-engine-mask {sem} --kernel-include-regex k_long", opt, "long")
    c.run("att_no_intercept", "", f"--att --att-no-intercept --att-shader-engine-mask {sem}", opt, "long")
    c.run(
        "att_res_hsa",
        "",
        f"--att --att-resource-mode hsa --att-shader-engine-mask {sem} --kernel-include-regex " "k_long",
        opt,
        "long",
    )
    c.run(
        "att_res_default",
        "",
        f"--att --att-resource-mode default --att-shader-engine-mask {sem} " "--kernel-include-regex k_long",
        opt,
        "long",
    )
    c.run(
        "att_buf_1mb",
        "",
        f"--att --att-buffer-size 1048576 --att-shader-engine-mask {sem} --kernel-include-regex " "k_long",
        opt,
        "long",
    )
    c.run(
        "att_consecutive",
        "",
        "--att --att-consecutive-kernels 4 --kernel-include-regex k_compute --kernel-trace " "-f csv",
        feat,
    )
    c.run("att_serialize", "", "--att --att-serialize-all --kernel-include-regex k_scratch --kernel-trace -f csv", feat)
    c.run("att_noserialize", "", "--att --kernel-include-regex k_scratch --kernel-trace -f csv", feat)
    # OMPT
    c.run("ompt_csv", "", "--ompt-trace -f csv", omp)
    c.run("ompt_rocpd", "", "--ompt-trace --kernel-trace", omp)
    c.run("ompt_kt_csv", "", "--ompt-trace --kernel-trace --memory-copy-trace -f csv", omp)
    # rocDecode and rocJPEG (sample programs and inputs shipped with the ROCm install)
    v = f"{r}/share/rocdecode/video/AMD_driving_virtual_20-H264.264"
    jpeg = os.environ.get("ROCM_TEST_PROFILER_JPEG") or f"{r}/share/rocjpeg/images/mug_420.jpg"
    dec, jd = f"{r}/share/rocdecode/bin/videodecoderaw", f"{r}/share/rocjpeg/bin/jpegdecode"
    c.run("rocdecode_csv", "", "--rocdecode-trace -f csv", dec, "-i", v)
    c.run("rocdecode_rocpd", "", "--rocdecode-trace", dec, "-i", v)
    c.run("rocjpeg_csv", "", "--rocjpeg-trace -f csv", jd, "-i", jpeg)
    c.run("rocjpeg_rocpd", "", "--rocjpeg-trace", jd, "-i", jpeg)
    c.run("rocjpeg_sys_rocpd", "", "--sys-trace", jd, "-i", jpeg)
    c.run("rocshmem_info", "", "--rocshmem-trace -f csv", f"{r}/bin/rocshmem_info")
    lc.log("opt_cov done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
