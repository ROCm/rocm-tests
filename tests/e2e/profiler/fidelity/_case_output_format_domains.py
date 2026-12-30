# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The same records in every output format.

feat_app under --kernel-trace --memory-copy-trace with -f csv, json, pftrace, otf2 and rocpd; then host-trap PC
sampling (1 ms) with csv and rocpd where the GPU supports it. Oracle: every run exits 0; the CSV run holds every k_*
kernel feat_app launched (the EXPECT line of an unprofiled run); kernel and copy counts in json and rocpd equal the CSV
run's; the Perfetto run writes a non-empty .pftrace file (a missing or empty file is a mismatch) whose kernel slices
equal the CSV k_* kernels (counted with the trace processor the area provisions; without one the case is INCONCLUSIVE,
never PASS); OTF2 files are written; PC samples are in rocpd whenever CSV has them; no output file is unreadable. The
PC-sampling runs must exit 0 too (a crash is a failure, also when it left no samples). INCONCLUSIVE when the CSV run
exits 0 and has no PC samples (the PC-sample domain is then not checked).
"""

from __future__ import annotations

import re

from tests.common.profiler.hw_profile import supports
from tests.common.profiler.verdict import INCONCLUSIVE, INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import (
    by_pid,
    kernel_totals,
    oom_rejudge,
    read_problem,
    records,
    run_exit,
    with_problems,
)

FORMATS = ("csv", "json", "pftrace", "otf2", "rocpd")
TRACE = ["--kernel-trace", "--memory-copy-trace"]
PCS = [
    "--pc-sampling-beta-enabled",
    "--pc-sampling-unit",
    "time",
    "--pc-sampling-method",
    "host_trap",
    "--pc-sampling-interval",
    "1000",
]


def expected_kernels(output: str) -> int:
    """Sum of the k_*=N counts of feat_app's EXPECT line."""
    m = re.search(r"^EXPECT.*$", output or "", re.M)
    return sum(int(n) for n in re.findall(r"\bk_[a-z]+=(\d+)", m.group(0))) if m else 0


def _get(rec: dict, fmt: str, key: str):
    """rec[fmt][key] (0 when the format has no such count), None when the format wrote nothing readable."""
    return rec[fmt].get(key, 0) if fmt in rec else None


def judge(rc: dict, rec: dict, k_csv_named: int, kexp: int) -> tuple[list[str], dict]:
    """Mismatches of the trace runs, and the evidence."""
    bad = [f"{f}:rc={rc[f]}" for f in FORMATS if rc[f] != 0]
    kcsv, ccsv = _get(rec["csv"], "csv", "kernel"), _get(rec["csv"], "csv", "copy")
    if k_csv_named != kexp:
        bad.append(f"csv:k_kernels={k_csv_named}/{kexp}")
    for f in ("json", "rocpd"):
        k, c = _get(rec[f], f, "kernel"), _get(rec[f], f, "copy")
        if k != kcsv or c != ccsv:
            bad.append(f"{f}:kernel={k}/{kcsv},copy={c}/{ccsv}")
    pf = rec["pftrace"].get("pftrace")
    pk = pf.get("kernel") if pf else None
    if not pf:  # a format that writes nothing is a mismatch, with or without a trace processor
        pft = "no_file"
        bad.append("pftrace:no_file")
    elif not pf.get("bytes"):
        pft = "empty_file"
        bad.append("pftrace:empty_file")
    elif pk is None:
        pft = "not_counted(no_trace_processor)"
    elif pk == k_csv_named:
        pft = "ok"
    else:
        pft = f"{pk}/{k_csv_named}"
        bad.append(f"pftrace:k_kernels={pk}/{k_csv_named}")
    of = rec["otf2"].get("otf2", {}).get("files", 0)
    if not of:
        bad.append("otf2:no_files")
    return bad, {"kernels_csv": kcsv, "copies_csv": ccsv, "pftrace": pft, "otf2_files": of}


def judge_pcs(ps_csv, ps_db) -> tuple[str, list[str]]:
    """(state, mismatches) of the PC-sample domain: no_samples_in_csv, ok, missing_in_rocpd(...)."""
    if not ps_csv:
        return "no_samples_in_csv", []
    if ps_db:
        return "ok", []
    return f"missing_in_rocpd({ps_db}/{ps_csv})", [f"pc_samples_rocpd={ps_db}/{ps_csv}"]


def run(ctx: CaseContext) -> Verdict:
    app = [ctx.binaries["feat_app"]]
    ref = ctx.run(app, cwd=ctx.work, timeout=300, label="none")
    kexp = expected_kernels(ref.output)
    if ref.rc != 0 or kexp <= 0:
        return oom_rejudge(
            ctx, Verdict(INFRA_ERROR, reason=f"feat_app fails without a profiler (rc {ref.rc})"), [ref.output]
        )
    rc, rec, problems = {}, {}, []
    for f in FORMATS:
        d = ctx.path(f)
        rr = ctx.run(
            [ctx.rocprofv3, *TRACE, "-f", f, "-d", d, "-o", "run", "--", *app], cwd=ctx.work, timeout=300, label=f
        )
        rc[f], rec[f] = rr.rc, records(ctx, d, "k_%")
        problems.append(read_problem(f, rec[f]))
        ctx.log(f"format={f} rc={rr.rc} {rec[f]}")
    per, unread = by_pid(ctx, ctx.path("csv"), "k_")
    problems.append(read_problem("csv", {"unreadable": unread}))
    kk = kernel_totals(per).get("k_", 0)
    bad, ev = judge(rc, rec, kk, kexp)
    ctx.rm(*(ctx.path(f) for f in FORMATS))
    if supports("pcs_host_trap", ctx.hw()):
        ps = {}
        for f in ("csv", "rocpd"):
            d = ctx.path(f"pcs_{f}")
            pr = ctx.run(
                [ctx.rocprofv3, *PCS, "-f", f, "-d", d, "-o", "run", "--", *app],
                cwd=ctx.work,
                timeout=300,
                label=f"pcs_{f}",
            )
            problems.append(run_exit(pr, f"pcs_{f}"))
            r = records(ctx, d)
            problems.append(read_problem(f"pcs_{f}", r))
            ps[f] = r.get(f, {}).get("pc_sample", 0)
            ctx.log(f"pc_sampling format={f} {r}")
            ctx.rm(d)
        pcs, pbad = judge_pcs(ps["csv"], ps["rocpd"])
        bad += pbad
        ev.update(pc_samples_csv=ps["csv"], pc_samples_rocpd=ps["rocpd"])
    else:
        pcs = "not_supported"
        ev.update(pc_samples_csv="NA", pc_samples_rocpd="NA")
        ctx.log(f"pc_sampling: not supported on {ctx.hw().get('gfx')}; PC-sample domain not checked")
    if bad:
        v = Verdict.from_findings([Finding("", "mismatch", b) for b in bad], evidence=ev)
    elif pcs == "no_samples_in_csv":
        v = Verdict(INCONCLUSIVE, reason="PC-sample domain not checked: no samples in the CSV run", evidence=ev)
    elif ev["pftrace"].startswith("not_counted"):  # the Perfetto file exists, but nothing could read it
        v = Verdict(INCONCLUSIVE, reason="Perfetto kernels not counted: no trace processor on the node", evidence=ev)
    else:
        v = Verdict.from_findings([], evidence=ev)
    return oom_rejudge(ctx, with_problems(v, problems), [ref.output])
