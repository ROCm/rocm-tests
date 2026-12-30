# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A fork child that ends normally must not take its parent's rocprofv3 records with it.

fork_child_exit registers 4,096 kernels before main (HIP compiler API records, as a large GPU library makes at import),
forks a child that does no GPU work, launches LAUNCHES kernels with <<<>>> (two more HIP compiler API calls each), ends
the child and checks its own results. rocprofv3 names each domain's temporary buffer file after the process that
created it; a child that inherits the parent's HIP buffer object and finalizes can delete the parent's file, so the
parent aborts at exit. Profiling a child that continues after fork() without exec() is documented as unsupported; the
process that must keep its trace is the parent (the profiled, supported process), so only the parent's outcome is
judged and the child's own output is reported.
Runs (one each, every run limited to 240 s, a normal run takes 3-15 s):
  none                 no profiler (control: the program must pass, else INFRA_ERROR)
  compiler_csv_exit    --hip-compiler-trace, CSV, child returns from main          (defect trigger)
  compiler_csv_term    --hip-compiler-trace, CSV, parent stops the child with SIGTERM
  compiler_rocpd_exit  --hip-compiler-trace, rocpd
  sys_csv_exit         --sys-trace, CSV
  compiler_csv__exit   control: child calls _exit(0) (no finalization in the child)
  compiler_csv_exec    control: child execs /bin/true
  compiler_csv_few     control: 20,000 launches (about 44,000 calls, below the buffer size)
  kernel_csv_exit      control: --kernel-trace only (no HIP API domain)
Checks per profiled run: exit 0 without the abort signature, the program's own result line, the parent's HIP API rows
(CSV) or regions (rocpd) at least 4,096 + 2 x launches. The parent's abort and lost records are the known defect only in
the four trigger runs and only with the ring_buffer mmap abort line; in a control, or with another abort, they are new.
A run killed by SIGSEGV is the known signal-pool crash only when its output names rocprofiler-sdk's signal pool release
(the failure handler's PC line or a stack frame); then its missing result and records are that crash. A run that does
not end within 240 s has the thread stacks of
its processes recorded before it is killed: the hang is the known fork-handler deadlock only when the fork child's stack
is inside rocprofiler-sdk's fork handler; any other stack, or none (no gdb, ptrace refused), keeps it new, with the
reason.
"""

from __future__ import annotations

import re

from tests.common.profiler.command import rocprofv3_argv
from tests.common.profiler.node_helper import stacks
from tests.common.profiler.readers import subdir_of
from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler._constants import SIGNAL_POOL_RELEASE
from tests.e2e.profiler._context import CaseContext

NK, LAUNCHES, FEW = 4096, 40000, 20000
ABORT = re.compile(r"ring_buffer\.cpp:\d+\] mmap failed|munmap failed")
# name: (rocprofv3 options or None, child mode, launches)
RUNS = {
    "none": (None, "exit", LAUNCHES),
    "compiler_csv_exit": (["--hip-compiler-trace", "--output-format", "csv"], "exit", LAUNCHES),
    "compiler_csv_term": (["--hip-compiler-trace", "--output-format", "csv"], "sigterm", LAUNCHES),
    "compiler_rocpd_exit": (["--hip-compiler-trace", "--output-format", "rocpd"], "exit", LAUNCHES),
    "sys_csv_exit": (["--sys-trace", "--output-format", "csv"], "exit", LAUNCHES),
    "compiler_csv__exit": (["--hip-compiler-trace", "--output-format", "csv"], "_exit", LAUNCHES),
    "compiler_csv_exec": (["--hip-compiler-trace", "--output-format", "csv"], "exec", LAUNCHES),
    "compiler_csv_few": (["--hip-compiler-trace", "--output-format", "csv"], "exit", FEW),
    "kernel_csv_exit": (["--kernel-trace", "--output-format", "csv"], "exit", LAUNCHES),
}
# HIP compiler API tracing with a child that ends normally (the known defect's configuration); the rest are controls
TRIGGERS = frozenset({"compiler_csv_exit", "compiler_csv_term", "compiler_rocpd_exit", "sys_csv_exit"})
KNOWN_CHECKS = frozenset({"parent_aborted", "parent_records_lost"})
# profiling a fork-without-exec child is documented as unsupported
REPORT_ONLY = {"child_repeats_parent_records"}
# the known defects this case can report (the signal-pool crash in any run, by its crash line)
KNOWN_KEYS = ("fork_child_buffer", "fork_handler_deadlock", "signal_pool_release_crash")


def pid_records(scan: dict | None, csv_fmt: bool) -> dict[str, int | None]:
    """Records per process folder (rp/<pid>/): HIP API CSV lines, or rocpd regions (-1: a database is unreadable)."""
    sc = scan or {}
    out: dict[str, int | None] = {p: None for p in sc.get("subdirs", []) if p.isdigit()}
    if csv_fmt:
        for rel, n in (sc.get("csv_lines") or {}).items():
            if rel.count("/") == 1 and rel.endswith("/run_hip_api_trace.csv") and subdir_of(rel) in out:
                out[subdir_of(rel)] = n
    else:
        for rel, t in (sc.get("rocpd") or {}).items():
            pid = subdir_of(rel)
            if rel.count("/") != 1 or pid not in out:
                continue
            v = t.get("regions")
            out[pid] = -1 if not isinstance(v, int) or out[pid] == -1 else (out[pid] or 0) + v
    return out


def result(name: str, rc: int, txt: str, scan: dict | None, stack_records=()) -> dict:
    opts, _child, launches = RUNS[name]
    m = re.search(r"^PARENT .*ok=(\d)", txt, re.M)
    r = dict(
        rc=rc,
        stacks=list(stack_records),
        abort=bool(ABORT.search(txt)),
        pool_crash=SIGNAL_POOL_RELEASE.matches(rc, txt),
        ok=bool(m) and m.group(1) == "1",
        parent=None,
        child=None,
        expected=NK + 2 * launches,
    )
    if opts is None or "--kernel-trace" in opts:
        return r
    recs = pid_records(scan, "csv" in opts)
    pids = sorted(recs, key=int)
    pp = re.search(r"^PARENT .*parent_pid=(\d+)", txt, re.M)
    if pp:
        # the parent by its printed pid only (pids can wrap; a missing parent folder must not make a child's folder
        # count as the parent's)
        r["parent"] = recs.get(pp.group(1))
        kids = [p for p in pids if p != pp.group(1)]
        r["child"] = recs[kids[0]] if kids else None
    elif pids:
        r["parent"] = recs[pids[0]]
        r["child"] = recs[pids[1]] if len(pids) > 1 else None
    return r


def checks(name: str, r: dict) -> list[tuple[str, str]]:
    opts = RUNS[name][0]
    if r["rc"] == 124:
        return [("hang", f"no exit within 240 s ({stacks.summary(r.get('stacks'))})")]
    out = []
    if r["abort"]:
        out.append(("parent_aborted", f"rc {r['rc']}, ring_buffer mmap abort at exit"))
    elif r["rc"] in (134, -6):
        out.append(("parent_aborted", f"rc {r['rc']}, aborted without the ring_buffer mmap abort line"))
    elif r["rc"] != 0 or not r["ok"]:
        out.append(("program_failed", f"rc {r['rc']}, result line ok={r['ok']}"))
    if opts is not None and "--kernel-trace" not in opts:
        if r["parent"] is None or r["parent"] < r["expected"]:
            out.append(("parent_records_lost", f"parent {r['parent']} of {r['expected']} HIP API records"))
        if r["child"]:
            out.append(("child_repeats_parent_records", f"child (no HIP calls) wrote {r['child']} records"))
    return out


def known_key(name: str, check: str, r: dict) -> str | None:
    """The known defect a check matches: a hang only when a fork child's recorded stack is in the SDK fork handler; the
    parent's abort and lost records only in a trigger run whose console has the ring_buffer mmap abort line (a control
    that fails, or an abort with another message, is new); a SIGSEGV naming the signal pool's release, and the result
    and records it cost, the signal-pool crash in any run."""
    if r.get("pool_crash") and check in ("program_failed", "parent_records_lost"):
        return SIGNAL_POOL_RELEASE.key
    if check == "hang":
        return "fork_handler_deadlock" if stacks.fork_handler(r.get("stacks")) else None
    if name in TRIGGERS and check in KNOWN_CHECKS and r["abort"]:
        return "fork_child_buffer"
    return None


def run(ctx: CaseContext) -> Verdict:
    exe = ctx.binaries["fork_child_exit"]
    findings, reported = [], []
    triggers_judged = 0
    for name, (opts, child, launches) in RUNS.items():
        d = ctx.path(name)
        rp = f"{d}/rp"
        argv = [exe, child, str(launches)]
        if opts is not None:
            argv = rocprofv3_argv(ctx.rocprofv3, opts, argv, output_dir=f"{rp}/%pid%", output_name="run")
        rr = ctx.run(
            argv,
            cwd=d,
            timeout=240,
            make_cwd=True,
            label=name,
            scan=rp if opts is not None else None,
            scan_opts={"kernel_names": False, "csv_lines": ["run_hip_api_trace.csv"], "rocpd_tables": ["regions"]},
            rm=[rp, f"{d}/.rocprofv3"],
            stacks_on_timeout=True,
        )
        r = result(name, rr.rc, rr.output, rr.scan, rr.stacks)
        found = checks(name, r)
        ctx.log(
            f"{name:20} rc={r['rc']} wall={rr.duration}s abort={int(r['abort'])} result_ok={int(bool(r['ok']))} "
            f"parent_records={r['parent']} child_records={r['child']} expected={r['expected']} "
            + (" ".join(c for c, _ in found) or "ok")
        )
        for x in r["stacks"]:
            ctx.log(
                f"{name:20} stack pid={x['pid']} child={int(bool(x['child']))} fork_handler={int(x['fork_handler'])} "
                f"file={x['file']}" + (f" ({stacks.NOT_CAPTURED}: {x['note']})" if x["note"] else "")
            )
        if name == "none":
            if found:
                return Verdict(INFRA_ERROR, reason=f"the program fails without a profiler (rc {r['rc']})")
            continue
        triggers_judged += name in TRIGGERS and r["rc"] != 124
        for check, detail in found:
            if check in REPORT_ONLY:
                reported.append(
                    f"{name}:{check}: {detail} (profiling a fork-without-exec child is documented as "
                    "unsupported; not judged)"
                )
                continue
            findings.append(Finding(name, check, detail, known_key(name, check, r)))
    v = Verdict.from_findings(findings, reported=reported, evidence={"runs": len(RUNS), "launches": LAUNCHES})
    v.mark_checked("fork_handler_deadlock", SIGNAL_POOL_RELEASE.key)
    return v.mark_checked("fork_child_buffer") if triggers_judged else v
