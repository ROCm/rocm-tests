# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""rocprofv3 with a temporary-file directory the user cannot write (the current directory by default).

rocprofv3 buffers records in <tmp>/.rocprofv3/<ppid>-<pid>-<domain>.dat; <tmp> is the current directory unless
ROCPROF_TMPDIR is set (independent of -d). The same run of interaction_probe event_chain (2,400 kernels) with -d in a
writable directory:
  control               fresh writable current directory
  cwd_unwritable        current directory not writable (no .rocprofv3 yet), CSV
  tmp_unwritable        current directory writable, .rocprofv3 present but not writable (as left by a root run), CSV
  tmp_unwritable_rocpd  the same with rocpd output
  tmpdir_env            current directory not writable, ROCPROF_TMPDIR set to a writable directory (the workaround)
Each run must either finish with the control's records and exit 0, or be refused before the application runs with a
message that names the directory. rocprofv3 --doctor (when available) must report a filesystem problem in the read-only
.rocprofv3 directory and in the read-only directory with ROCPROF_OUTPUT_PATH set elsewhere, where runs abort. Needs a
non-root user (root ignores the permissions).
"""

from __future__ import annotations

import re

from tests.common.profiler.command import join, rocprofv3_argv
from tests.common.profiler.verdict import INFRA_ERROR, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext

GATE_VAR = "PROFILER_TEST_ATTACH_GATE"
RUNS_WITH_TMPDIR_DEFECT = {"cwd_unwritable", "tmp_unwritable", "tmp_unwritable_rocpd"}
TMPDIR_CHECKS = {"app_aborted_at_exit", "records_lost", "message_misleading"}


def run_result(rc: int, txt: str, files: list[str], kernels: int) -> dict:
    """The fields judge() reads, from one run's exit status, console and output files."""
    # rocprofv3 times the application and logs it after main() returns; the application's own buffered stdout is lost
    # when the process aborts
    ran = "CASE event_chain ok=" in txt or bool(
        re.search(r"\[rocprofv3\] '[^']*interaction_probe event_chain' ::", txt)
    )
    m = re.search(r"(mmap failed[^\n]*|Permission denied[^\n]*|filesystem_error[^\n]*)", txt)
    return dict(rc=rc, app_ran=ran, files=files, kernels=kernels, txt=txt, msg=m.group(1).strip()[:160] if m else "")


def judge(r: dict, ref: dict, tmpdir: str) -> list[tuple[str, str]]:
    if r["rc"] == 124:
        return [("hang", "no exit within 300 s")]
    if r["rc"] == 0 and (r["kernels"] is None or r["kernels"] == ref["kernels"]):
        return []
    if not r["app_ran"] and r["rc"] != 0 and tmpdir in r["txt"]:
        return []  # refused up front, naming the directory
    out = []
    if r["app_ran"] and r["rc"] != 0:
        how = f"signal {-r['rc']}" if r["rc"] < 0 else f"rc {r['rc']}"
        out.append(("app_aborted_at_exit", f"the application finished, then rocprofv3 ended it ({how})"))
    if r["kernels"] is not None and r["kernels"] != ref["kernels"]:
        out.append(("records_lost", f"{r['kernels']} of {ref['kernels']} kernel records"))
    if r["rc"] != 0 and tmpdir not in r["txt"]:
        out.append(("message_misleading", f"no message names {tmpdir}; last: {r['msg'] or '-'}"))
    return out


def doctor_failures(rc: int, txt: str) -> list[str] | None:
    """Failed filesystem checks of rocprofv3 --doctor, or None when --doctor is not available (or timed out)."""
    if rc == 124 or "filesystem." not in txt:
        return None
    return re.findall(r"\[ FAIL \]\s+(filesystem\.\S+)", txt)


def known_key(name: str, check: str) -> str | None:
    if name in RUNS_WITH_TMPDIR_DEFECT and check in TMPDIR_CHECKS:
        return "tmpdir_unwritable"
    if name.startswith("doctor_") and check == "doctor_misses_abort":
        return "doctor_tmpdir"
    return None


def run(ctx: CaseContext) -> Verdict:
    if int(ctx.facts()["euid"]) == 0:
        return Verdict(UNSUPPORTED, reason="needs a non-root user (root ignores directory permissions)")
    probe = ctx.binaries["interaction_probe"]
    work = ctx.path("work")
    ok_dir, ro_cwd, ro_tmp, alt = (
        f"{work}/{d}" for d in ("writable_cwd", "readonly_cwd", "cwd_with_readonly_tmp", "alt_tmp")
    )
    readonly = [ro_cwd, ro_tmp + "/.rocprofv3"]
    setup = ctx.sh(f"mkdir -p {join([ok_dir, *readonly, alt])} && chmod 555 {join(readonly)}")
    if not setup.ok:
        return Verdict(INFRA_ERROR, reason=f"cannot prepare the directories: {setup.stderr[-300:]}")

    def one(name: str, cwd: str, fmt: str = "csv", env_extra: dict | None = None) -> dict:
        out = f"{work}/out/{name}"
        argv = rocprofv3_argv(
            ctx.rocprofv3,
            ["--kernel-trace"],
            [probe, "event_chain"],
            output_dir=out,
            output_name="run",
            output_format=fmt,
        )
        ctx.sh(f"rm -rf {join([out])}")
        rr = ctx.run(
            argv,
            cwd=cwd,
            timeout=300,
            env=env_extra,
            unset=[GATE_VAR],
            scan=out,
            scan_opts={"kernel_names": fmt == "csv", "rocpd_tables": ["kernels"] if fmt == "rocpd" else []},
            label=name,
        )
        sc = rr.scan or {}
        files = sorted(f.rsplit("/", 1)[-1] for f in sc.get("files", []))
        if fmt == "csv":
            kernels = sum((sc.get("kernel_names") or {}).values())
        else:
            kernels = sum(v for t in (sc.get("rocpd") or {}).values() for v in t.values() if isinstance(v, int))
        r = run_result(rr.rc, rr.output, files, kernels)
        ctx.log(
            f"{name:22} rc={r['rc']} app_ran={int(r['app_ran'])} kernels={r['kernels']} files={','.join(files) or '-'} "
            f"msg={r['msg'] or '-'}"
        )
        return r

    def doctor(cwd: str, env_extra: dict | None = None) -> list[str] | None:
        rr = ctx.run([ctx.rocprofv3, "--doctor"], cwd=cwd, timeout=300, env=env_extra, no_core=False, label="doctor")
        return doctor_failures(rr.rc, rr.output)

    try:
        ref = one("control", ok_dir)
        if ref["rc"] != 0 or not ref["kernels"]:
            return Verdict(INFRA_ERROR, reason=f"control run failed (rc {ref['rc']}, {ref['kernels']} kernel records)")
        res = {
            "cwd_unwritable": (one("cwd_unwritable", ro_cwd), ro_cwd),
            "tmp_unwritable": (one("tmp_unwritable", ro_tmp), ro_tmp + "/.rocprofv3"),
            "tmp_unwritable_rocpd": (one("tmp_unwritable_rocpd", ro_tmp, "rocpd"), ro_tmp + "/.rocprofv3"),
            "tmpdir_env": (one("tmpdir_env", ro_cwd, env_extra={"ROCPROF_TMPDIR": alt}), alt),
        }
        doc = {
            "doctor_tmp_unwritable": (doctor(ro_tmp), res["tmp_unwritable"][0]),
            "doctor_cwd_unwritable_output_path": (
                doctor(ro_cwd, {"ROCPROF_OUTPUT_PATH": alt}),
                one("cwd_unwritable_output_path", ro_cwd, env_extra={"ROCPROF_OUTPUT_PATH": alt}),
            ),
        }
    finally:
        ctx.sh(f"chmod 755 {join([ro_cwd, ro_tmp + '/.rocprofv3'])}")
    findings, reported = [], []
    for name, (r, tmpdir) in res.items():
        for check, detail in judge(r, ref, tmpdir):
            findings.append(Finding(name, check, detail, known_key(name, check)))
    for name, (failed, r) in doc.items():
        if failed is None:
            reported.append(f"{name}: rocprofv3 --doctor not available; skipped")
            continue
        ctx.log(
            f"{name}: doctor filesystem failures: {','.join(failed) or 'none'}; the run there: rc={r['rc']} "
            f"kernels={r['kernels']}"
        )
        if not failed and r["rc"] != 0:
            findings.append(
                Finding(
                    name,
                    "doctor_misses_abort",
                    "rocprofv3 --doctor reports no filesystem problem, but "
                    f"every run from this directory aborts (rc {r['rc']})",
                    known_key(name, "doctor_misses_abort"),
                )
            )
    ev = {
        "control_kernels": ref["kernels"],
        "cases": len(res),
        "workaround_failed": int(res["tmpdir_env"][0]["rc"] != 0),
    }
    return marked(Verdict.from_findings(findings, reported=reported, evidence=ev), doc)


def marked(v: Verdict, doc: dict) -> Verdict:
    """The tmpdir checks always ran; the --doctor check only where --doctor was available."""
    v.mark_checked("tmpdir_unwritable")
    if any(failed is not None for failed, _ in doc.values()):
        return v.mark_checked("doctor_tmpdir")
    return v.mark_not_applicable("doctor_tmpdir", "rocprofv3 --doctor is not available")
