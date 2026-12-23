# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Is a running GPU program visible to the tools that list GPU processes?

gpu_visibility forks; the child starts THREADS idle threads, opens /dev/kfd and execs the program, which opens /dev/kfd
at once, computes on the GPU, checks every value and holds its GPU buffer for 8 s. While it holds, its
/sys/class/kfd/kfd/proc/<pid> entry and `amd-smi process` are read. THREADS=16 is the race case, THREADS=0 the control
(the pre-exec KFD process is gone before the program opens /dev/kfd). Since Linux 6.17 the old memory map of a process
exec'd with 5 or more threads is torn down shortly after exec, so the program's open can register a second KFD process.
Oracle, 3 pairs: the program computes correctly in every run and, while it holds the GPU, has its sysfs entry and is
listed by amd-smi. The control missing or failing means the check does not work here (INFRA_ERROR); amd-smi is judged
only when it lists the control. Not applicable below Linux 6.17, in a container without the host pid namespace, and on
kernels where the duplicate registration can crash the KFD release worker unless this case is named in
ROCM_TEST_PROFILER_ALLOW_RISKY.
"""

from __future__ import annotations

from tests.common.profiler.risky import ENV, risky_allowed
from tests.common.profiler.verdict import INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import drive, dup_registration_checked, no_result

RUNS = 3


def judge(res: dict, case_id: str = "") -> Verdict:  # noqa: C901 - the per-run checks in their order
    if res.get("skip"):
        return Verdict(UNSUPPORTED, reason=res["skip"])
    if res.get("skip_risky"):
        return Verdict(UNSUPPORTED, reason=f"{res['skip_risky']} (set {ENV}={case_id} to run it)")
    smi = bool(res.get("amd_smi"))
    ev: dict = {"kernel": res.get("kernel"), "amd_smi": "found" if smi else "not_found"}
    ms = mm = dups = 0
    smi_ctl_ok, bad = True, []
    for i, r in enumerate(res.get("runs", [])):
        run, c = i // 2 + 1, r.get("case")
        if not r.get("ready"):
            if c == "control":
                return Verdict(INFRA_ERROR, reason=f"run {run}: control program did not reach READY (rc {r.get('rc')})")
            bad.append(f"run{run}_no_READY_rc{r.get('rc')}")
            continue
        dups += int(r.get("dup") or 0)
        if r.get("rc") != 0 or str(r.get("wrong")) != "0":
            if c == "control":
                return Verdict(
                    INFRA_ERROR,
                    reason=f"run {run}: control program failed (rc {r.get('rc')}, wrong values " f"{r.get('wrong')})",
                )
            bad.append(f"run{run}_rc{r.get('rc')}_wrong_{r.get('wrong')}")
        if c == "control":
            if not r.get("sysfs"):
                return Verdict(
                    INFRA_ERROR,
                    reason=f"run {run}: control program has no sysfs entry (the check does not " "work here)",
                )
            if r.get("smi") is False:
                smi_ctl_ok = False
        else:
            ms += int(not r.get("sysfs"))
            mm += int(r.get("smi") is False)
    mmj = mm if smi_ctl_ok or not smi else "not_judged"
    ev.update(
        race_missing_from_sysfs=f"{ms}/{RUNS}",
        race_missing_from_amd_smi=f"{mmj}/{RUNS}",
        duplicate_name_lines=dups if res.get("klog") else "not_checked",
    )
    if bad:
        return Verdict.from_findings([Finding("race", "race_case_program_failed", ",".join(bad))], evidence=ev)
    if ms > 0 or (mmj != "not_judged" and mmj > 0):
        return Verdict.from_findings(
            [
                Finding(
                    "race",
                    "running_gpu_program_not_listed_by_sysfs_or_amd_smi",
                    f"missing from sysfs {ms}/{RUNS}, from amd-smi {mmj}/{RUNS}",
                    "kfd_duplicate_process_registration",
                )
            ],
            evidence=ev,
        )
    return Verdict(PASS, evidence=ev)


def run(ctx: CaseContext) -> Verdict:
    spec = {"bin": ctx.binaries["gpu_visibility"], "allow_risky": risky_allowed(ctx.case.id), "runs": RUNS, "hold_s": 8}
    res, tail = drive(ctx, "kfd_process_visibility.py", spec, timeout=900)
    if res is None:
        return no_result("kfd_process_visibility.py", tail)
    return dup_registration_checked(judge(res, ctx.case.id), res.get("kernel"))
