# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Fork-without-exec children that exit normally, under kernel trace, system trace and --pmc.

A shell command substitution (the pattern of launcher scripts) and a Python os.fork() child that returns through
sys.exit, each under rocprofv3 --kernel-trace, --sys-trace and --pmc SQ_WAVES with a 60 s deadline. Oracle: every
command ends within the deadline and prints its output. Kernel-log lines about a duplicate KFD process registration of
the command's own processes (Linux 6.17 and later: the child that becomes `cat` opens /dev/kfd just before exec while
its pre-exec process is still registered) are a known kernel-driver defect; such lines naming other processes (another
job on the node, or any process inside a container's pid namespace) are reported only. Where such a registration can
crash the KFD release worker (Linux 6.17+ without the crash fix) the shell step under --sys-trace runs only when this
case is named in ROCM_TEST_PROFILER_ALLOW_RISKY (otherwise reported as skipped).
"""

from __future__ import annotations

from tests.common.profiler.risky import ENV, risky_allowed
from tests.common.profiler.verdict import PASS, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler._counters import need_counters
from tests.e2e.profiler.perturbation._util import drive, dup_registration_checked, no_result


def judge(res: dict, case_id: str = "") -> Verdict:
    ev: dict = {"kernel": res.get("kernel")}
    reported, bad, dup, other = [], [], [], []
    if not res.get("klog"):
        ev["kfd_duplicate_registrations"] = "not_checked (kernel log not readable)"
    for key, st in (res.get("steps") or {}).items():
        if st.get("skipped"):
            ev[key] = "skipped_risky"
            reported.append(
                f"{key} skipped: this kernel may crash the KFD release worker after a duplicate process registration "
                f"(set {ENV}={case_id} to run it)"
            )
            continue
        ev[key] = f"rc{st.get('rc')}_{st.get('wall')}s"
        if (st.get("dup") or 0) > 0:
            dup.append(f"{key}:{st['dup']}")
        if (st.get("dup_other") or 0) > 0:
            other.append(f"{key}:{st['dup_other']}")
        if not (st.get("rc") == 0 and (st.get("output") or 0) >= 1):
            how = "hung" if (st.get("wall") or 0) >= 60 else f"rc{st.get('rc')}"
            bad.append(
                Finding(
                    key, how, f"{key}: rc {st.get('rc')} after {st.get('wall')} s, output lines " f"{st.get('output')}"
                )
            )
    if dup:
        ev["kfd_duplicate_registration"] = ",".join(dup)
    if other:
        ev["kfd_duplicate_registration_other_processes"] = ",".join(other)
        where = "a container pid namespace: no line can be attributed" if res.get("child_pidns") else "another job"
        reported.append(f"kernel-log duplicate KFD process registrations not of this test ({where}): {','.join(other)}")
    if bad:
        return Verdict.from_findings(bad, reported=reported, evidence=ev)
    if dup:
        return Verdict.from_findings(
            [
                Finding(
                    "kernel_log",
                    "kfd_duplicate_process_registration",
                    ",".join(dup),
                    "kfd_duplicate_process_registration",
                )
            ],
            reported=reported,
            evidence=ev,
        )
    return Verdict(PASS, reported=reported, evidence=ev)


def run(ctx: CaseContext) -> Verdict:
    v = need_counters(ctx, "SQ_WAVES")
    if v:
        return v
    spec = {"allow_risky": risky_allowed(ctx.case.id), "python": ctx.node.python}
    res, tail = drive(ctx, "fork_child_exit.py", spec, timeout=900)
    if res is None:
        return no_result("fork_child_exit.py", tail)
    return dup_registration_checked(judge(res, ctx.case.id), res.get("kernel"))
