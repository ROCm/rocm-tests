# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""rocprofv3 --attach while another thread of the target reads the environment.

The injected attach call runs setenv() on the target's attach thread; glibc documents setenv as not allowed in a
multi-threaded program, and up to glibc 2.40 a getenv() in another thread can read the freed environment array, so the
target dies with SIGSEGV during the attach. glibc 2.41 keeps old environment arrays, so the crash is expected only on
glibc <= 2.40 and a crash on newer glibc is a new finding. Only a SIGSEGV (exit 139 / -11) of the target during a
getenv_attach run is the known crash; a SIGABRT or SIGBUS there, or any crash in a control, is new.
attach_getenv_target starts its GPU runtime, starts the getenv thread (or none), waits at the attach gate (rocprofv3
--attach PID --kernel-trace), launches 10 counted kernels, waits for the detach. Runs (a fresh target each, every run
limited to 120 s; a normal run takes 3-6 s):
  getenv_attach     getenv thread + attach (ROCM_TEST_PROFILER_REPEATS times, default 5)   defect trigger
  none_attach       no second thread + attach (3 times)                                    control
  getenv_no_attach  getenv thread, attach-ready, nobody attaches (2 times)                 control (else INFRA_ERROR)
Checks per attach: the target survives, rocprofv3 reports success for attach and detach, the 10 kernels ran and the
session holds their 10 records. Target and attacher run as root (sudo -n) unless the node user is root.
"""

from __future__ import annotations

import re

from tests.common.profiler.command import join
from tests.common.profiler.priv import require_root_or_sudo, sudo_prefix
from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext

GATE_VAR = "PROFILER_TEST_ATTACH_GATE"
CRASH_RC = {139, -11, 134, -6, 135, -7}
SEGV_RC = {139, -11}
ATTACH_FILES = "/tmp/rocprofv3_attach_{pid}.{suffix}"  # nosec B108 - rocprofv3's fixed attach-state file names


def result_line(txt: str) -> tuple[bool, str]:
    m = re.search(r"^RESULT ok=(\d)(.*)$", txt, re.M)
    return (m.group(1) == "1", m.group(0)) if m else (False, "no RESULT line")


def attach_checks(r: dict) -> list[tuple[str, str]]:
    ok, line = result_line(r["txt"])
    found = []
    if r["rc"] in CRASH_RC:
        sig = re.search(r"killed by signal (\d+)", r.get("attacher_txt", ""))
        found.append(
            (
                "target_crashed_during_attach" if r["attach_status"] != 0 else "target_crashed",
                f"rc {r['rc']}" + (f", attacher: killed by signal {sig.group(1)}" if sig else ""),
            )
        )
    elif r["rc"] == 124:
        found.append(("hang", "target did not exit within 120 s"))
    else:
        if r["attach_status"] != 0:
            found.append(("attach_failed", f"status {r['attach_status']}: {r['attach_msg']}"))
        elif r["detach_ok"] is False:
            found.append(("detach_failed", "rocprofv3 reported no detach success"))
        if not ok:
            found.append(("result_wrong", line))
        n = r["kernels"].get("k_count", 0)
        if r["attach_status"] == 0 and n != 10:
            found.append(("records_wrong", f"{n} of 10 kernel records"))
    return found


def known_key(glibc: tuple[int, int], name: str, check: str, rc: int) -> str | None:
    """The crash during the attach is the known defect only as SIGSEGV (rc 139 / -11) with glibc <= 2.40; SIGABRT or
    SIGBUS during the attach is another defect."""
    if glibc <= (2, 40) and (name, check) == ("getenv_attach", "target_crashed_during_attach") and rc in SEGV_RC:
        return "attach_getenv_crash"
    return None


def run(ctx: CaseContext) -> Verdict:
    require_root_or_sudo(ctx.facts(), "rocprofv3 --attach under ptrace_scope=1")
    glibc = tuple(ctx.facts().get("glibc", [0, 0]))
    ctx.log(
        f"glibc {glibc[0]}.{glibc[1]}: "
        + (
            "the getenv_attach crash is the known defect"
            if glibc <= (2, 40)
            else "no crash expected (glibc >= 2.41 keeps old environment arrays); a crash is new"
        )
    )
    exe = ctx.binaries["attach_getenv_target"]
    for i in range(2):
        d = ctx.path(f"getenv_no_attach_{i}")
        rr = ctx.run(
            [exe, "getenv"],
            cwd=d,
            timeout=120,
            make_cwd=True,
            env={"ROCP_TOOL_ATTACH": "1"},
            unset=[GATE_VAR],
            stderr_after=True,
            label=f"getenv_no_attach_{i}",
        )
        ok, line = result_line(rr.output)
        ctx.log(f"getenv_no_attach {i} rc={rr.rc} {line}")
        if rr.rc != 0 or not ok:
            return Verdict(INFRA_ERROR, reason=f"the target fails without an attach (rc {rr.rc})")
    n = repeats(5)
    runs = {"getenv_attach": n, "none_attach": 3}
    tally: dict = {}
    for name, mode, i in [("getenv_attach", "getenv", i) for i in range(n)] + [
        ("none_attach", "none", i) for i in range(3)
    ]:
        d = ctx.path(f"{name}_{i}")
        r = ctx.node.attach_session(
            {"cmd": [exe, mode], "dir": d, "opts": ["--kernel-trace"], "no_core": True},
            timeout=120,
            stall=ctx.case.stall,
            label=f"{name}_{i}",
        )
        if r["attach_status"] is None and re.search(r"^sudo: ", r["txt"], re.M):
            return Verdict(
                INFRA_ERROR,
                reason=f"sudo failed during the run ({name}_{i}): "
                + re.search(r"^sudo: (.*)$", r["txt"], re.M).group(1),
            )
        found = attach_checks(r)
        m = re.search(r"^GATE pid=(\d+)", r["txt"], re.M)
        if m:  # attach files of this target (root-owned; a crashed target leaves its .pkl, every target its .session)
            files = [ATTACH_FILES.format(pid=m.group(1), suffix=s) for s in ("pkl", "session")]
            ctx.sh(join([*sudo_prefix(ctx.facts()), "rm", "-f", *files]))
        ctx.rm(f"{d}/rp")
        ctx.log(
            f"{name:14} {i} rc={r['rc']} attach_status={r['attach_status']} attach_s={r['attach_s']} "
            f"detach_ok={r['detach_ok']} records={r['kernels'].get('k_count', 0)} wall={r.get('wall', 0):.1f}s "
            + (" ".join(c for c, _ in found) or "ok")
        )
        for check, detail in found:
            tally.setdefault((name, check, known_key(glibc, name, check, r["rc"])), []).append(detail)
    findings = [
        Finding(name, check, f"in {len(ds)} of {runs[name]} runs; first: {ds[0]}", key)
        for (name, check, key), ds in sorted(tally.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] or ""))
    ]
    v = Verdict.from_findings(
        findings,
        evidence={"attaches": n + 3, "glibc": f"{glibc[0]}.{glibc[1]}", "crash_expected": int(glibc <= (2, 40))},
    )
    if glibc <= (2, 40):
        return v.mark_checked("attach_getenv_crash")
    return v.mark_not_applicable("attach_getenv_crash", f"glibc {glibc[0]}.{glibc[1]} keeps old environment arrays")
