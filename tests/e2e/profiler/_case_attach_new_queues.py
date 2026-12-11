# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Live attach: kernels on queues that exist at attach time vs queues created after it.

attach_queues launches 50 counted kernels after its attach gate (attach-ready start, rocprofv3 --attach after GPU
start-up, detach from the live process after the kernels). Each config must record exactly 50 k_count kernels in the
attach session:
  null_prior_work      null stream, queue created before the attach (hipMemset)
  stream_before        stream created and used before the attach
  stream_after         stream created after the attach
  nonblocking_after    non-blocking stream created after the attach
  null_no_prior        no GPU work before the attach; the null stream's queue is created after it
  stream_after_1queue  stream_after with GPU_MAX_HW_QUEUES=1 (HIP reuses the existing queue; control)
  stream_after_sys     stream_after with --sys-trace (legacy queue path; control)
  null_no_prior_sys    null_no_prior with --sys-trace (control)
  stream_after_hip     stream_after with --kernel-trace --hip-runtime-trace (a context that needs the non-inline path)
  stream_after_qi0     stream_after with the application started with ROCPROFILER_QUEUE_INTERPOSITION=0 (control)
Also checked: attach and detach succeed, the application's own count is 50, exit 0. Every config but stream_after_qi0
removes ROCPROFILER_QUEUE_INTERPOSITION from the application's environment (framework images preset it, which would hide
the defect). Needs root or passwordless sudo (ptrace_scope=1).
"""

from __future__ import annotations

import re

from tests.common.profiler.priv import require_root_or_sudo
from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler._context import CaseContext

GATE_VAR = "PROFILER_TEST_ATTACH_GATE"
QI = "ROCPROFILER_QUEUE_INTERPOSITION"
CONFIGS = {
    "null_prior_work": ("null_prior_work", ["--kernel-trace"], {}),
    "stream_before": ("stream_before", ["--kernel-trace"], {}),
    "stream_after": ("stream_after", ["--kernel-trace"], {}),
    "nonblocking_after": ("nonblocking_after", ["--kernel-trace"], {}),
    "null_no_prior": ("null_no_prior", ["--kernel-trace"], {}),
    "stream_after_1queue": ("stream_after", ["--kernel-trace"], {"GPU_MAX_HW_QUEUES": "1"}),
    "stream_after_sys": ("stream_after", ["--sys-trace"], {}),
    "null_no_prior_sys": ("null_no_prior", ["--sys-trace"], {}),
    "stream_after_hip": ("stream_after", ["--kernel-trace", "--hip-runtime-trace"], {}),
    "stream_after_qi0": ("stream_after", ["--kernel-trace"], {QI: "0"}),
}
NEW_QUEUE_KT = {"stream_after", "nonblocking_after", "null_no_prior"}


def checks(r: dict) -> list[tuple[str, str]]:
    out = []
    if r["attach_status"] != 0:
        return [("attach_failed", f"status {r['attach_status']}: {r['attach_msg']}")]
    if r["detach_ok"] is False:
        out.append(("detach_failed", f"no successful detach from the live process ({r.get('detach_error')})"))
    if not re.search(r"^CASE \S+ ok=1 ", r["txt"], re.M) or r["rc"] != 0:
        out.append(("app_wrong", f"rc {r['rc']}; application count not 50"))
    n = r["kernels"].get("k_count", 0)
    if n != 50:
        out.append(
            (
                "records_missing",
                f"{n} of 50 k_count records in the attach session"
                + ("; the application wrote no output folder" if r.get("no_output_folder") else ""),
            )
        )
    return out


def known_key(name: str, check: str) -> str | None:
    return "attach_new_queue" if check == "records_missing" and name in NEW_QUEUE_KT else None


def run(ctx: CaseContext) -> Verdict:
    require_root_or_sudo(ctx.facts(), "rocprofv3 --attach under ptrace_scope=1")
    exe = ctx.binaries["attach_queues"]
    for variant in sorted({v for v, _, _ in CONFIGS.values()}):  # the program without any profiler or attach support
        rr = ctx.run(
            [exe, variant],
            cwd=ctx.work,
            timeout=120,
            unset=[GATE_VAR, "ROCP_TOOL_ATTACH"],
            no_core=False,
            stderr_after=True,
            label=f"reference_{variant}",
        )
        ctx.log(
            f"reference {variant:18} rc={rr.rc} " + (re.findall(r"^CASE .*$", rr.output, re.M) or ["no CASE line"])[-1]
        )
        if rr.rc != 0 or not re.search(r"^CASE \S+ ok=1 ", rr.output, re.M):
            return Verdict(INFRA_ERROR, reason=f"the program fails without a profiler ({variant}, rc {rr.rc})")
    preset = ctx.facts().get("profiler_env", {}).get(QI)
    ctx.log(
        f"{QI} in the node environment: {preset if preset is not None else 'unset'} (removed for every config but "
        "stream_after_qi0)"
    )
    findings = []
    for name, (variant, opts, extra) in CONFIGS.items():
        d = ctx.path(name)
        r = ctx.node.attach_session(
            {"cmd": [exe, variant], "dir": d, "opts": opts, "env_unset": [QI], "env_set": extra},
            timeout=300,
            stall=ctx.case.stall,
            label=name,
        )
        r["no_output_folder"] = r["attach_status"] == 0 and not r.get("rp_dirs")
        if r["attach_status"] is None and re.search(r"^sudo: ", r["txt"], re.M):
            return Verdict(
                INFRA_ERROR,
                reason=f"sudo failed during the run ({name}): " + re.search(r"^sudo: (.*)$", r["txt"], re.M).group(1),
            )
        found = checks(r)
        ctx.log(
            f"{name:20} attach={r['attach_status']} detach_ok={r['detach_ok']} rc={r['rc']} "
            f"k_count_records={r['kernels'].get('k_count', 0)} output_folder={int(not r['no_output_folder'])} "
            f"{QI}={extra.get(QI, 'unset')} " + (" ".join(c for c, _ in found) or "ok")
        )
        findings += [Finding(name, c, detail, known_key(name, c)) for c, detail in found]
        ctx.rm(d)
    return Verdict.from_findings(
        findings, evidence={"configs": len(CONFIGS), "queue_interposition_preset": preset}
    ).mark_checked("attach_new_queue")
