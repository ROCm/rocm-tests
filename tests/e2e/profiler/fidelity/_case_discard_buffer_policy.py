# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A rocprofiler-sdk tool with the DISCARD buffer policy.

libdiscard_client.so (loaded with ROCP_TOOL_LIBRARIES) records the kernel dispatches of 100,000 tiny kernels (opt_app
many 100000) into one buffer: a lossless control with 8 KiB, then discard with 8 KiB and with 1 MiB. The SDK reports
dropped records only through the buffer callback's drop count. Oracle: the application exits 0 and the client prints its
result line in every configuration; lossless delivers every dispatch; for discard, delivered + dropped = dispatched
(records may be dropped, but not silently). A discard run that aborts with the SDK's "buffer ... too small (size=0)"
error is the known defect (judged per run: the run that aborted must carry the message). The quoted error is the
abort's own line (a fatal F line, else the "too small" line), not the first error-level line: the SDK also logs
timestamp swaps at error level on some GPUs. The 1 MiB discard run killed by SIGSEGV without a result line is a second
known defect (``discard_large_buffer_segv``); any other signal, exit or configuration stays new.
"""

from __future__ import annotations

import re

from tests.common.profiler.verdict import Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import opt_app_ok

N = 100000
CONFIGS = (("lossless", 8192), ("discard", 8192), ("discard", 1048576))
KNOWN = "discard_buffer_abort"
SEGV_KEY = "discard_large_buffer_segv"


def known_key(tag: str, bad: str, rc, output: str) -> str | None:
    """The known defect of a failed configuration, only on its signature."""
    if tag.startswith("discard_") and bad == "aborted" and "too small (size=0)" in output:
        return KNOWN
    if tag == "discard_1048576" and bad == "aborted" and rc is not None and (rc == -11 or rc == 139):
        return SEGV_KEY
    return None


RESULT = re.compile(r"^DISCARD_CLIENT .*$", re.M)
GLOG_ERR = re.compile(r"^[EF]\d{4} .*$", re.M)


def parse(output: str) -> tuple[str, int | None, int | None, str]:
    """(result line, delivered, dropped, first glog E/F message)."""
    m = RESULT.search(output or "")
    line = m.group(0) if m else ""
    d = re.search(r" delivered=(\d+)", line)
    x = re.search(r" dropped=(\d+)", line)
    errs = GLOG_ERR.findall(output or "")
    e = next((x for x in errs if x.startswith("F")), None) or next((x for x in errs if "too small" in x), None)
    e = e or (errs[0] if errs else None)
    why = re.sub(r"^[EF][0-9: .]*[0-9]* ", "", e)[:90] if e else ""
    return line, int(d.group(1)) if d else None, int(x.group(1)) if x else None, why


def judge(policy: str, rc: int, line: str, delivered, dropped) -> str:
    if rc != 0 or not line:
        return "aborted"
    if policy == "lossless" and delivered != N:
        return f"lost_{N - (delivered or 0)}"
    if (delivered or 0) + (dropped or 0) != N:
        return f"unreported_loss_{N - (delivered or 0) - (dropped or 0)}"
    return ""


def run(ctx: CaseContext) -> Verdict:
    exe, lib = ctx.binaries["opt_app"], ctx.binaries["libdiscard_client.so"]
    findings, ev, outs = [], {}, {}
    for policy, size in CONFIGS:
        tag = f"{policy}_{size}"
        env = {"DISCARD_CLIENT_POLICY": policy, "DISCARD_CLIENT_BUFFER_BYTES": str(size), "ROCP_TOOL_LIBRARIES": lib}
        rr = ctx.run([exe, "many", str(N)], cwd=ctx.work, timeout=300, env=env, label=tag)
        v = opt_app_ok(ctx, rr.output, tag, ["many", str(N)])
        if v:
            return v
        outs[tag] = rr.output or ""
        line, d, x, why = parse(rr.output)
        ctx.log(f"{tag} rc={rr.rc} delivered={d} dropped={x}" + (f" first_error={why}" if why else ""))
        ev.update({f"{tag}_rc": rr.rc, f"{tag}_delivered": d, f"{tag}_dropped": x})
        bad = judge(policy, rr.rc, line, d, x)
        if bad:
            findings.append((tag, bad, why))
            if why and bad == "aborted":
                ev[f"{tag}_error"] = why
    out = [
        Finding(tag, bad, why or bad, known_key(tag, bad, ev.get(f"{tag}_rc"), outs[tag])) for tag, bad, why in findings
    ]
    return Verdict.from_findings(out, evidence=ev).mark_checked(KNOWN, SEGV_KEY)
