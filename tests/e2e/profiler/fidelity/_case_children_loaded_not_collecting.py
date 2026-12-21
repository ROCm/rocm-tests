# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Children of a parent that has the profiler loaded but not collecting.

An attach-ready parent (ROCP_TOOL_ATTACH=1) runs mp_children exec, and a PyTorch parent (rocprofiler-sdk loaded through
Kineto) starts 4 spawn children, when the area's PyTorch rule accepts the PyTorch environment (``_torch_env``, on the
provisioned interpreter or else the node's python3: a ROCm PyTorch of the profiler's HIP; otherwise the PyTorch half is
left out and the reason logged). Oracle: the children's exit codes and kernel counts are the same as with
ROCPROFILER_REGISTER_ENABLED=0 (the SDK not loaded), and both parents exit 0. The ROCPROFILER_REGISTER_ENABLED=0
controls must work (else INFRA_ERROR).
"""

from __future__ import annotations

import collections
import re

from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._torch import torch_preconditions
from tests.e2e.profiler.fidelity._util import DRIVERS

SIG = re.compile(r"^(CHILD pid=\d+ kernels=\d+|PARENT reaped pid=\d+ status=-?\d+)", re.M)
MP10 = re.compile(r"^MP10.*$", re.M)


def signature(output: str) -> str:
    """Child and reap lines without pids, counted (the script's `sed | sort | uniq -c`)."""
    lines = sorted(re.sub(r"pid=\d+ ", "", m) for m in SIG.findall(output or ""))
    return ";".join(f"{n} {line}" for line, n in sorted(collections.Counter(lines).items()))


def mp10_line(output: str) -> str:
    return "\n".join(MP10.findall(output or ""))


def judge(r1: int, r2: int, a: str, b: str, tor: str) -> tuple[str | None, list[str]]:
    """(INFRA_ERROR reason or None, failures)."""
    if r2 != 0 or not b:
        return "the ROCPROFILER_REGISTER_ENABLED=0 control failed", []
    if tor.startswith("not_judged"):
        return "the PyTorch ROCPROFILER_REGISTER_ENABLED=0 control failed", []
    bad = []
    if a != b:
        bad.append(f"cpp children differ: attach-ready [{a}] vs SDK off [{b}]")
    if tor == "differ":
        bad.append("pytorch children differ")
    if r1 != 0:
        bad.append(f"attach-ready parent rc {r1}")
    return None, bad


def run(ctx: CaseContext) -> Verdict:
    exe = ctx.binaries["mp_children"]
    ready = ctx.run([exe, "exec"], cwd=ctx.work, timeout=120, env={"ROCP_TOOL_ATTACH": "1"}, label="ready")
    off = ctx.run([exe, "exec"], cwd=ctx.work, timeout=120, env={"ROCPROFILER_REGISTER_ENABLED": "0"}, label="off")
    a, b = signature(ready.output), signature(off.output)
    ctx.log(f"attach-ready parent: rc={ready.rc} [{a}]")
    ctx.log(f"SDK off: rc={off.rc} [{b}]")
    ev = {"cpp_attach_ready_rc": ready.rc, "cpp_sdk_off_rc": off.rc, "cpp_same": "yes" if a == b else "no"}
    tor = "not_run"
    py = ctx.torch_python = ctx.torch_python or ctx.node.python  # the provisioned PyTorch, else the node's python3
    pv = torch_preconditions(ctx)
    if pv is not None:
        ctx.log(f"PyTorch parent not run: {pv.status}: {pv.reason}")
        ev["pytorch_not_run"] = f"{pv.status}: {pv.reason}"
    else:
        script = ctx.staged_path(DRIVERS, "mp_spawn_children.py")
        t1 = mp10_line(ctx.run([py, script], cwd=ctx.work, timeout=300, label="pytorch_kineto").output)
        t2 = mp10_line(
            ctx.run(
                [py, script], cwd=ctx.work, timeout=300, env={"ROCPROFILER_REGISTER_ENABLED": "0"}, label="pytorch_off"
            ).output
        )
        ctx.log(f"pytorch parent (Kineto loaded): {t1}")
        ctx.log(f"pytorch parent, SDK off: {t2}")
        tor = "same" if t1 and t1 == t2 else "differ"
        if not t2:
            tor = "not_judged_sdk_off_run_failed"
    ev["pytorch_children"] = tor
    infra, bad = judge(ready.rc, off.rc, a, b, tor)
    if infra:
        return Verdict(INFRA_ERROR, reason=infra, evidence=ev)
    return Verdict.from_findings([Finding("", "children", x) for x in bad], evidence=ev)
