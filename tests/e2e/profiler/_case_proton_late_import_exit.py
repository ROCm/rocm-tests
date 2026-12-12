# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Triton Proton imported after PyTorch used the GPU: the process must exit cleanly after its work.

src/proton_exit_abort.py uses the GPU with PyTorch and a @triton.jit kernel, imports triton.profiler, optionally runs a
Proton session (20 launches of the already loaded Triton kernel), then loads one more code object and checks every
result before it prints "DONE ... kernels_ok=1". Runs (one each, every run limited to 300 s):
  none                 torch_after's work without Proton                         reference (must pass, else INFRA_ERROR)
  torch_after          late import, Proton session, then one PyTorch kernel      trigger
  import_only          late import, no Proton session, then one PyTorch kernel   trigger (the import alone)
  new_triton           late import, Proton session, then a Triton kernel's first launch   trigger
  torch_pcs_off        torch_after with ROCPROFILER_PC_SAMPLING_BETA_ENABLED=OFF before the import   trigger
  preload_other_op     torch_after with its add kernel run once before the import, plus a PyTorch kernel not run
                       before (a new code object)                                trigger
  triton_only          late import and session, no code object loaded after the import   control
  torch_early          torch_after with triton.profiler imported before torch    control
  after_torch_import   torch_after with the import right after `import torch`, before any GPU use   control
  preload_torch_after  torch_after with PRELOAD=1: no code object loads after the import   control
  preload_import_only  import_only with PRELOAD=1                                control
Each run must print DONE with kernels_ok=1 and exit 0. Needs PyTorch with Triton Proton; not applicable without it.
"""

from __future__ import annotations

import pathlib
import re

from tests.common.profiler.verdict import INFRA_ERROR, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._case_proton_late_import_trace import PROBE
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler._torch_env import probe, stack_mismatch

WORKLOAD = pathlib.Path(__file__).resolve().parent / "src" / "proton_exit_abort.py"
# name: (variant, PROTON_IMPORT, trigger)
RUNS = {
    "none": ("torch_after", "none", False),
    "torch_after": ("torch_after", "late", True),
    "import_only": ("import_only", "late", True),
    "new_triton": ("new_triton", "late", True),
    "torch_pcs_off": ("torch_after", "late", True),
    "preload_other_op": ("torch_after", "late", True),
    "triton_only": ("triton_only", "late", False),
    "torch_early": ("torch_after", "early", False),
    "after_torch_import": ("torch_after", "after_torch_import", False),
    "preload_torch_after": ("torch_after", "late", False),
    "preload_import_only": ("import_only", "late", False),
}
PCS_VAR = "ROCPROFILER_PC_SAMPLING_BETA_ENABLED"
RUN_ENV = {
    "torch_pcs_off": {PCS_VAR: "OFF"},
    "preload_other_op": {"PRELOAD": "1", "OTHER_OP": "1"},
    "preload_torch_after": {"PRELOAD": "1"},
    "preload_import_only": {"PRELOAD": "1"},
}
# runs that need workload support beyond the original variants: (token in the workload source, DONE-line field)
NEEDS = {
    "preload_other_op": ("OTHER_OP", "other_op=1"),
    "preload_torch_after": ("PRELOAD", "preload=1"),
    "preload_import_only": ("PRELOAD", "preload=1"),
    "after_torch_import": ("after_torch_import", "import=after_torch_import"),
}


def supported(name: str, source: str) -> bool:
    need = NEEDS.get(name)
    return need is None or need[0] in source


def parse(name: str, rc: int, txt: str) -> dict:
    m = re.search(r"^DONE .*kernels_ok=(\d)", txt, re.M)
    line = m.group(0) if m else ""
    what = re.search(r"what\(\):\s*(.*)", txt)
    pcs_env = dict(re.findall(r"\bpcs_env_(before|after)=(\S+)", line))
    need = NEEDS.get(name)
    return dict(
        rc=rc,
        done=bool(m),
        ok=bool(m) and m.group(1) == "1",
        what=what.group(1).strip()[:80] if what else "",
        out_of_range="std::out_of_range" in txt,
        variant_ok=not need or not m or need[1] in line.split(),
        pcs_env=f"{pcs_env.get('before', '?')}->{pcs_env.get('after', '?')}" if pcs_env else "not_logged",
    )


def checks(name: str, r: dict) -> list[tuple[str, str]]:
    trigger = RUNS[name][2]
    if r["rc"] == 124:
        return [("hang", "no exit within 300 s")]
    if not r["done"] or not r["ok"]:
        return [("workload_failed", f"rc {r['rc']}, DONE line {'kernels_ok=0' if r['done'] else 'missing'}")]
    if not r["variant_ok"]:
        return [("workload_ignored_variant", f"the DONE line lacks {NEEDS[name][1]}: the run is not the case it names")]
    if r["rc"] != 0:
        if r["out_of_range"] and trigger:
            return [("abort_at_exit", f"rc {r['rc']} after DONE: std::out_of_range ({r['what']})")]
        return [("exit_failed", f"rc {r['rc']} after DONE" + (f": {r['what']}" if r["what"] else ""))]
    return []


def run(ctx: CaseContext) -> Verdict:
    py = ctx.torch_python
    rc, out = probe(ctx, PROBE)
    if rc:
        return Verdict(
            UNSUPPORTED,
            reason="needs PyTorch with Triton Proton (triton.profiler) and a GPU: "
            + (out.strip().splitlines() or ["no output"])[-1][:200],
        )
    mismatch = stack_mismatch(ctx, out)
    if mismatch:
        return Verdict(UNSUPPORTED, reason=mismatch)
    source = WORKLOAD.read_text()
    findings, reported, pcs_env, skipped = [], [], [], []
    for name, (variant, imp, _trigger) in RUNS.items():
        if not supported(name, source):
            skipped.append(f"{name}:workload_lacks_{NEEDS[name][0]}")
            continue
        d = ctx.path(name)
        env = {
            "PROTON_IMPORT": imp,
            "PYTHONDONTWRITEBYTECODE": "1",
            "TRITON_CACHE_DIR": ctx.path("triton_cache"),
            **RUN_ENV.get(name, {}),
        }
        rr = ctx.run(
            [py, f"{ctx.src}/proton_exit_abort.py", f"{d}/app", variant],
            cwd=d,
            timeout=300,
            make_cwd=True,
            env=env,
            unset=["PROTON_BACKEND", "GATE", "PRELOAD", "OTHER_OP", PCS_VAR],
            label=name,
        )
        r = parse(name, rr.rc, rr.output)
        found = checks(name, r)
        if imp != "none":
            pcs_env.append(f"{name}:{r['pcs_env']}")
        ctx.log(
            f"{name:20} rc={r['rc']} wall={rr.duration}s done={int(r['done'])} kernels_ok={int(r['ok'])} "
            f"what={r['what'] or '-'} {PCS_VAR}(before->after import)={r['pcs_env']} "
            + (" ".join(c for c, _ in found) or "ok")
        )
        if name == "none":
            if found:
                return Verdict(INFRA_ERROR, reason=f"the workload fails without Proton ({found[0][0]}, rc {r['rc']})")
            continue
        findings += [
            Finding(name, c, detail, "proton_late_exit_abort" if c == "abort_at_exit" else None) for c, detail in found
        ]
    reported.append("pcs_env " + ",".join(pcs_env))
    if skipped:
        reported.append("skipped " + ",".join(skipped))
    return Verdict.from_findings(
        findings, reported=reported, evidence={"runs": len(RUNS) - 1 - len(skipped), "pcs_env": ",".join(pcs_env)}
    ).mark_checked("proton_late_exit_abort")
