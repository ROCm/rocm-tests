# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Triton Proton imported after PyTorch used the GPU: every profiler in the process must keep recording.

src/proton_phases.py launches four @triton.jit kernels 20 times each, one per phase, so each tool's records can be
counted by name: k_before (before `import triton.profiler`, late import only), k_imported (after the import, before
proton.start()), k_session (inside the Proton session, plus 20 torch.mm GEMMs), k_after (after proton.finalize()).
Runs (one each, every run limited to 600 s):
  none                no rocprofv3, no Proton                                  reference (must pass, else INFRA_ERROR)
  rv3_no_proton       rocprofv3 --kernel-trace, no Proton                      control
  rv3_early           rocprofv3 --kernel-trace, Proton imported before torch   control (Proton must count 20/20 too)
  rv3_after_import    rocprofv3 --kernel-trace, import after `import torch`, before any GPU use   control
  rv3_late            rocprofv3 --kernel-trace, late import                    trigger
  rv3_late_pcs_off    rv3_late with ROCPROFILER_PC_SAMPLING_BETA_ENABLED=OFF before the import   control
  rv3_late_sys        rocprofv3 --sys-trace, late import                       control for the queue-path switch
  late_tprof          no rocprofv3; late import, torch.profiler around the session   trigger (Proton, torch.profiler)
  late_tprof_pcs_off  late_tprof with ROCPROFILER_PC_SAMPLING_BETA_ENABLED=OFF before the import   control
  after_import_tprof  late_tprof with the import before any GPU use            control
The controls change one thing against their trigger; each must keep every record (a loss there is a new finding).
Every run must exit 0 after its PHASES line: a late-import run that aborts with std::out_of_range (unordered_map::at)
is the known exit abort of a late import (see the exit case), any other non-zero exit is new. The
PC-sampling variable's value in the C environment before and after the import is reported. Needs PyTorch with Triton
Proton (``triton.profiler``); not applicable without it.
"""

from __future__ import annotations

import re

from tests.common.profiler.command import rocprofv3_argv
from tests.common.profiler.node_helper.exit_status import judge_exit
from tests.common.profiler.readers import raw_kernel_names
from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler._torch_env import stack_note, torch_precondition

N = 20
PHASES = ("k_before", "k_imported", "k_session", "k_after")
# name: (rocprofv3 options or None, PROTON_IMPORT, TPROF)
RUNS = {
    "none": (None, "none", False),
    "rv3_no_proton": (["--kernel-trace"], "none", False),
    "rv3_early": (["--kernel-trace"], "early", False),
    "rv3_after_import": (["--kernel-trace"], "after_torch_import", False),
    "rv3_late": (["--kernel-trace"], "late", False),
    "rv3_late_pcs_off": (["--kernel-trace"], "late", False),
    "rv3_late_sys": (["--sys-trace"], "late", False),
    "late_tprof": (None, "late", True),
    "late_tprof_pcs_off": (None, "late", True),
    "after_import_tprof": (None, "after_torch_import", True),
}
PCS_VAR = "ROCPROFILER_PC_SAMPLING_BETA_ENABLED"
RUN_ENV = {"rv3_late_pcs_off": {PCS_VAR: "OFF"}, "late_tprof_pcs_off": {PCS_VAR: "OFF"}}
KNOWN = {
    ("rv3_late", "rocprofv3_records_lost"): "proton_late_rocprofv3",
    ("late_tprof", "proton_no_data"): "proton_late_no_data",
    ("late_tprof", "torch_profiler_no_kernels"): "proton_late_no_data",
}
TORCH_MODULES = ("torch", "triton", "triton.profiler")


def phase_counts(names: dict[str, int]) -> dict[str, int]:
    """rocprofv3 kernel rows per phase kernel (name, or name.kd) and GEMM (hipBLASLt Cijk*)."""
    c = dict.fromkeys((*PHASES, "gemm"), 0)
    for name, n in names.items():
        for k in PHASES:
            if name in (k, k + ".kd"):
                c[k] += n
        if name.startswith("Cijk"):
            c["gemm"] += n
    return c


def parse(rc: int, txt: str, rv3: dict | None) -> dict:
    line = next(iter(re.findall(r"^PHASES .*$", txt, re.M)), "")
    seg = dict(re.findall(r"(\w+)=(-?\d+)", line.split("proton:", 1)[1].split("|")[0])) if "proton:" in line else {}
    tp = (
        dict(re.findall(r"(\w+)=(\d+)", line.split("torch.profiler:", 1)[1].split("|")[0]))
        if "torch.profiler:" in line
        else {}
    )
    pcs_env = dict(re.findall(r"\bpcs_env_(before|after)=(\S+)", line))
    return dict(
        rc=rc,
        line=bool(line),
        ok=line.endswith("ok=1"),
        rv3=rv3,
        proton=seg,
        tprof=tp,
        out_of_range=bool(re.search(r"std::out_of_range|what\(\):\s*unordered_map::at", txt)),
        pcs_env=f"{pcs_env.get('before', '?')}->{pcs_env.get('after', '?')}" if pcs_env else "not_logged",
    )


def checks(name: str, r: dict) -> list[tuple[str, str]]:
    opts, imp, tprof = RUNS[name]
    if r["rc"] == 124:
        return [("hang", "no exit within 600 s")]
    if not r["line"] or not r["ok"]:
        return [("workload_failed", f"rc {r['rc']}, PHASES line {'wrong results' if r['line'] else 'missing'}")]
    out = []
    if opts:
        exp = {"k_before": N if imp == "late" else 0, "k_imported": N, "k_session": N, "k_after": N, "gemm": N + 1}
        if r["rv3"] != exp:
            out.append(("rocprofv3_records_lost", f"rows {r['rv3']} expected {exp}"))
    if imp != "none" and (int(r["proton"].get("k_session", 0)) != N or int(r["proton"].get("gemm", 0)) != N):
        out.append(
            (
                "proton_no_data",
                f"Proton k_session={r['proton'].get('k_session')} gemm={r['proton'].get('gemm')} "
                f"of {N} (kernel_nodes={r['proton'].get('kernel_nodes')})",
            )
        )
    if tprof and (int(r["tprof"].get("k_session", 0)) != N or int(r["tprof"].get("gemm", 0)) != N):
        out.append(
            (
                "torch_profiler_no_kernels",
                f"torch.profiler k_session={r['tprof'].get('k_session')} " f"gemm={r['tprof'].get('gemm')} of {N}",
            )
        )
    ex = judge_exit(r["rc"], profiled=True, where=name)
    if ex is not None:
        out.append(
            ("exit_failed", f"{ex.detail} after the PHASES line" + (": std::out_of_range" if r["out_of_range"] else ""))
        )
    return out


def known_key(name: str, check: str, r: dict, clock_gap_s: float) -> str | None:
    """The known defect a check matches. The rocprofv3 loss keeps the records from before the import (an empty trace is
    something else); Proton writes the kernel nodes without counts (no file at all is something else). On a host that
    was suspended torch.profiler loses every GPU event, Proton or not."""
    if check == "torch_profiler_no_kernels" and clock_gap_s > 1.0:
        return "kineto_clock_gap"
    if check == "exit_failed":
        return "proton_late_exit_abort" if r["out_of_range"] and RUNS[name][1] == "late" else None
    tag = KNOWN.get((name, check))
    if check == "rocprofv3_records_lost" and (r["rv3"] or {}).get("k_before") != N:
        return None
    if check == "proton_no_data" and int(r["proton"].get("kernel_nodes", -1)) <= 0:
        return None
    return tag


def run(ctx: CaseContext) -> Verdict:
    py = ctx.torch_python
    pre = torch_precondition(ctx, TORCH_MODULES)
    if pre is not None:
        return pre
    preset = ctx.facts().get("profiler_env", {}).get(PCS_VAR)
    reported = []
    if preset is not None:
        reported.append(
            f"{PCS_VAR}={preset} in the node environment: removed for every run except the *_pcs_off "
            "controls (the trigger needs it unset)"
        )
    gap = float(ctx.facts().get("clock_gap_s", 0.0))
    findings, pcs_env, checked = [], [], []
    for name, (opts, imp, tprof) in RUNS.items():
        d = ctx.path(name)
        rp = f"{d}/rp"
        env = {
            "PROTON_IMPORT": imp,
            "N": str(N),
            "PYTHONDONTWRITEBYTECODE": "1",
            "TORCHINDUCTOR_COMPILE_THREADS": "1",
            "TRITON_CACHE_DIR": ctx.path("triton_cache"),
            **RUN_ENV.get(name, {}),
        }
        if tprof:
            env["TPROF"] = "1"
        argv = [py, f"{ctx.src}/proton_phases.py", f"{d}/app"]
        if opts:
            argv = rocprofv3_argv(ctx.rocprofv3, opts, argv, output_dir=rp, output_name="run", output_format="csv")
        rr = ctx.run(
            argv,
            cwd=d,
            timeout=600,
            make_cwd=True,
            env=env,
            unset=["TPROF", PCS_VAR],
            label=name,
            scan=rp if opts else None,
            rm=[rp],
        )
        r = parse(rr.rc, rr.output, phase_counts(raw_kernel_names(rr.scan)) if opts else None)
        found = checks(name, r)
        if name.startswith("rv3_late"):  # Proton's own counts are judged in late_tprof; here only rocprofv3's rows
            found = [f for f in found if f[0] != "proton_no_data"]
        if imp != "none":
            pcs_env.append(f"{name}:{r['pcs_env']}")
        ctx.log(
            f"{name:18} rc={r['rc']} wall={rr.duration}s results_ok={int(r['ok'])} rocprofv3={r['rv3']} "
            f"proton={r['proton']} torch_profiler={r['tprof']} abort_at_exit={int(r['out_of_range'])} "
            f"{PCS_VAR}(before->after import)={r['pcs_env']} " + (" ".join(c for c, _ in found) or "ok")
        )
        if name == "none":
            if found:
                return Verdict(INFRA_ERROR, reason=f"the workload fails without any tool ({found[0][0]}, rc {r['rc']})")
            continue
        findings += [Finding(name, c, detail, known_key(name, c, r, gap)) for c, detail in found]
        if not any(c in ("hang", "workload_failed") for c, _ in found):
            checked += [k for (n, _c), k in KNOWN.items() if n == name]
            if imp == "late":
                checked.append("proton_late_exit_abort")
    reported.append("pcs_env " + ",".join(pcs_env))
    return Verdict.from_findings(
        findings,
        reported=reported,
        evidence={
            "runs": len(RUNS) - 1,
            "launches_per_phase": N,
            "pcs_env": ",".join(pcs_env),
            "stack_check": stack_note(ctx, TORCH_MODULES),
        },
    ).mark_checked(*checked)
