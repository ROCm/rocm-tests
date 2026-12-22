# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Kernel launches from a second thread under rocprofv3 --selected-regions (inline queue path).

thread_regions counts its launches on the GPU with atomicAdd, so the device counter must equal the launches. Configs,
ROCM_TEST_PROFILER_REPEATS runs each (default 4), each run limited to 60 s (normal runs take 2-5 s):
  none_toggle       no profiler; main thread calls roctxProfilerResume/Pause 200 times while a thread launches
  kt_toggle         --kernel-trace (roctx calls have no effect)
  kt_sel_toggle     --kernel-trace --selected-regions, the main thread pauses and resumes 200 times
  kt_sel_notoggle   --kernel-trace --selected-regions, no roctx call at all (nothing may be recorded)
  kt_sel_single     --kernel-trace --selected-regions, the main thread launches, no roctx call
  sys_sel_toggle    --sys-trace --selected-regions (legacy queue path)
  kt_marker_toggle  --kernel-trace --marker-trace: without --selected-regions the roctx pause/resume calls also stop and
                    start the contexts
Defects: lost launches (counter below launches although every launch, synchronize and ROCTx call returned success),
hang (no exit in 60 s; the program's watchdog names the stalled stage), failed HIP or ROCTx calls (api_error), kernel
records although no region was opened, and an exit status that does not match the CASE line (exit_status: 0 when every
launch ran, 1 when launches were lost; anything else, e.g. an abort at exit after the CASE line, is a new finding).
"""

from __future__ import annotations

import re

from tests.common.profiler.command import rocprofv3_argv
from tests.common.profiler.node_helper.exit_status import judge_exit
from tests.common.profiler.readers import norm_kernel
from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext

CONFIGS = {
    "none_toggle": (None, ["200", "1", "thread"]),
    "kt_toggle": (["--kernel-trace"], ["200", "1", "thread"]),
    "kt_sel_toggle": (["--kernel-trace", "--selected-regions"], ["200", "1", "thread"]),
    "kt_sel_notoggle": (["--kernel-trace", "--selected-regions"], ["200", "0", "thread"]),
    "kt_sel_single": (["--kernel-trace", "--selected-regions"], ["200", "0", "single"]),
    "sys_sel_toggle": (["--sys-trace", "--selected-regions"], ["200", "1", "thread"]),
    "kt_marker_toggle": (["--kernel-trace", "--marker-trace"], ["200", "1", "thread"]),
}
NO_REGION = {"kt_sel_notoggle", "kt_sel_single"}
KNOWN_CHECKS = {"lost_launches", "hang"}
KNOWN_CONFIGS = {"kt_sel_toggle", "kt_marker_toggle"}


def parse(rc: int, txt: str, kernels: int | None) -> dict:
    m = re.search(r"CASE launches=(\d+) counted=(\d+) diff=(-?\d+)", txt)
    e = re.search(r"launch_errors=(\d+) sync_errors=(\d+) roctx_errors=(\d+) first_error=(\S+)", txt)
    setup_err = re.search(r"^CASE error=(\S+)", txt, re.M)  # a HIP call before the launches failed
    return dict(
        rc=rc,
        launches=int(m.group(1)) if m else None,
        diff=int(m.group(3)) if m else None,
        kernels=kernels,
        api_errors=sum(int(x) for x in e.groups()[:3]) if e else int(bool(setup_err)),
        first_error=e.group(4) if e else (setup_err.group(1) if setup_err else "-"),
        hang_at=",".join(f"{w}:{st}" for w, st in re.findall(r"^HANG (\w+) stage=(\w+)", txt, re.M)),
    )


def checks(name: str, r: dict) -> list[tuple[str, str]]:
    if r["rc"] == 124:
        return [("hang", "no exit within 60 s" + (f", stalled at {r['hang_at']}" if r["hang_at"] else ""))]
    if r["api_errors"]:  # a failed HIP or ROCTx call: the counter cannot be judged
        return [("api_error", f"{r['api_errors']} failed calls, first {r['first_error']}")]
    if r["diff"] is None:
        return [("crash", f"rc {r['rc']}")]
    if not r["launches"]:
        return [("no_launches", f"rc {r['rc']}: the launcher thread launched nothing")]
    out = []
    if r["diff"] != 0:
        out.append(("lost_launches", f"{r['diff']} of {r['launches']} launches never ran"))
    if name in NO_REGION and r["kernels"]:
        out.append(("records_without_region", f"{r['kernels']} kernel records, no roctxProfilerResume was called"))
    if name == "kt_toggle" and r["kernels"] != r["launches"]:
        out.append(("records_incomplete", f"{r['kernels']} records for {r['launches']} launches"))
    ex = judge_exit(r["rc"], profiled=True, where=name, expected=(1,) if r["diff"] else (0,))
    if ex is not None:
        out.append(("exit_status", f"{ex.detail} after the CASE line (diff={r['diff']})"))
    return out


def tally_findings(tally: dict, runs: int) -> list[Finding]:
    out = []
    for (name, check), details in sorted(tally.items()):
        key = "selected_regions_other_thread" if check in KNOWN_CHECKS and name in KNOWN_CONFIGS else None
        out.append(Finding(name, check, f"in {len(details)} of {runs} runs; first: {details[0]}", key))
    return out


def run(ctx: CaseContext) -> Verdict:
    exe = ctx.binaries["thread_regions"]
    n = repeats(4)
    tally: dict = {}
    for i in range(n):
        for name, (opts, args) in CONFIGS.items():
            d = ctx.path(name, str(i))
            rp = f"{d}/rp"
            argv = [exe, *args]
            if opts is not None:
                argv = rocprofv3_argv(ctx.rocprofv3, opts, argv, output_dir=rp, output_name="run", output_format="csv")
            rr = ctx.run(
                argv,
                cwd=d,
                timeout=60,
                scan=rp if opts is not None else None,
                rm=[rp],
                label=f"{name}_{i}",
                make_cwd=True,
            )
            kernels = None
            if opts is not None:
                names = (rr.scan or {}).get("kernel_names") or {}
                kernels = sum(c for k, c in names.items() if "k_inc" in norm_kernel(k))
            r = parse(rr.rc, rr.output, kernels)
            found = checks(name, r)
            ctx.log(
                f"{name:16} run {i} rc={r['rc']} launches={r['launches']} diff={r['diff']} kernels={r['kernels']} "
                + (" ".join(c for c, _ in found) or "ok")
            )
            for check, detail in found:
                tally.setdefault((name, check), []).append(detail)
            if name == "none_toggle" and found:
                return Verdict(
                    INFRA_ERROR,
                    reason=f"the program fails without a profiler (run {i}: {found[0][0]}, " f"rc {r['rc']})",
                )
    return Verdict.from_findings(
        tally_findings(tally, n), evidence={"configs": len(CONFIGS), "repeats": n}
    ).mark_checked("selected_regions_other_thread")
