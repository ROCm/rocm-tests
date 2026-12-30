# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""torch.profiler on a host that was suspended since boot: GPU kernels and copies must still be recorded.

rocprofiler-sdk time-stamps its records with CLOCK_BOOTTIME; Kineto's ROCm backend maps them with an offset measured
against CLOCK_MONOTONIC. The two clocks differ by the time the host spent suspended since boot, so on such a host every
GPU record lands that much after its real time, outside the profiling window ("Record counts: Out-of-range = N" only at
KINETO_LOG_LEVEL=1). src/torch_clock_gap.py runs 10 matmuls and one device-to-host copy between host time stamps taken
in both clocks. Runs (one each, every run limited to 300 s):
  none       no profiler                                                     reference (must pass, else INFRA_ERROR)
  tprof      torch.profiler (CPU + CUDA) around the work, KINETO_LOG_LEVEL=1   kernels and copies in the trace
  rocprofv3  rocprofv3 --kernel-trace --memory-copy-trace, no torch.profiler  kernel and copy records inside the host
             window of each clock (which clock the SDK stamps with)
Verdict by the clock gap (CLOCK_BOOTTIME - CLOCK_MONOTONIC):
  gap > 1 s   torch.profiler with fewer than 10 kernels or no copy: FAIL (known defect); complete: PASS
  gap <= 1 s  torch.profiler complete: not applicable (this host cannot show the defect; the counts are reported);
              incomplete: FAIL (new: not explained by a clock gap)
rocprofv3 with fewer than 10 kernels in its window is a FAIL either way; a missing rocprofv3 copy record is reported
only (a copy that HIP runs as a blit kernel never reaches the copy trace). The risky variant first gives a host without
a gap one with one suspend-to-idle cycle (``sudo -n rtcwake -m freeze -s 10``; the machine wakes by itself; the gap
stays until the next reboot).
"""

from __future__ import annotations

import re

from tests.common.profiler.command import join
from tests.common.profiler.node_helper.exit_status import judge_exit
from tests.common.profiler.priv import require_root_or_sudo, sudo_prefix
from tests.common.profiler.risky import require_risky_allowed
from tests.common.profiler.verdict import FAIL, INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler._torch_env import check as torch_check

N = 10
GAP_MIN_S = 1.0
SUSPEND = ["rtcwake", "-m", "freeze", "-s", "10"]


def fields(txt: str, prefix: str) -> dict[str, int]:
    m = re.findall(rf"^{prefix} (.*)$", txt, re.M)
    return {k: int(v) for k, v in re.findall(r"(\w+)=(-?\d+)", m[-1])} if m else {}


def window_counts(timestamps: dict[str, list[int]], w: dict[str, int]) -> dict[str, int]:
    """rocprofv3 kernel and copy records whose start lies inside the host window of each clock."""
    res = {}
    for kind, suffix in (("kernels", "kernel_trace.csv"), ("copies", "memory_copy_trace.csv")):
        ts = [t for rel, lst in sorted(timestamps.items()) if rel.endswith(suffix) for t in lst]
        res[f"{kind}_total"] = len(ts)
        for clk in ("boottime", "monotonic"):
            s, e = w.get(f"{clk}_start"), w.get(f"{clk}_end")
            res[f"{kind}_in_{clk}"] = sum(1 for t in ts if s is not None and e is not None and s <= t <= e)
    return res


def rv3_clock(c: dict) -> str:
    b, m = c.get("kernels_in_boottime", 0) >= N, c.get("kernels_in_monotonic", 0) >= N
    return "both(no_gap)" if b and m else "boottime" if b else "monotonic" if m else "neither"


def judge(gap: float, tp: dict, rv: dict | None) -> tuple[str, list[tuple[str, str, str | None]], list[str]]:
    """(verdict, checks, info). tp: the torch.profiler run; rv: the rocprofv3 run or None."""
    found: list[tuple[str, str, str | None]] = []
    info: list[str] = []
    res = tp["result"]
    if tp["rc"] == 124:
        return FAIL, [("tprof_hang", "no exit within 300 s", None)], info
    if not res or tp["window"].get("ok") != 1:
        return (
            FAIL,
            [("tprof_workload_failed", f"rc {tp['rc']}, RESULT line {'present' if res else 'missing'}", None)],
            info,
        )
    k, c = res.get("trace_kernels", 0), res.get("trace_gpu_memcpy", 0)
    lost = k < N or c < 1
    ex = judge_exit(tp["rc"], profiled=True, where="tprof", text="")
    if ex is not None:
        found.append(("tprof_exit_status", f"{ex.detail} after the RESULT line", None))
    info.append(
        f"tprof_kernels={k}/{N},tprof_copies={c},kineto_out_of_range="
        f"{tp['out_of_range'] if tp['out_of_range'] is not None else 'not_logged'}"
    )
    if rv is not None:
        cnt = rv.get("rv3") or {}
        if rv["rc"] == 124:
            found.append(("rocprofv3_hang", "no exit within 300 s", None))
        else:
            ex = judge_exit(rv["rc"], profiled=True, where="rocprofv3", text="")
            if ex is not None:
                found.append(("rocprofv3_exit_status", ex.detail, None))
            info.append(
                f"rocprofv3_kernels={max(cnt.get('kernels_in_boottime', 0), cnt.get('kernels_in_monotonic', 0))}"
                f",rocprofv3_copies={max(cnt.get('copies_in_boottime', 0), cnt.get('copies_in_monotonic', 0))}"
                f",rocprofv3_clock={rv3_clock(cnt)}"
            )
            if rv3_clock(cnt) == "neither":
                found.append(
                    (
                        "rocprofv3_kernels_missing",
                        f"fewer than {N} kernel records inside the host window of " f"either clock ({cnt})",
                        None,
                    )
                )
    if lost:
        detail = f"torch.profiler trace: {k} of {N} kernels, {c} copies"
        if tp["out_of_range"]:
            detail += f"; Kineto: Out-of-range = {tp['out_of_range']}"
        if gap > GAP_MIN_S:
            found.append(("tprof_gpu_events_lost", detail + f" (clock gap {gap:.1f} s)", "kineto_clock_gap"))
        else:
            found.append(("tprof_gpu_events_lost_without_clock_gap", detail + f" (clock gap {gap:.3f} s)", None))
    if found:
        return FAIL, found, info
    return (PASS if gap > GAP_MIN_S else UNSUPPORTED), found, info


def one_run(ctx: CaseContext, name: str) -> dict:
    """One of none / tprof / rocprofv3: exit status, RESULT and WINDOW fields, Kineto's out-of-range count."""
    py = ctx.torch_python
    d = ctx.path(name)
    rp = f"{d}/rp"
    env = {"PYTHONDONTWRITEBYTECODE": "1"}
    if name == "tprof":
        env["KINETO_LOG_LEVEL"] = "1"  # Kineto's record counts (Out-of-range = N) are logged at this level only
    argv = [py, f"{ctx.src}/torch_clock_gap.py", "tprof" if name == "tprof" else "plain", f"{d}/app", str(N)]
    if name == "rocprofv3":
        argv = [ctx.rocprofv3, "--kernel-trace", "--memory-copy-trace", "-f", "csv", "-d", rp, "-o", "run", "--", *argv]
    rr = ctx.run(
        argv,
        cwd=d,
        timeout=300,
        make_cwd=True,
        env=env,
        unset=["KINETO_LOG_LEVEL"],
        label=name,
        scan=rp if name == "rocprofv3" else None,
        scan_opts={"kernel_names": False, "timestamps": ["kernel_trace.csv", "memory_copy_trace.csv"]},
        rm=[rp],
    )
    oor = re.findall(r"Out-of-range = (\d+)", rr.output)
    r = dict(
        rc=rr.rc,
        wall=rr.duration,
        result=fields(rr.output, "RESULT"),
        window=fields(rr.output, "WINDOW"),
        out_of_range=int(oor[-1]) if oor else None,
    )
    if name == "rocprofv3":
        r["rv3"] = window_counts((rr.scan or {}).get("timestamps") or {}, r["window"])
    return r


def suspend_for_gap(ctx: CaseContext, gap: float, reported: list[str]) -> float | Verdict:
    """Risky variant: one suspend-to-idle cycle when the host has no gap yet; returns the new gap (or a verdict)."""
    require_risky_allowed(ctx.case.id, "suspends the host to idle for 10 s")
    if gap > GAP_MIN_S:
        return gap
    require_root_or_sudo(ctx.facts(), "rtcwake")
    if not ctx.facts().get("rtcwake"):
        return Verdict(INFRA_ERROR, reason="rtcwake not found on the node")
    s = ctx.sh(join([*sudo_prefix(ctx.facts()), *SUSPEND]), timeout=300)
    gap = float(ctx.node.refresh_facts()["clock_gap_s"])
    reported.append(f"suspended with {' '.join(SUSPEND)} (exit {s.exit_code}); clock gap now {gap:.3f} s")
    if gap <= GAP_MIN_S:
        return Verdict(INFRA_ERROR, reason=f"the suspend gave no clock gap ({gap:.3f} s, exit {s.exit_code})")
    return gap


def run(ctx: CaseContext) -> Verdict:
    pre = torch_check(ctx, ("torch",))
    # a stack mismatch only skips the rocprofv3 side-by-side run: torch.profiler is part of the PyTorch under test
    mismatch = pre.reason if pre.stack in ("mismatch", "unverified") else ""
    if pre.status and not mismatch:
        return pre.verdict()
    gap = float(ctx.facts()["clock_gap_s"])
    reported: list[str] = []
    if ctx.case.risky:
        g = suspend_for_gap(ctx, gap, reported)
        if isinstance(g, Verdict):
            return g
        gap = g
    ctx.log(
        f"clock gap CLOCK_BOOTTIME - CLOCK_MONOTONIC = {gap:.3f} s ("
        + (
            "the host was suspended since boot: the defect can show"
            if gap > GAP_MIN_S
            else "no suspend since boot: torch.profiler's result is reported, the defect cannot show here"
        )
        + ")"
    )
    ref = one_run(ctx, "none")
    ctx.log(f"none      rc={ref['rc']} wall={ref['wall']}s window={ref['window']}")
    if ref["rc"] != 0 or ref["window"].get("ok") != 1:
        return Verdict(INFRA_ERROR, reason=f"the workload fails without a profiler (rc {ref['rc']})")
    tp = one_run(ctx, "tprof")
    ctx.log(f"tprof     rc={tp['rc']} wall={tp['wall']}s {tp['result']} kineto_out_of_range={tp['out_of_range']}")
    rv = None
    if mismatch:
        reported.append(f"rocprofv3 side-by-side run skipped: {mismatch}")
    elif ctx.facts().get("rocprofv3"):
        rv = one_run(ctx, "rocprofv3")
        ctx.log(f"rocprofv3 rc={rv['rc']} wall={rv['wall']}s {rv.get('rv3')} clock={rv3_clock(rv.get('rv3') or {})}")
        if rv.get("rv3") and max(rv["rv3"].get("copies_in_boottime", 0), rv["rv3"].get("copies_in_monotonic", 0)) == 0:
            reported.append(
                "rocprofv3 recorded no copy in the window (the copy trace sees only "
                "hsa_amd_memory_async_copy; a copy HIP runs as a blit kernel shows as a kernel)"
            )
    else:
        reported.append("rocprofv3 not found: the side-by-side run is skipped")
    v, found, info = judge(gap, tp, rv)
    reported.append("side_by_side " + " ".join(info))
    ev = {
        "clock_gap_s": f"{gap:.3f}",
        "launches": N,
        "info": ",".join(info),
        "side_by_side": "rocprofv3" if rv is not None else "skipped(no_rocprofv3)",
    }
    if v == UNSUPPORTED:
        return Verdict(
            UNSUPPORTED,
            reason=f"not applicable: no clock gap on this host ({gap:.3f} s; " + ",".join(info) + ")",
            reported=reported,
            evidence=ev,
        )
    out = Verdict(v, findings=[Finding("", c, d, k) for c, d, k in found], reported=reported, evidence=ev)
    if gap > GAP_MIN_S:
        return out.mark_checked("kineto_clock_gap")
    return out.mark_not_applicable("kineto_clock_gap", f"no suspend since boot (clock gap {gap:.3f} s)")
