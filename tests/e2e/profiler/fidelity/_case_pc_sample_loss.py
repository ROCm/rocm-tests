# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""PC-sample delivery against the sampling interval, exit latency and process start-up around long intervals.

Host-trap PC sampling (CSV) on opt_app long (8 long kernels that keep every CU busy) at the shortest supported interval
(at least 100 us) and at 10 times that, both from rocprofv3-avail for the GPU under test. Oracle: both supported
intervals are accepted and exit 0; the short interval delivers at least MIN_RATIO (2) times the samples of the long one
on the same work, or a non-zero lost-sample count is printed; with a single supported interval, samples arrive at it.
The delivery check always runs, also when the long-interval items below found the known defect.
Why 2 and not 10: rocprofiler-sdk documents no host-trap delivery rate (its PC-sampling guide describes the software
trap and its skid only), and the amdgpu driver sends one trap per interval and skips it while the previous trap is
still pending (amdgpu_amdkfd_gfx_v9.c, kgd_gfx_v9_trigger_pc_sample_trap, "skip when last host trap request is still
pending to complete"), so one sample set per interval is an upper bound that short intervals do not reach (recorded on
MI325X and MI350X: 3.9x to 4.7x for a 10x shorter interval). An interval the driver ignored or truncated gives about
1x. The ratio and the share of the ideal 10x are reported. Also, when the platform's maximum allows it:
- with a 5 s interval the process exits at most 2 s later than with the long interval (stopping must not wait for the
  sampling thread's sleep);
- after SIGKILL of a process sampling at a 10 s interval while its kernels run, a new GPU process starts at most 2 s
  slower than the median of three starts before (run only when no other process uses a GPU on the node: the stall
  would hit it); a sampled process still alive 60 s after the SIGKILL is a new failure (the node is left dirty);
- 2^32 + 1,000 us must be refused or sample at that interval (no more than 10 samples in the run), not like a short
  interval, and 2^32 us must be accepted or refused naming the interval limit, not with a generic message (run last,
  only on a node without other GPU processes; ROCM_TEST_PROFILER_PCS_HUGE_INTERVALS=0 skips them).
Those four are one known defect (the driver truncates the interval to 32 bits and waits a whole interval at teardown),
tagged only on its signature: a huge-interval run that printed its result and had to be killed (the exit waited for the
interval), sampled like a short interval, or (2^32 us) exited non-zero before the workload with an error line that does
not name the limit. A huge-interval run that crashed, hung before the workload, or exited 0 without running it is new.
In the kill step a failed start-up before the SIGKILL, or a driver result without the start-up times, is INFRA_ERROR;
a failed start-up after it is a new failure.
"""

from __future__ import annotations

import os
import re

from tests.common.profiler.hw_profile import supports
from tests.common.profiler.node_helper.exit_status import TIME_LIMIT_RCS, shell_rc
from tests.common.profiler.node_helper.refusal import crashed
from tests.common.profiler.verdict import FAIL, INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict, missing_tool
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import DRIVERS, exit_problem, opt_app_ok, records, wait_idle

PCS = ["--pc-sampling-beta-enabled", "--pc-sampling-unit", "time", "--pc-sampling-method", "host_trap"]
KNOWN = "pcs_long_interval"
HUGE = (("2pow32_plus_1000", 4294968296), ("2pow32", 4294967296))
HUGE_ENV = "ROCM_TEST_PROFILER_PCS_HUGE_INTERVALS"
# a printed count of lost samples (rocprofiler-sdk receives ROCr's lost-sample count but prints none today)
LOSS = re.compile(r"\blost[ _]samples?(?:[ _]count)?\s*[=:]\s*([0-9]+)", re.I)
MIN_RATIO = 2.0
NAMED = re.compile(
    r"interval.*(range|maximum|exceed|too (large|long)|32)|(range|maximum|exceed|too (large|long)).*interval", re.I
)
ERROR_LINE = re.compile(r"^[EF]\d{4} |\[rocprofv3\]|error|fatal|invalid", re.I | re.M)
KILL_KEYS = ("start_before_s", "start_before_rc", "start_after_s", "start_after_rc")


def host_trap_range(avail: str, gpu: str) -> tuple[float, float] | None:
    """(min, max) host-trap time interval in us from `rocprofv3-avail info --pc-sampling` for GPU `gpu` (else any)."""
    mn: dict[str, float] = {}
    mx: dict[str, float] = {}
    g = m = u = ""
    for line in (avail or "").splitlines():
        f = line.split()
        if not f:
            continue
        if line.startswith("GPU"):
            g = f[-1]
        if "Method" in line:
            m = f[-1]
        if "Unit" in line:
            u = f[-1]
        if m == "host_trap" and u == "time":
            try:
                if "Min_Interval" in line:
                    mn[g] = float(f[-1])
                elif "Max_Interval" in line:
                    mx[g] = float(f[-1])
            except ValueError:
                continue
    k = gpu if gpu in mn else next(iter(mn), None)
    return (mn[k], mx.get(k, mn[k])) if k is not None else None


def intervals(lo: float, hi: float) -> tuple[int, int]:
    s = lo if lo > 100 else 100
    if s > hi:
        s = lo
    long_ = s * 10
    if long_ > hi:
        long_ = hi
    return int(s), int(long_)


def lost_samples(outputs) -> int:
    """Sum of the lost-sample counts the runs printed."""
    return sum(int(m) for o in outputs for m in LOSS.findall(o or ""))


def judge_rates(ivs: list[int], samples: dict, lost: int) -> tuple[str, str]:
    """(PASS or FAIL, note) of the delivery check on the sample counts of the same work at each interval."""
    short = ivs[0]
    if len(ivs) == 1:
        if samples.get(short, 0) > 0:
            return PASS, "single_supported_interval"
        if lost > 0:
            return PASS, "loss_reported"
        return FAIL, "no_samples_at_the_only_supported_interval_without_a_report"
    long_ = ivs[1]
    a, b = samples.get(short, 0), samples.get(long_, 0)
    if b <= 0:
        return FAIL, f"no_samples_at_{long_}us"
    if a >= MIN_RATIO * b:
        return PASS, ""
    if lost > 0:
        return PASS, "loss_reported"
    return FAIL, f"{short}us_interval_gave_{a / b:.2f}x_the_samples_of_{long_}us_below_{MIN_RATIO:g}x_without_a_report"


def judge_huge(name: str, iv: int, started: bool, samples: int, named: int) -> str:
    """'' or the truncation item of one huge-interval run."""
    if started and samples > 10:
        return f"interval_{name}us_sampled_like_a_short_interval"
    if not started and named == 0 and iv == 4294967296:
        return f"interval_{name}us_offered_by_rocprofv3-avail_refused_with_a_generic_message"
    return ""


def huge_outcome(name: str, iv: int, r: dict, samples: int) -> tuple[str, Finding | None]:
    """(INFRA_ERROR reason, '' when judged; the finding or None) of one huge-interval driver result (not stuck)."""
    where = f"iv_{name}"
    if "rc" not in r:
        return f"{where}: the driver gave no exit status ({r.get('error') or 'no result line'})", None
    log, rc, killed = str(r.get("log") or ""), r.get("rc"), bool(r.get("killed"))
    started = bool(re.search(r"^EXPECT", log, re.M))
    named = sum(1 for line in log.splitlines() if NAMED.search(line))
    if started:
        if killed:
            detail = f"the workload finished, the process was still there after 120 s and was killed (rc {rc})"
            return "", Finding(where, "process_exit_waits_for_the_sampling_interval", detail, KNOWN)
        t = judge_huge(name, iv, True, samples, named)
        if t:
            return "", Finding(where, "interval_truncated_to_32_bits", t, KNOWN)
        return "", exit_problem(where, rc, profiled=True, text=log)
    if killed:
        return "", Finding(where, "hung", f"killed after 120 s before the workload printed its result (rc {rc})")
    r_sh = shell_rc(rc)
    if r_sh == 0:
        return "", Finding(where, "exit_0_without_the_workload", "rocprofv3 exited 0 but the workload did not run")
    if r_sh is None or crashed(r_sh) or r_sh in TIME_LIMIT_RCS:
        return "", exit_problem(where, rc, profiled=True, text=log)
    if named:
        return "", None
    if iv == 4294967296 and ERROR_LINE.search(log):
        return "", Finding(where, "interval_truncated_to_32_bits", judge_huge(name, iv, False, samples, 0), KNOWN)
    if iv == 4294967296:
        return "", Finding(where, "refused_without_a_message", f"exit {r_sh} before the workload, nothing printed")
    return "", None


def kill_outcome(r: dict) -> tuple[str, Finding | None]:
    """(INFRA_ERROR reason or '', finding of the start-up after the SIGKILL or None) of the kill step's driver result
    (not stuck)."""
    missing = [k for k in KILL_KEYS if k not in r]
    if missing:
        return f"kill10s: the driver gave no start-up result ({', '.join(missing)} missing)", None
    before = exit_problem("kill10s_start_before", r["start_before_rc"], profiled=False, text=r.get("start_before_out"))
    if before:
        return str(before), None
    after = exit_problem("kill10s_start_after", r["start_after_rc"], profiled=True, text=r.get("start_after_out"))
    return "", after if isinstance(after, Finding) else None


def run(ctx: CaseContext) -> Verdict:  # noqa: C901 - the script's steps in order
    hw = ctx.hw()
    if hw.get("avail_ok") is False:
        return Verdict(INFRA_ERROR, reason=f"rocprofv3-avail failed ({hw.get('avail_error')})")
    if not supports("pcs_host_trap", hw):
        return Verdict(UNSUPPORTED, reason=f"host-trap PC sampling not supported on {hw.get('gfx')}")
    avail = ctx.facts().get("rocprofv3_avail") or ""
    if not avail:
        return missing_tool("rocprofv3-avail", rock=True, detail=f"no {ctx.node.rock_dir}/bin/rocprofv3-avail")
    exe = ctx.binaries["opt_app"]
    info = ctx.run([avail, "info", "--pc-sampling"], cwd=ctx.work, timeout=120, no_core=False, label="avail")
    gpu = (ctx.facts().get("rocr_visible_devices") or "0").split(",")[0]
    rng = host_trap_range(info.output, gpu)
    if not rng:
        return Verdict(UNSUPPORTED, reason="no host_trap time configuration in rocprofv3-avail")
    lo, hi = rng
    short, long_ = intervals(lo, hi)
    ivs = [short] if long_ == short else [short, long_]

    def pcs_run(name: str, iv: int, timeout: float):
        d = ctx.path(name)
        rr = ctx.run(
            [
                ctx.rocprofv3,
                *PCS,
                "--pc-sampling-interval",
                str(iv),
                "-f",
                "csv",
                "-d",
                d,
                "-o",
                "run",
                "--",
                exe,
                "long",
            ],
            cwd=ctx.work,
            timeout=timeout,
            label=name,
        )
        return d, rr

    samples, wall, rcs, outs = {}, {}, {}, []
    for iv in ivs:
        d, rr = pcs_run(f"i{iv}", iv, 600)
        rcs[iv] = rr.rc
        v = opt_app_ok(ctx, rr.output, f"i{iv}", ["long"])
        if v:
            return v
        wall[iv], samples[iv] = rr.duration, int(records(ctx, d).get("csv", {}).get("pc_sample", 0))
        outs.append(rr.output)
        ctx.log(f"interval_us={iv} rc={rr.rc} samples={samples[iv]} wall_s={wall[iv]}")
        ctx.rm(d)
    lost = lost_samples(outs)
    ev: dict = {"supported_us": f"{lo:g}..{hi:g}", "lost_samples_printed": lost}
    for iv in ivs:
        ev[f"samples_{iv}us"], ev[f"rc_{iv}us"] = samples[iv], rcs[iv]
    for iv in ivs:
        if rcs[iv] != 0:
            return Verdict.from_findings(
                [Finding(f"i{iv}", "supported_interval_refused", f"rc {rcs[iv]}")], evidence=ev
            )
    findings, metrics = [], {}
    status, note = judge_rates(ivs, samples, lost)
    if len(ivs) == 2 and samples[ivs[1]]:
        ratio = samples[ivs[0]] / samples[ivs[1]]
        ev["sample_ratio"] = round(ratio, 2)
        ev["share_of_ideal_ratio"] = round(ratio / (ivs[1] / ivs[0]), 2)
        metrics["pcs_host_trap_sample_ratio"] = round(ratio, 2)
    if note:
        ev["delivery_note"] = note
    if status != PASS:
        findings.append(Finding("", "delivery", note))
    checked = False
    if hi >= 5000000:
        d, rr = pcs_run("stop5s", 5000000, 120)
        v = opt_app_ok(ctx, rr.output, "stop5s", ["long"])
        if v:
            return v
        if rr.rc != 0:
            findings.append(Finding("stop5s", "run_failed_at_a_5s_interval", f"rc {rr.rc}"))
        ref = ivs[-1]
        late = round(rr.duration - wall[ref], 1)
        ctx.log(f"stop latency: wall_s={rr.duration} at 5 s interval, {wall[ref]} at {ref} us, late_s={late}")
        checked = True
        ev["exit_late_s_at_5s_interval"] = late
        if late > 2:
            findings.append(Finding("stop5s", "process_exit_waits_for_the_sampling_interval", f"{late} s late", KNOWN))
        ctx.rm(d)
    driver = ctx.staged_path(DRIVERS, "pcs_kill_driver.py")
    if hi >= 10000000:
        others, state = wait_idle(ctx, 15)
        ev["idle_check_kill"] = state
        if not others:
            d = ctx.path("kill10s")
            _, r = ctx.node.python_script(
                driver,
                ["kill", "--rocprofv3", ctx.rocprofv3, "--app", exe, "--dir", d],
                timeout=1500,
                label="kill10s",
                cwd=ctx.work,
            )
            v = opt_app_ok(ctx, r.get("start_before_out", ""), "start_before")
            if v:
                return v
            if r.get("stuck"):
                ev["dirty_node"] = f"pid {r.get('pid')} state {r.get('state')} still alive after SIGKILL"
                findings.append(
                    Finding(
                        "kill10s",
                        "sampled_process_alive_60s_after_sigkill",
                        f"pid {r.get('pid')} state {r.get('state')} {r.get('stack', '')}",
                    )
                )
                return Verdict.from_findings(findings, evidence=ev, metrics=metrics).mark_checked(KNOWN)
            wait_idle(ctx, 30)
            infra, after = kill_outcome(r)
            if infra:
                return Verdict(INFRA_ERROR, reason=infra, evidence=ev)
            if after:
                findings.append(after)
            checked = True
            stall = round(float(r["start_after_s"]) - float(r["start_before_s"]), 1)
            ctx.log(
                f"new GPU process after SIGKILL of a 10 s-interval session: start_s={r['start_after_s']} "
                f"(before: {r['start_before_s']}), stall_s={stall}"
            )
            ev["new_process_stall_s_after_kill"] = stall
            if stall > 2:
                findings.append(
                    Finding("kill10s", "new_gpu_processes_stall_after_kill_during_a_long_interval", f"{stall} s", KNOWN)
                )
            ctx.rm(d)
        else:
            ev["kill_check"] = f"skipped(other_gpu_processes={others})"
    if os.environ.get(HUGE_ENV, "1") == "1" and hi >= 4294968296:
        others, state = wait_idle(ctx, 30)
        if others:
            ev["huge_interval_check"] = f"skipped(other_gpu_processes={others})"
        else:
            for name, iv in HUGE:
                d = ctx.path(f"iv_{name}")
                _, r = ctx.node.python_script(
                    driver,
                    ["huge", "--rocprofv3", ctx.rocprofv3, "--app", exe, "--dir", d, "--interval", str(iv)],
                    timeout=600,
                    label=f"iv_{name}",
                    cwd=ctx.work,
                )
                checked = True
                if r.get("stuck"):
                    ev["dirty_node"] = f"pid {r.get('pid')} state {r.get('state')} still alive after SIGKILL"
                    findings.append(
                        Finding(
                            f"iv_{name}",
                            "process_unkillable_at_a_huge_interval",
                            f"pid {r.get('pid')} state {r.get('state')} {r.get('stack', '')}",
                            KNOWN,
                        )
                    )
                    break
                s = int(records(ctx, d).get("csv", {}).get("pc_sample", 0))
                log = r.get("log", "")
                started = bool(re.search(r"^EXPECT", log, re.M))
                named = sum(1 for line in log.splitlines() if NAMED.search(line))
                ctx.log(
                    f"interval_us={iv} rc={r.get('rc')} killed={r.get('killed')} workload_started={int(started)} "
                    f"samples={s} wall_s={r.get('wall_s')} refusal_names_the_interval={named}"
                )
                ev[f"samples_{name}us"], ev[f"rc_{name}us"] = s, r.get("rc")
                ctx.rm(d)
                infra, f = huge_outcome(name, iv, r, s)
                if infra:
                    return Verdict(INFRA_ERROR, reason=infra, evidence=ev)
                if f:
                    findings.append(f)
            left, _ = wait_idle(ctx, 15)
            if left:
                ev["gpu_processes_after_huge_intervals"] = left
    v = Verdict.from_findings(findings, evidence=ev, metrics=metrics)
    if checked:
        v.mark_checked(KNOWN)
    elif hi < 5000000:
        v.mark_not_applicable(KNOWN, f"host-trap maximum interval {hi:g} us is below the 5 s the checks need")
    return v
