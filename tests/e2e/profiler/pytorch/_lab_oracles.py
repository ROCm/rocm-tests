# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Oracles of the PyTorch and vLLM lab cases: (verdict, evidence) from the output of ``drivers/lab_torch.py``.

Verdicts: PASS, FAIL, INCONCLUSIVE, SKIP_UNSUPPORTED, INFRA_ERROR. A FAIL may carry ``known`` (a key of the sub-area's
known-defect table) or ``new`` (what failed that is not a known defect); ``_lab.to_verdict`` turns the result into the
test's verdict. Each function is a pure function of the driver's output.
"""

from __future__ import annotations

import collections
import json
import re
import statistics

from tests.e2e.profiler import _rounds as rounds

KV = re.compile(r"([A-Za-z_][\w.\-]*)=(\[[^\]]*\]|'[^']*'|\S+)")


def kv(line: str) -> dict:
    d: dict = {}
    for k, v in KV.findall(line):
        v = v.strip("'")
        try:
            d[k] = int(v)
        except ValueError:
            try:
                d[k] = float(v.rstrip("%s"))
            except ValueError:
                d[k] = v
    return d


def rows(text: str, prefix: str) -> list[tuple[str, dict]]:
    return [(ln, kv(ln)) for ln in text.splitlines() if ln.startswith(prefix)]


def med(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return statistics.median(xs) if xs else None


def none_found(what):
    return "INFRA_ERROR", {"reason": f"no_{what}_lines_in_output"}


# ----------------------------------------------------------------------------- torch.profiler configs
def tprof_table(text):
    """{(config, workload): (median_ms, vs_plain_pct, gpu_events)} from the tprof summary."""
    res, wl = {}, None
    for ln in text.splitlines():
        m = re.match(r"== workload (\w+)", ln)
        if m:
            wl = m.group(1)
            continue
        m = re.match(r"(\w+)\s+runs=\d+ median_ms=([\d.]+) vs_plain=([+\-][\d.]+)% gpu_events=\[([^\]]*)\]", ln)
        if m and wl:
            ev = [int(x) for x in re.findall(r"\d+", m.group(4))]
            res[(m.group(1), wl)] = (float(m.group(2)), float(m.group(3)), ev)
    return res


def tprof_spread(text, cfg, wl):
    """Run-to-run spread (100 * (max / min - 1)) of (config, workload) from the summary, 0.0 when not printed."""
    sec = re.search(rf"^== workload {wl}\b(.*?)(?=^== workload |\Z)", text, re.M | re.S)
    m = re.search(rf"^{cfg}\s+runs=\d+ .* spread_pct=([\d.]+)", sec.group(1) if sec else "", re.M)
    return float(m.group(1)) if m else 0.0


TPROF_RUN = re.compile(r"^tprof_run round=(\d+) name=(\S+) wl=(\S+) median_ms=(\S+) steps_ms=(\S*)", re.M)


def tprof_runs(text, wl="train"):
    """Every run of workload *wl* from the driver's ``tprof_run`` lines: [{mode (config name), round, median_ms,
    steps_ms}] for the area's paired-round intervals (``_rounds``)."""
    return [
        {"mode": n, "round": int(r), "median_ms": m, "steps_ms": st, "rc": 0 if m not in ("None", "") else 1}
        for r, n, w, m, st in TPROF_RUN.findall(text)
        if w == wl
    ]


def ci_verdict(name, c):
    """(verdict, evidence fields) of one ``_rounds.evaluate`` comparison: PASS (ok), FAIL (over), INCONCLUSIVE."""
    ev = {"pct": c.get("point"), "ci_low_pct": c.get("lo"), "ci_high_pct": c.get("hi"), "rounds": c.get("rounds")}
    st = c.get("state")
    if st == "ok":
        return "PASS", ev
    if st == "over":
        return "FAIL", dict(ev, new=f"{name}_{round(c['point'], 2)}pct_over_the_{c.get('limit')}pct_limit")
    return "INCONCLUSIVE", dict(ev, reason=f"{name}: {c.get('text')}")


def gate(pct, limit, spread):
    """PASS within the limit, INCONCLUSIVE within limit + the unprofiled runs' spread, else FAIL."""
    if pct <= limit:
        return "PASS"
    return "INCONCLUSIVE" if pct <= limit + spread else "FAIL"


def tprof_failed(text, cfg, wl):
    """Rounds of (config, workload) whose process failed or printed no result ('tprof_failed' lines)."""
    m = re.search(rf"^tprof_failed name={cfg} workload={wl} failed=(\d+)", text, re.M)
    return int(m.group(1)) if m else 0


def single(text, cfg):
    m = re.search(rf"^single TPROF (\{{.*\"config\": \"{cfg}\".*\}})$", text, re.M)
    if not m:
        return {}
    try:
        return json.loads(m.group(1))
    except ValueError:
        return {}


# torch.profiler over every step of the run (not a window): the whole-run limit, not the 15% window limit
WHOLE_RUN_LIMIT = 5.0


def tp(cfg, wl="train", limit=None, need_events=False):
    """torch.profiler config *cfg* on workload *wl*: rounds that failed, GPU events when needed, and the step cost
    against *limit* (Student-t interval on the paired per-round ratios of the runs' median steps, ``_rounds``); without
    a limit, a measurement."""

    def f(text):
        t = tprof_table(text)
        if not t:
            return none_found("tprof_summary")
        if tprof_failed(text, "none", wl):
            return "INFRA_ERROR", {"reason": f"runs_without_the_profiler_failed:{tprof_failed(text, 'none', wl)}"}
        x, nf = t.get((cfg, wl)), tprof_failed(text, cfg, wl)
        if nf:
            return "FAIL", {"reason": f"torch.profiler_runs_failed:{nf}", "median_ms": x[0] if x else None}
        if not x:
            return "INFRA_ERROR", {"reason": f"no_row_{cfg}_{wl}"}
        ms, pct, evs = x
        ev = {"median_ms": ms, "vs_plain_pct": pct, "gpu_events": max(evs) if evs else 0}
        if need_events and not (evs and max(evs) > 0):
            return "FAIL", dict(ev, reason="torch.profiler_recorded_no_gpu_events")
        if limit is not None:
            c = rounds.evaluate(tprof_runs(text, wl), "none", cfg, "median_ms", limit, steps_key="steps_ms")
            v, cev = ci_verdict(f"torch.profiler_{cfg}_step_cost", c)
            return v, dict(ev, limit_pct=limit, **cev)
        return "PASS", dict(ev, kind="measurement")

    return f


def failed_rounds(text, cfg):
    """(verdict, evidence) when the baseline or the config's rounds failed, else None."""
    if tprof_failed(text, "none", "train"):
        return "INFRA_ERROR", {"reason": "runs_without_the_profiler_failed"}
    if tprof_failed(text, cfg, "train"):
        return "FAIL", {"reason": f"torch.profiler_runs_failed:{tprof_failed(text, cfg, 'train')}"}
    return None


def t05(text):
    if failed_rounds(text, "export"):
        return failed_rounds(text, "export")
    vals = {}
    for x in ("export_s", "trace_mb"):
        m = re.search(rf"^export {x} \[([^\]]*)\]", text, re.M)
        nums = sorted(float(v) for v in re.findall(r"[\d.]+", m.group(1))) if m else []
        if not nums:
            return "INFRA_ERROR", {"reason": f"no_{x}_values"}
        vals[f"{x}_median"] = nums[len(nums) // 2]
    x = tprof_table(text).get(("export", "train"))
    return "PASS", dict(vals, step_ms=x[0] if x else "NA", kind="measurement")


def t17(text):
    """ROCPROFILER_REGISTER_ENABLED=0 is the documented switch that disables rocprofiler-register, so no SDK tool,
    Kineto included, gets the runtime tables: torch.profiler records no GPU activity. A control: GPU events under the
    switch mean it did not work."""
    v, ev = tp("cuda_noreg")(text)
    if v != "PASS":
        return v, ev
    if ev.get("gpu_events"):
        return "FAIL", dict(ev, reason="ROCPROFILER_REGISTER_ENABLED=0_did_not_disable_the_SDK", kind="control")
    return "PASS", dict(ev, kind="control(0_GPU_events_expected:documented_switch)")


# t04's torch.profiler schedule (wait 5, warm-up 2, active 5, repeat 3) over 40 steps: step i is active when i % 12 >= 7
T04_ACTIVE = [i for i in range(40) if i % 12 >= 7 and i < 36]
T04_FIRST_WAIT = list(range(5))
T04_AFTER = 12  # the first step after the first active block (the next cycle's 5 wait steps follow)


def t04(text):
    """The area's window rules (``_rounds``) on a torch.profiler schedule window (wait 5, warm-up 2, active 5, repeat
    3), against the same step numbers of the unprofiled runs: the active steps within the torch.profiler window limit
    (15%), the wait steps before the first window within 1%, recovery after the first active block within the next
    cycle's 5 wait steps (their median within 1%), and the stall at the window's start and stop (the slower of its first
    and last active step) at most one unprofiled median step. PASS when every interval's upper end is within its limit,
    FAIL when a lower end is above it (the first failing rule names the finding), else INCONCLUSIVE."""
    if failed_rounds(text, "schedule"):
        return failed_rounds(text, "schedule")
    runs = [j for j in tprof_runs(text) if j["mode"] in ("none", "schedule")]
    if not any(j["mode"] == "schedule" for j in runs) or not any(j["mode"] == "none" for j in runs):
        return none_found("schedule")
    inside = rounds.evaluate(
        runs, "none", "schedule", "", rounds.TPROF_WINDOW_LIMIT, steps_key="steps_ms", part=T04_ACTIVE
    )
    before = rounds.evaluate(
        runs, "none", "schedule", "", rounds.OUTSIDE_LIMIT, steps_key="steps_ms", part=T04_FIRST_WAIT
    )
    ps = [rounds.steps_of(j["steps_ms"])[: T04_AFTER + rounds.RECOVERY_WINDOW] for j in runs if j["mode"] == "schedule"]
    bs = [rounds.steps_of(j["steps_ms"])[: T04_AFTER + rounds.RECOVERY_WINDOW] for j in runs if j["mode"] == "none"]
    rec = rounds.recovery(ps, bs, T04_AFTER, limit_steps=0)
    st = rounds.stall(ps, bs, 7, 11)
    ev = {
        "active_steps_pct": inside["point"],
        "active_ci": [inside["lo"], inside["hi"]],
        "before_pct": before["point"],
        "before_ci": [before["lo"], before["hi"]],
        "recovery_steps": rec["steps"],
        "recovery_self_steps": rec["self_steps"],
        "stall_ms": st["stall_ms"],
        "baseline_step_ms": st["base_step_ms"],
        "rounds": inside["rounds"],
        "limit_pct": rounds.TPROF_WINDOW_LIMIT,
    }
    comps = (
        ("schedule_window_active_steps", inside),
        ("schedule_wait_steps_before_the_window", before),
        ("schedule_recovery_after_the_window", {"state": rec["state"], "text": f"steps {rec['steps']}", "limit": 1}),
        ("schedule_window_start_stop_stall", {"state": st["state"], "text": f"{st['stall_ms']} ms", "limit": "1 step"}),
    )
    over = [(n, c) for n, c in comps if c["state"] == "over"]
    if over:
        n, c = over[0]
        return "FAIL", dict(ev, new=f"{n}: {c['text']}" + (f" (limit {c['limit']}%)" if n.endswith("steps") else ""))
    open_ = [f"{n}: {c.get('text')}" for n, c in comps if c["state"] != "ok"]
    if open_:
        return "INCONCLUSIVE", dict(ev, reason="; ".join(open_))
    return "PASS", ev


def t_single(cfg, check):
    def f(text):
        j = single(text, cfg)
        if not j:
            return none_found(f"single_{cfg}")
        return check(j)

    return f


def t08_check(j):
    ok = j.get("kernels_linked_to_op") == j.get("kernels") and j.get("kernels")
    return ("PASS" if ok else "FAIL"), {k: j.get(k) for k in ("kernels", "kernels_linked_to_op", "annotation_ranges")}


def t09_check(j):
    ok = (
        j.get("copies_recorded") == j.get("copies_expected")
        and j.get("copies_expected")
        and j.get("bytes") == [4194304]
    )
    return ("PASS" if ok else "FAIL"), {k: j.get(k) for k in ("copies_expected", "copies_recorded", "bytes")}


def t19_check(j):
    return ("PASS" if (j.get("gpu_events") or 0) > 0 else "FAIL"), {
        "gpu_events": j.get("gpu_events"),
        "note": (j.get("note") or "").replace(" ", "_"),
    }


# ----------------------------------------------------------------------------- pt phases
def t06(text):
    r = rows(text, "firstops ")
    if not r:
        return none_found("firstops")

    def ms(reg, op):
        vals = []
        for ln, _ in r:
            if f"register={reg}" in ln:
                m = re.search(rf"op={op}=ms=([\d.]+)", ln)
                if m:
                    vals.append(float(m.group(1)))
        return med(vals)

    ev = {f"{op}_ms_default": ms("default", op) for op in ("matmul_fp16", "softmax_layernorm")}
    ev |= {f"{op}_ms_sdk_off": ms("off", op) for op in ("matmul_fp16", "softmax_layernorm")}
    return "PASS", dict(ev, kind="measurement")


def t10(text):
    """torch.profiler alone (the control) must record GPU events; then it must also record them under rocprofv3."""
    m = re.findall(r"kineto under rocprofv3 (\S+): \"kineto_gpu_events\": (\d+) rocprofv3_kernel_rows=(\d+)", text)
    alone = re.search(r"kineto alone: \"kineto_gpu_events\": (\d+)", text)
    if not m:
        return none_found("kineto")
    ev = {f"kineto_events_under_{o}": int(e) for o, e, n in m} | {
        "rocprofv3_rows": m[0][2],
        "kineto_events_alone": int(alone.group(1)) if alone else None,
    }
    if not alone or int(alone.group(1)) == 0:
        return "INFRA_ERROR", dict(ev, reason="torch.profiler_alone_recorded_no_GPU_events")
    missing = {"--kernel-trace", "--sys-trace"} - {o for o, e, n in m}
    if missing:
        return "INFRA_ERROR", dict(ev, reason="no_result_under:" + ",".join(sorted(missing)))
    return ("PASS" if all(int(e) > 0 for o, e, n in m) else "FAIL"), ev


def mp05(text):
    """Forkserver children under rocprofv3 --kernel-trace must exit 0. Control: the same command without rocprofv3
    (its children must exit 0, else INFRA_ERROR). Known only with the defect's signature: the parent exits 0 and every
    failed child exited 1 with the TypeError raised in signal.signal (one per failed child); any other failure is new.
    """
    ctl = re.search(r"^child-plain method=forkserver rc=(\d+) exitcodes=(\S+) errors=(\d+)", text, re.M)
    m = re.search(r"child-rocprofv3 method=forkserver rc=(\d+) (.*?) errors=(\d+)(?: signal_typeerror=(\d+))?", text)
    if not m:
        return none_found("child-rocprofv3_forkserver")
    if not ctl:
        return none_found("child-plain_forkserver")
    codes = re.findall(r"exitcode=(-?\d+)", m.group(2))
    sig = int(m.group(4) or 0)
    ev = {
        "child_exitcodes": ",".join(codes) or "none",
        "errors": m.group(3),
        "signal_typeerror": sig,
        "control_rc": ctl.group(1),
        "control_exitcodes": ctl.group(2),
    }
    if ctl.group(1) != "0" or ctl.group(3) != "0" or set(ctl.group(2).split(",")) != {"0"}:
        return "INFRA_ERROR", dict(ev, reason="forkserver_children_fail_without_the_profiler")
    if m.group(1) == "0" and m.group(3) == "0" and codes and all(c == "0" for c in codes):
        return "PASS", ev
    failed = [c for c in codes if c != "0"]
    if m.group(1) == "0" and failed and all(c == "1" for c in failed) and sig >= len(failed):
        return "FAIL", dict(ev, known="forkserver_workers_crash")
    return "FAIL", dict(ev, new=f"forkserver_run_failed_without_the_known_signature(rc={m.group(1)})")


def mp07(text):
    """Children spawned after the parent used the GPU; control: the same children when the parent did not."""
    m = re.search(r"child-tprof method=spawn parent_init=1: (.*)", text)
    c = re.search(r"child-tprof method=spawn parent_init=0: (.*)", text)
    if not m:
        return none_found("child-tprof_spawn")
    evs = [int(x) for x in re.findall(r"kineto_gpu_events=(\d+)", m.group(1))]
    ctl = [int(x) for x in re.findall(r"kineto_gpu_events=(\d+)", c.group(1))] if c else []
    ev = {
        "child_gpu_events": ",".join(map(str, evs)) or "none",
        "control_child_gpu_events": ",".join(map(str, ctl)) or "none",
    }
    if not ctl or min(ctl) == 0:
        return "INFRA_ERROR", dict(ev, reason="control_children_record_no_GPU_events")
    if not evs:
        return "INFRA_ERROR", dict(ev, reason="spawned_children_printed_no_result")
    return ("PASS" if min(evs) > 0 else "FAIL"), ev


def g02(text):
    """Graph sessions without a stop delay (several processes) and with a 20 ms delay before the stop. A short no-delay
    session that lost at most one replay's kernels is the known stop/flush race (Kineto in torch 2.15 flushes once);
    loss with the delay, a larger loss, or a short eager session beyond that race is new."""
    m = re.findall(
        r"TORCH_GRAPH mode=(graph|eager) nodes=(\d+) replays=\d+ expected=(\d+) got=(\d+)(?: delay_ms=(\d+))?", text
    )
    if not m:
        return none_found("TORCH_GRAPH")
    sess = collections.defaultdict(lambda: [0, 0])
    race, new = [], []
    for mode, n, e, g, d in m:
        n, e, g, d = int(n), int(e), int(g), int(d or 0)
        key = f"{mode}_{n}" + ("_delay" if d else "")
        sess[key][1] += 1
        if g == e:
            continue
        sess[key][0] += 1
        item = f"{key}:{g}/{e}"
        (race if mode == "graph" and not d and 0 <= e - g <= n else new).append(item)
    ev = {f"short_{k}": f"{s}/{t}" for k, (s, t) in sorted(sess.items()) if s or k.startswith("graph_")}
    ev["sessions"] = len(m)
    if new:
        ev["new"] = ",".join(new[:6])
    if race:
        ev["known"] = "tprof_graph_last_replay_lost"
        ev["lost_last_replay"] = ",".join(race[:6])
    return ("PASS" if not race and not new else "FAIL"), ev


def s04(text):
    r = re.findall(r"faults (\S+) SUMMARY: faults=(\d+) runs=(\d+)", text)
    if not r:
        return none_found("faults_SUMMARY")
    ev = {f"faults_{t}": f"{f}/{n}" for t, f, n in r}
    if any(t == "none" and int(f) > 0 for t, f, n in r):
        return "INFRA_ERROR", dict(ev, reason="unprofiled_control_runs_fail(see_fault_none_run*.log)")
    return ("FAIL" if any(int(f) for t, f, n in r) else "PASS"), ev


def mp09(text):
    """Judged: one counter group on every rank exits 0 and every rank's step-0 loss equals the unprofiled baseline's
    (same seed and input). Several groups in a distributed job are a documented limitation, so those cases are only
    recorded: application replay re-runs each rank's process once per group, so a re-run rank cannot rejoin the job,
    and kernel replay is single-process, unsafe for collectives."""
    r = rows(text, "ddp ")
    if not r:
        return none_found("ddp")
    loss = {ln.split()[1]: dict(re.findall(r"(rank\d+) step 0 loss ([\d.]+)", ln)) for ln, d in r}
    rc = {ln.split()[1]: d.get("rc") for ln, d in r}
    ref = set(loss.get("baseline", {}).values())
    if rc.get("baseline") != 0 or len(ref) != 1:
        return "INFRA_ERROR", {"reason": "unprofiled_baseline_failed_or_ranks_disagree", "cases": len(r)}
    if "all_1group" not in rc:
        return "INFRA_ERROR", {"reason": "one_group_case_missing", "cases": len(r)}

    def outcome(name):
        if rc[name] in (124, 137):
            return "killed_at_time_limit"
        if rc[name] != 0:
            return f"rc={rc[name]}"
        if len(loss[name]) < len(loss["baseline"]):
            return "loss_missing"
        return "wrong_loss" if set(loss[name].values()) - ref else "ok"

    ev = {
        "cases": len(r),
        "all_1group": outcome("all_1group"),
        "documented_limitation": ",".join(f"{n}={outcome(n)}" for n in rc if n not in ("baseline", "all_1group"))
        or "-",
    }
    return ("PASS" if ev["all_1group"] == "ok" else "FAIL"), ev


# ----------------------------------------------------------------------------- batch phases
def i11(text):
    libs = re.findall(r"(lib(?:amdhip64|hsa-runtime64|rocprofiler[\w-]*|roctx64|roctracer64)\S*)", text)
    return ("PASS" if libs else "INFRA_ERROR"), {"libraries": len(set(libs)), "kind": "measurement"}


def p12(text):
    r = re.findall(r"carveout mode=(\S+) \| (.*)", text)
    if not r:
        return none_found("carveout")
    ratio = {m: float(x.group(1)) for m, ln in r for x in [re.search(r"CARVE ratio matmul=([\d.]+)", ln)] if x}
    base = ratio.get("none")
    if base is None:
        return "INFRA_ERROR", {"reason": "carve-out_probe_gave_no_ratio_without_a_profiler"}
    if base < 1.05:
        return "SKIP_UNSUPPORTED", {"reason": "carve-out_has_no_effect_without_a_profiler", "ratio_none": base}
    effect = {m: v - 1 for m, v in ratio.items()}
    bad = [m for m, e in effect.items() if m != "none" and e < (base - 1) / 2]
    bad += [m for m, ln in r if m not in ratio]  # the profiled run printed no ratio (failed)
    return ("PASS" if not bad else "FAIL"), {f"slowdown_{m.strip('-')}": round(v, 2) for m, v in ratio.items()} | {
        "lost_in": ",".join(b.strip("-") for b in bad) or "-"
    }


# rocprofv3's refusal when the target has no attach thread, or the thread count the driver printed
NO_ATTACH_THREAD = re.compile(
    r"'rocp-bg-attach' thread not found|Could not find 'rocp-bg-attach' thread|attach_thread=0\b"
)


def at06(text):
    """Attach to a PyTorch process started with ROCP_TOOL_ATTACH=1. A refusal is the known defect only when the
    process has no rocp-bg-attach thread (Kineto exports rocprofiler_configure, which rocprofiler-register takes as an
    active tool, so the attach listener never starts)."""
    m = re.search(r"at06 attach rc=(\d+) kernels=(\d+)", text) or re.search(
        r"pytorch_attach.*?rc=(\d+).*?kernels=(\d+)", text
    )
    if not m:
        return none_found("at06")
    ctl = re.search(r"^at06 noattach target_rc=(-?\d+) .*?steps=(\d+)", text, re.M)
    ev = {"attach_rc": m.group(1), "kernels": m.group(2)}
    if ctl and (ctl.group(1) != "0" or ctl.group(2) == "0"):
        return "INFRA_ERROR", dict(ev, reason="target_fails_without_attach", control_rc=ctl.group(1))
    if m.group(1) == "0" and int(m.group(2)) > 0:
        return "PASS", ev
    if NO_ATTACH_THREAD.search(text):
        return "FAIL", dict(
            ev, known="pytorch_no_attach_thread", reason="no_rocp-bg-attach_thread_in_the_PyTorch_process"
        )
    return "FAIL", dict(ev, new="attach_failed_with_an_attach_thread_or_unknown")


# ----------------------------------------------------------------------------- collectives, one process per GPU
C1B_LIMIT = 5.0


def c1b_bandwidth(runs):
    """(evidence, over, band) of each profiled mode's bus bandwidth against the unprofiled runs at the larger half of
    the message sizes: the rate metric (unprofiled / profiled - 1) with its Student-t interval on the paired per-round
    ratios (``_rounds``) against C1B_LIMIT; runs: [{"mode", "round", "bw": [busbw per size]}] (run0, the warm-up,
    excluded)."""
    base = [x for x in runs if x["mode"] == "none"]
    nb = min((len(x["bw"]) for x in base), default=0)
    ev: dict = {"rounds": max((x["round"] for x in runs), default=0)}
    bad, band = [], []
    for m in sorted({x["mode"] for x in runs} - {"none"}):
        mr = [x for x in runs if x["mode"] == m]
        n = min([nb, *(len(x["bw"]) for x in mr)])
        worst = None
        for i in list(range(n))[n // 2 :]:
            jobs = [{"mode": x["mode"], "round": x["round"], "v": x["bw"][i]} for x in base + mr]
            c = rounds.evaluate(jobs, "none", m, "v", C1B_LIMIT, kind="rate")
            if worst is None or (c["point"] is not None and (worst["point"] is None or c["point"] > worst["point"])):
                worst = c
            if c["state"] == "over" and m not in bad:
                bad.append(m)
            elif c["state"] in ("band", "invalid") and m not in band:
                band.append(m)
        if worst:
            ev[f"{m}_worst_rate_overhead_large_pct"] = worst["point"]
            ev[f"{m}_worst_ci_large"] = f"{worst['lo']}..{worst['hi']}"
    band = [m for m in band if m not in bad]
    return dict(ev, over_5pct=",".join(bad) or "-", interval_straddles=",".join(band) or "-"), bad, band


def c1b(hang_check=False):  # noqa: C901 - exit codes, rounds, trace rows, then the bandwidth
    """hang_check: every job exits. Otherwise every run must exit 0 (an unprofiled run that fails is INFRA_ERROR, a
    profiled one ``run_failed``, also when it printed bandwidth values first) and every profiled mode needs MIN_ROUNDS
    rounds with values; then bus bandwidth per message size at the larger half of the sizes: each profiled mode within
    5% of unprofiled (rate metric, Student-t interval on the paired per-round ratios after a discarded warm-up run):
    FAIL when the interval lies above it at any size, INCONCLUSIVE when it straddles it; every profiled run must have
    written trace rows."""

    def f(text):  # noqa: C901 - one rule after the other, as in the docstring
        r = rows(text, "c1b mode=")
        if not r:
            return none_found("c1b")
        if hang_check:
            hung = [f"{d['mode']}" for ln, d in r if d.get("rc") not in (0, None)]
            return ("PASS" if not hung else "FAIL"), {"runs": len(r), "hung_or_failed": ",".join(hung) or "-"}
        runs, failed, modes = [], [], set()
        for ln, d in r:
            m = re.search(r"\brun(\d+)\b", ln)
            rnd = int(m.group(1)) if m else -1
            modes.add(d["mode"])
            if d.get("rc") != 0:
                failed.append((d["mode"], rnd, d.get("rc")))
                continue
            v = [float(x) for x in re.findall(r"\b\d+:([\d.]+)", ln)]
            if v and rnd > 0:
                runs.append({"mode": d["mode"], "round": rnd, "bw": v})
        base_failed = [f"run{n}(rc={rc})" for mode, n, rc in failed if mode == "none"]
        if base_failed:
            return "INFRA_ERROR", {"reason": "unprofiled_runs_failed:" + ",".join(base_failed)}
        if not any(x["mode"] == "none" for x in runs):
            return "INFRA_ERROR", {"reason": "no_baseline"}
        new = [f"run_failed:{mode}_run{n}(rc={rc})" for mode, n, rc in failed]
        for mode in sorted(modes - {"none"}):
            n = len({x["round"] for x in runs if x["mode"] == mode})
            if n < rounds.MIN_ROUNDS:
                new.append(f"too_few_rounds_with_values:{mode}({n})")
        empty = sorted(
            {d["mode"] for ln, d in r if d["mode"] != "none" and d.get("rc") == 0 and d.get("trace_rows", 1) == 0}
        )
        if empty:
            new.append("no_trace_rows_under:" + ",".join(empty))
        ev, bad, band = c1b_bandwidth(runs)
        if bad:
            new.append("bus_bandwidth_cost_over_5pct_under:" + ",".join(bad))
        if new:
            return "FAIL", dict(ev, new=";".join(new))
        if bad:
            return "FAIL", dict(ev, new="bus_bandwidth_cost_over_5pct_under:" + ",".join(bad))
        if band:
            return "INCONCLUSIVE", dict(ev, reason="interval_straddles_the_5pct_limit:" + ",".join(band))
        return "PASS", ev

    return f


# ----------------------------------------------------------------------------- vLLM
def vllm(part):
    def f(text):
        r = rows(text, "vllm ")
        if not r:
            return none_found("vllm")
        plain = next((d for ln, d in r if ln.startswith("vllm plain ")), {})
        if plain.get("rc") != 0 or "VLLM_GEN" not in next((ln for ln, d in r if ln.startswith("vllm plain ")), ""):
            return "INFRA_ERROR", {"reason": "vLLM_does_not_generate_without_a_profiler", "plain_rc": plain.get("rc")}
        if part == "s09":
            ln = next((ln for ln, d in r if ln.startswith("vllm cycles20")), "")
            d = kv(ln)
            ok = d.get("rc") == 0 and "VLLM_DONE mode=cycles" in ln  # printed after the last of the 20 windows
            return ("PASS" if ok else "FAIL"), {
                "cycles20_rc": d.get("rc"),
                "elapsed": d.get("elapsed"),
                "all_windows_done": "VLLM_DONE mode=cycles" in ln,
            }
        if part == "mp11":
            return mp11(text)
        return "INFRA_ERROR", {}

    return f


def mp11(text):
    def section(tag):  # the lines printed after the run's 'vllm <tag> rc=' line
        sec = re.search(rf"^vllm {tag} rc=.*?$(.*?)(?=^vllm |\Z)", text, re.M | re.S)
        return sec.group(1) if sec else ""

    def trace_kernels(tag):
        return [int(x) for x in re.findall(r"VLLM_TRACE .*?gpu_kernels=(\d+)", section(tag))]

    alone, under = trace_kernels("tprof"), trace_kernels("rpv3_kernel_tprof")
    ev = {
        "engine_trace_gpu_kernels_alone": ",".join(map(str, alone)) or "none",
        "engine_trace_gpu_kernels_under_rocprofv3": ",".join(map(str, under)) or "none",
    }
    bad = [t for t in ("tprof", "rpv3_kernel_tprof") if re.search(r"^VLLM_TRACE .*\bunreadable=", section(t), re.M)]
    if bad and not (under and max(under) > 0 and alone and max(alone) > 0):
        return "INCONCLUSIVE", dict(ev, reason="trace_file_not_valid_JSON_in:" + ",".join(bad))
    if not alone or max(alone) == 0:
        return "INFRA_ERROR", dict(ev, reason="engine_trace_without_rocprofv3_has_no_kernels")
    return ("PASS" if under and max(under) > 0 else "FAIL"), ev


def s10(text):
    """vLLM under --hip-compiler-trace in CSV and rocpd, and with spawned engine workers (control). Each run must exit 0
    after generating. Known: the engine-core process vLLM forks inherits rocprofv3's HIP buffer file and deletes it when
    it ends, so the parent aborts at exit ('mmap failed with errno 22') in CSV and rocpd; spawn avoids it."""
    runs = {
        m.group(1): (int(m.group(2)), int(m.group(3)), int(m.group(4)))
        for m in re.finditer(r"^S10 run=(\w+) rc=(\d+) generated=(\d+) mmap_error=(\d+)", text, re.M)
    }
    if not runs:
        return none_found("S10")
    ev = {f"{k}_rc": rc for k, (rc, g, e) in runs.items()} | {f"{k}_mmap_error": e for k, (rc, g, e) in runs.items()}
    if not runs.get("spawn", (0, 0, 0))[1]:
        return "INFRA_ERROR", dict(ev, reason="vllm_did_not_generate_in_the_spawn_control")
    bad = [k for k, (rc, g, e) in runs.items() if rc != 0 or not g]
    if not bad:
        return "PASS", ev
    if all(runs[k][2] for k in bad) and "spawn" not in bad:
        ev["known"] = "fork_child_buffer"
    else:
        ev["new"] = ",".join(bad)
    return "FAIL", ev


ORACLES = {
    "t01": tp("cpu"),
    "t02": tp("cuda", limit=WHOLE_RUN_LIMIT),
    "t03": tp("shapes"),
    "t05": t05,
    "t16": tp("cuda", wl="tiny"),
    "t17": t17,
    "t04": t04,
    "t08": t_single("attrib", t08_check),
    "t09": t_single("memcpy", t09_check),
    "t19": t_single("toggle", t19_check),
    "t06": t06,
    "t10": t10,
    "mp05": mp05,
    "mp07": mp07,
    "g02": g02,
    "s04": s04,
    "mp09": mp09,
    "i11": i11,
    "p12": p12,
    "at06": at06,
    "com01b": c1b(),
    "s06b": c1b(hang_check=True),
    "s09": vllm("s09"),
    "mp11": vllm("mp11"),
    "s10": s10,
}


def cb09(text):
    """Feature matrix inside the framework environment (compared with the bare-metal feature cases by hand); kernel
    trace must work."""
    r = [ln for ln in text.splitlines() if ln.startswith("feat ")]
    if not r:
        return none_found("feat")
    ok = [ln.split()[1] for ln in r if kv(ln).get("rc") == 0 and "done=True" in ln]
    ev = {
        "configurations": len(r),
        "exit_0_and_done": len(ok),
        "kind": "measurement (compare with bare-metal FC tests)",
    }
    kt = next((ln for ln in r if ln.split()[1] == "kt"), "")
    if not re.search(r"k_compute=1100(?!\d)", kt) or "kt" not in ok:
        return "FAIL", dict(ev, reason="kernel_trace_in_the_container_incomplete", kind="-")
    return "PASS", ev


ORACLES["cb09"] = cb09
