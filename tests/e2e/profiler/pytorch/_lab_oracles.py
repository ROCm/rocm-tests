# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Oracles of the PyTorch and vLLM lab cases: (verdict, evidence) from the output of ``drivers/lab_torch.py``.

Verdicts: PASS, FAIL, INCONCLUSIVE, SKIP_UNSUPPORTED, INFRA_ERROR. A FAIL may carry ``known`` (a key of the sub-area's
known-defect table) or ``new`` (what failed that is not a known defect); ``_lab.to_verdict`` turns the result into the
test's verdict. Each function is a pure function of the driver's output.

Exit status (the area's one rule, ``node_helper.exit_status``): the driver prints rc=<n> for every run (rc=None for a
run it did not start). A profiled run that does not exit 0 is a finding (``run_failed`` / ``hung`` /
``no_exit_status``), also when it printed its result first; a known-defect key only on that defect's own signature.
An unprofiled (control) run that fails is INFRA_ERROR. A profiled run that exited 0 and printed no result is a FAIL
(``printed_no_result``), not INFRA_ERROR.
"""

from __future__ import annotations

import json
import re
import statistics

from tests.common.profiler.node_helper.exit_status import TIME_LIMIT_RCS, crash_blocks, judge_exit
from tests.e2e.profiler import _rounds as rounds
from tests.e2e.profiler.fidelity._graph_check import graph_check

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


def rc_value(v) -> int | None:
    """An rc=<v> value as printed: an int, None for 'None' (the run was not started) or anything else."""
    if isinstance(v, int):
        return v
    try:
        return int(str(v))
    except ValueError:
        return None


def exit_fail(where: str, rc, profiled: bool = True, text: str = "", known=()) -> str | None:
    """'' when the run exited 0; else the label of the failed check: '<check>:<where>(rc=<rc>)' (a control run's check
    starts with 'control_'). *known* as in ``judge_exit``: a matching signature appends '[<key>]'."""
    c = judge_exit(rc_value(rc), profiled=profiled, where=where, text=text, known=known)
    if c is None:
        return None
    return f"{c.check}:{where}(rc={rc})" + (f"[{c.known}]" if c.known else "")


def with_new(v: str, ev: dict, items) -> tuple[str, dict]:
    """(FAIL, ev with *items* added to ``new``) when there are items; else (v, ev). An untagged FAIL keeps its reason as
    a new item, so the reason is not lost when other items are added."""
    items = [x for x in items if x]
    if not items:
        return v, ev
    new = [ev["new"]] if ev.get("new") else []
    if v == "FAIL" and not ev.get("new") and not ev.get("known") and ev.get("reason"):
        new.append(str(ev["reason"]))
    return "FAIL", dict(ev, new=";".join(new + items))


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


def tp(cfg, wl="train", limit=None, need_events=False, known=None):
    """torch.profiler config *cfg* on workload *wl*: rounds that failed, GPU events when needed, and the step cost
    against *limit* (Student-t interval on the paired per-round ratios of the runs' median steps, ``_rounds``); without
    a limit, a measurement. *known*: the known-defect key of a step cost over the limit (that item only)."""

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
            if v == "FAIL" and known:
                cev = dict(cev, known=known, over_limit=cev.pop("new"))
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


# t04's torch.profiler schedule (wait 5, warm-up 2, active 5, repeat 3) over 40 steps. The schedule's p.step() runs at
# the end of the step it follows, so the warm-up start (prepare_trace) is in step 4, the record start in step 6, the
# stop and collection in step 11, and the next cycle's warm-up start in step 16; steps 7-11 are recorded (i % 12 >= 7)
T04_ACTIVE = [i for i in range(40) if i % 12 >= 7 and i < 36]
T04_BEFORE = list(range(4))  # the wait steps before any profiler action
T04_STALL = (4, 6, 11)  # the steps holding the window's warm-up start, record start and stop
T04_RECOVERY = list(range(12, 16))  # the wait steps after the first window, before the next warm-up start (step 16)
T04_STOP_RULES = ("schedule_window_start_stop_stall", "schedule_recovery_after_the_window")


def t04(text):
    """The area's window rules (``_rounds``) on a torch.profiler schedule window (wait 5, warm-up 2, active 5, repeat
    3), against the same step numbers of the unprofiled runs: the active steps within the torch.profiler window limit
    (15%), the wait steps before the first window (0-3) within 1%, recovery after the first window (the wait steps
    12-15, before the next warm-up start) within 1%, and the stall at the window's start and stop (the slowest of steps
    4, 6 and 11) at most one unprofiled median step. PASS when every rule is within its limit, FAIL when one is over
    (every rule over is named), else INCONCLUSIVE."""
    if failed_rounds(text, "schedule"):
        return failed_rounds(text, "schedule")
    runs = [j for j in tprof_runs(text) if j["mode"] in ("none", "schedule")]
    if not any(j["mode"] == "schedule" for j in runs) or not any(j["mode"] == "none" for j in runs):
        return none_found("schedule")
    inside = rounds.evaluate(
        runs, "none", "schedule", "", rounds.TPROF_WINDOW_LIMIT, steps_key="steps_ms", part=T04_ACTIVE
    )
    before = rounds.evaluate(runs, "none", "schedule", "", rounds.OUTSIDE_LIMIT, steps_key="steps_ms", part=T04_BEFORE)
    rec = rounds.evaluate(runs, "none", "schedule", "", rounds.OUTSIDE_LIMIT, steps_key="steps_ms", part=T04_RECOVERY)
    ps = [rounds.steps_of(j["steps_ms"]) for j in runs if j["mode"] == "schedule"]
    bs = [rounds.steps_of(j["steps_ms"]) for j in runs if j["mode"] == "none"]
    st = rounds.stall([[max(r[i] for i in T04_STALL)] for r in ps if len(r) > max(T04_STALL)], bs, 0, 0)
    ev = {
        "active_steps_pct": inside["point"],
        "active_ci": [inside["lo"], inside["hi"]],
        "before_pct": before["point"],
        "before_ci": [before["lo"], before["hi"]],
        "recovery_pct": rec["point"],
        "recovery_ci": [rec["lo"], rec["hi"]],
        "stall_ms": st["stall_ms"],
        "baseline_step_ms": st["base_step_ms"],
        "rounds": inside["rounds"],
        "limit_pct": rounds.TPROF_WINDOW_LIMIT,
    }
    comps = (
        ("schedule_window_active_steps", inside),
        ("schedule_wait_steps_before_the_window", before),
        ("schedule_recovery_after_the_window", rec),
        ("schedule_window_start_stop_stall", {"state": st["state"], "text": f"{st['stall_ms']} ms", "limit": "1 step"}),
    )
    over = [(n, c) for n, c in comps if c["state"] == "over"]
    if over:
        # the stall and the recovery after the stop are the known torch.profiler stop stall (the stop call's own CPU
        # time; a CPU burst of the same length without a profiler slows the next steps too); the active and wait
        # steps keep their own verdicts
        known = [(n, c) for n, c in over if n in T04_STOP_RULES]
        new = [(n, c) for n, c in over if n not in T04_STOP_RULES]
        if known:
            ev = dict(ev, known="tprof_stop_stall", known_rules=";".join(f"{n}: {c['text']}" for n, c in known))
        if new:
            ev = dict(ev, new=";".join(f"{n}: {c['text']}" for n, c in new))
        return "FAIL", ev
    open_ = [f"{n}: {c.get('text')}" for n, c in comps if c["state"] != "ok"]
    if open_:
        return "INCONCLUSIVE", dict(ev, reason="; ".join(open_))
    return "PASS", ev


def single_rc(text, cfg):
    """The single run's printed rc ('None' when not started); '' when the driver printed no rc line for it."""
    m = re.search(rf"^single_rc config={cfg} rc=(\S+)", text, re.M)
    return m.group(1) if m else ""


def t_single(cfg, check):
    """One torch.profiler run of config *cfg* (profiled): its exit status is judged (a crash at exit after the result
    line is a finding), a run that exited 0 without a result fails, else *check* judges the result."""

    def f(text):
        j, rc = single(text, cfg), single_rc(text, cfg)
        if not j and not rc:
            return none_found(f"single_{cfg}")
        if j:
            v, ev = check(j)
        else:
            v, ev = "FAIL", {"reason": f"torch.profiler_{cfg}_run_printed_no_result"}
        ev = dict(ev, rc=rc or "not_printed")
        return with_new(v, ev, [exit_fail(f"single_{cfg}", rc)] if rc else ["no_exit_status:single_" + cfg])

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


# steps 20-29 and 0-9 run the same work: their kernel counts must agree within this share
T19_TOLERANCE = 0.10


def t19_check(j):
    """GPU collection switched off after step 9 and on after step 19 (steps 0-9 on, 10-19 off, 20-29 on): no GPU kernel
    in the off steps, kernels in both on windows, and the two on windows within 10% of each other."""
    keys = ("on_before", "off", "on_after")
    ev = {k: j.get(k) for k in (*keys, "gpu_events", "kernels_outside_steps")}
    if any(not isinstance(j.get(k), int) for k in keys):
        return "INFRA_ERROR", dict(ev, reason="toggle_run_printed_no_per_step_kernel_counts")
    a, off, b = (j[k] for k in keys)
    bad = []
    if off:
        bad.append(f"gpu_kernels_recorded_while_collection_off({off})")
    if not a:
        bad.append("no_gpu_kernels_before_the_toggle")
    if not b:
        bad.append("collection_not_resumed(no_gpu_kernels_after_switching_it_on)")
    elif a and abs(b - a) > T19_TOLERANCE * a:
        bad.append(f"on_windows_differ(steps_0-9={a},steps_20-29={b})")
    return ("FAIL", dict(ev, new=";".join(bad))) if bad else ("PASS", ev)


# ----------------------------------------------------------------------------- pt phases
def t06(text):
    """First-use latency with the SDK loaded (register=default, the condition under test: judged as profiled) and with
    ROCPROFILER_REGISTER_ENABLED=0 (the control). Every run must exit 0; a value that is missing is INFRA_ERROR (a
    measurement that did not happen is not a PASS)."""
    r = rows(text, "firstops ")
    if not r:
        return none_found("firstops")
    ctl, bad = [], []
    for ln, d in r:
        m = re.match(r"firstops register=(\S+) (run\d+)", ln)
        where = f"{m.group(1)}_{m.group(2)}" if m else "firstops"
        prof = bool(m) and m.group(1) == "default"
        x = exit_fail(where, d.get("rc", "None"), profiled=prof)
        (bad if prof else ctl).extend([x] if x else [])
        if prof and not x and "op=" not in ln:
            bad.append(f"printed_no_result:{where}")
    if ctl:
        return "INFRA_ERROR", {"reason": "unprofiled_runs_failed:" + ",".join(ctl)}
    if bad:
        return "FAIL", {"new": ";".join(bad)}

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
    missing = sorted(k for k, v in ev.items() if v is None)
    if missing:
        return "INFRA_ERROR", dict(ev, reason="values_missing:" + ",".join(missing))
    return "PASS", dict(ev, kind="measurement")


def t10(text):
    """torch.profiler alone (the control) must exit 0 and record GPU events; then each run under rocprofv3
    --kernel-trace and --sys-trace must exit 0 and record GPU events too. Known only with the defect's signature: the
    run exited 0, rocprofv3 wrote kernel rows and torch.profiler recorded 0 GPU events."""
    alone = re.search(r"^kineto alone rc=(\S+): (?:\"kineto_gpu_events\": (\d+))?", text, re.M)
    m = re.findall(
        r"^kineto under rocprofv3 (\S+) rc=(\S+): (?:\"kineto_gpu_events\": (\d+) )?rocprofv3_kernel_rows=(\w+)",
        text,
        re.M,
    )
    if not alone or not m:
        return none_found("kineto")
    ev = (
        {f"kineto_events_under_{o}": e or "none" for o, rc, e, n in m}
        | {f"rc_under_{o}": rc for o, rc, e, n in m}
        | {"rocprofv3_rows": m[0][3], "kineto_events_alone": int(alone.group(2)) if alone.group(2) else None}
    )
    if exit_fail("alone", alone.group(1), profiled=False):
        return "INFRA_ERROR", dict(ev, reason=f"torch.profiler_alone_failed(rc={alone.group(1)})")
    if not ev["kineto_events_alone"]:
        return "INFRA_ERROR", dict(ev, reason="torch.profiler_alone_recorded_no_GPU_events")
    missing = {"--kernel-trace", "--sys-trace"} - {o for o, *_ in m}
    if missing:
        return "INFRA_ERROR", dict(ev, reason="no_result_under:" + ",".join(sorted(missing)))
    new, known = [], False
    for o, rc, e, n in m:
        x = exit_fail(f"rocprofv3_{o.strip('-')}", rc)
        if x:
            new.append(x)
        elif e == "":
            new.append(f"printed_no_result:rocprofv3_{o.strip('-')}")
        elif int(e) == 0 and n.isdigit() and int(n) > 0:
            known = True
        elif int(e) == 0:
            new.append(f"no_gpu_records_from_either_tool:rocprofv3_{o.strip('-')}(rows={n})")
    if known:
        ev["known"] = "kineto_under_rocprofv3"
    if new:
        ev["new"] = ";".join(new)
    return ("FAIL" if new or known else "PASS"), ev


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
    """Children spawned after the parent used the GPU, each with torch.profiler (the profiled run); control: the same
    children when the parent did not touch the GPU (it must exit 0 with GPU events in both children, else INFRA_ERROR).
    The profiled run must exit 0 with both children exiting 0 and printing a result; known only with the defect's
    signature: those children ran and printed 0 GPU events."""
    m = re.search(r"^child-tprof method=spawn parent_init=1 rc=(\S+): (.*)$", text, re.M)
    c = re.search(r"^child-tprof method=spawn parent_init=0 rc=(\S+): (.*)$", text, re.M)
    if not m:
        return none_found("child-tprof_spawn")
    evs = [int(x) for x in re.findall(r"kineto_gpu_events=(\d+)", m.group(2))]
    ctl = [int(x) for x in re.findall(r"kineto_gpu_events=(\d+)", c.group(2))] if c else []
    ev = {
        "rc": m.group(1),
        "child_gpu_events": ",".join(map(str, evs)) or "none",
        "control_child_gpu_events": ",".join(map(str, ctl)) or "none",
    }
    ctl_codes = re.findall(r"exitcode=(-?\d+)", c.group(2)) if c else []
    if not c or exit_fail("control", c.group(1), profiled=False) or set(ctl_codes) - {"0"}:
        return "INFRA_ERROR", dict(ev, reason=f"control_children_failed(rc={c.group(1) if c else 'none'})")
    if len(ctl) < 2 or min(ctl) == 0:
        return "INFRA_ERROR", dict(ev, reason="control_children_record_no_GPU_events")
    new = [exit_fail("spawn_parent", m.group(1))]
    new += [f"child_failed(exitcode={x})" for x in re.findall(r"exitcode=(-?\d+)", m.group(2)) if x != "0"]
    if len(evs) < 2:
        new.append(f"printed_no_result:spawned_children({len(evs)}_of_2)")
    new = [x for x in new if x]
    if new:
        return "FAIL", dict(ev, new=";".join(new))
    if min(evs) == 0:
        return "FAIL", dict(ev, known="spawned_child_tprof_no_events")
    return "PASS", ev


def g02(text):
    """torch.profiler on graph replay: the shared check (``fidelity._graph_check``, also the known-bad control's): every
    process exits 0, every session of the set is there (4/16/64 nodes once, 256..2,048 graph and eager per repeat, both
    20 ms-delay runs), no kernel lost. Known only for the stop/flush race (a no-delay graph session short by at most one
    replay's kernels, Kineto in torch 2.15 flushes once); a failed process, a missing session, loss with the delay, a
    larger loss or a short eager session is new."""
    st, ev = graph_check(text)
    if st == "NONE":
        return none_found("TORCH_GRAPH")
    ev = dict(ev)
    new = [ev[k] for k in ("run_failed", "missing", "lost") if ev.get(k)]
    if ev.get("race"):
        ev["known"] = "tprof_graph_last_replay_lost"
        ev["lost_last_replay"] = ev.pop("race")
    if new:
        ev["new"] = ";".join(new)
    return st, ev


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


QUEUE_REPLACEMENT_MODES = {"sys-trace", "hip-runtime-trace"}


# a profiled run killed by SIGSEGV at exit in rocprofiler-sdk's queue teardown (QueueController's destructor syncs a
# queue the application never destroyed: PyTorch keeps its carve-out stream to the end), after it printed its result
CU_MASK_STREAM_EXIT = ("cu_mask_stream_exit_segv", r"hsa_signal_wait_relaxed|QueueController|Queue::sync", {139})


def p12(text):  # noqa: C901 - control, then each profiled mode's exit, crash signature and ratio
    """The CU carve-out's slowdown without a profiler (the control: must exit 0 with a ratio, else INFRA_ERROR; no
    effect = TEST PLATFORM) must keep at least half its effect under each rocprofv3 mode. Each profiled run must exit 0
    and print its ratio. Known only with the defect's signature: a printed ratio below half the effect under a
    queue-replacement mode (system or HIP runtime trace); a SIGSEGV after the ratio was printed whose crash lines name
    rocprofiler-sdk's queue teardown (``CU_MASK_STREAM_EXIT``: the failure handler's PC line or a frame in
    hsa_signal_wait_relaxed, QueueController or Queue::sync). The same under kernel trace, another failed run or no
    ratio is new."""
    r = re.findall(r"^carveout mode=(\S+) rc=(\S+) \| (.*)$", text, re.M)
    if not r:
        return none_found("carveout")
    ratio = {m: float(x.group(1)) for m, rc, ln in r for x in [re.search(r"CARVE ratio matmul=([\d.]+)", ln)] if x}
    rcs = {m: rc for m, rc, ln in r}
    crash = {
        cm.group(1): "\n".join(lines)
        for ln, lines in crash_blocks(text).items()
        for cm in [re.match(r"^carveout mode=(\S+) rc=", ln)]
        if cm
    }
    base = ratio.get("none")
    if "none" not in rcs or exit_fail("none", rcs["none"], profiled=False) or base is None:
        return "INFRA_ERROR", {"reason": f"carve-out_probe_failed_without_a_profiler(rc={rcs.get('none')})"}
    if base < 1.05:
        return "SKIP_UNSUPPORTED", {"reason": "carve-out_has_no_effect_without_a_profiler", "ratio_none": base}
    lost, new, keys = [], [], []
    for m in [m for m in rcs if m != "none"]:
        sig = (CU_MASK_STREAM_EXIT,) if m in ratio else ()
        x = exit_fail(m.strip("-"), rcs[m], text=crash.get(m, ""), known=sig)
        if x and x.endswith(f"[{CU_MASK_STREAM_EXIT[0]}]"):
            keys.append(CU_MASK_STREAM_EXIT[0])
            if ratio[m] - 1 < (base - 1) / 2:
                lost.append(m.strip("-"))
        elif x:
            new.append(x)
        elif m not in ratio:
            new.append(f"printed_no_result:{m.strip('-')}")
        elif ratio[m] - 1 < (base - 1) / 2:
            lost.append(m.strip("-"))
    new += [f"carveout_lost_under:{m}" for m in lost if m not in QUEUE_REPLACEMENT_MODES]
    ev = {f"slowdown_{m.strip('-')}": round(v, 2) for m, v in ratio.items()} | {"lost_in": ",".join(lost) or "-"}
    for ln, lines in crash_blocks(text).items():
        cm = re.match(r"^carveout mode=(\S+) rc=", ln)
        if cm:  # where a failed run died: its signature (stack frames, glog lines, the SDK's pool release)
            ev[f"crash_{cm.group(1).strip('-')}"] = " | ".join(lines)[:900]
    if any(m in QUEUE_REPLACEMENT_MODES for m in lost):
        keys.append("carveout_lost_queue_replacement")
    if keys:
        ev["known"] = ";".join(sorted(set(keys)))
    if new:
        ev["new"] = ";".join(new)
    return ("FAIL" if new or lost or keys else "PASS"), ev


# rocprofv3's refusal when the target has no attach thread, or the thread count the driver printed
NO_ATTACH_THREAD = re.compile(
    r"'rocp-bg-attach' thread not found|Could not find 'rocp-bg-attach' thread|attach_thread=0\b"
)


def at06(text):
    """Attach to a PyTorch process started with ROCP_TOOL_ATTACH=1. A refusal is the known defect only when the
    process has no rocp-bg-attach thread (Kineto exports rocprofiler_configure, which rocprofiler-register takes as an
    active tool, so the attach listener never starts). The attached target must exit 0 (an attach that records kernels
    and then kills the target fails); the target without an attach is the control (INFRA_ERROR when it fails)."""
    m = re.search(r"at06 attach rc=(\d+) kernels=(\d+)", text) or re.search(
        r"pytorch_attach.*?rc=(\d+).*?kernels=(\d+)", text
    )
    if not m:
        return none_found("at06")
    ctl = re.search(r"^at06 noattach target_rc=(-?\d+) .*?steps=(\d+)", text, re.M)
    ev = {"attach_rc": m.group(1), "kernels": m.group(2)}
    if ctl and (ctl.group(1) != "0" or ctl.group(2) == "0"):
        return "INFRA_ERROR", dict(ev, reason="target_fails_without_attach", control_rc=ctl.group(1))
    tgt = re.search(r"^at06 attach target_rc=(\S+)", text, re.M)
    ev["target_rc"] = tgt.group(1) if tgt else "not_printed"
    died = exit_fail("attach_target", tgt.group(1)) if tgt else "no_exit_status:attach_target"
    if m.group(1) == "0" and int(m.group(2)) > 0:
        return with_new("PASS", ev, [died])
    if NO_ATTACH_THREAD.search(text):
        v, ev = "FAIL", dict(
            ev, known="pytorch_no_attach_thread", reason="no_rocp-bg-attach_thread_in_the_PyTorch_process"
        )
        return with_new(v, ev, [died])
    return "FAIL", dict(ev, new=";".join(x for x in ("attach_failed_with_an_attach_thread_or_unknown", died) if x))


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


def c1b_round(ln: str) -> int:
    """The round of a c1b line (run<n>), -1 when not printed."""
    m = re.search(r"\brun(\d+)\b", ln)
    return int(m.group(1)) if m else -1


def c1b(hang_check=False):  # noqa: C901 - exit codes, rounds, trace rows, then the bandwidth
    """hang_check: every job exits 0 (an unprofiled failure is INFRA_ERROR; a collection-period job stopped at its time
    limit is the known hang, any other failure new). Otherwise every run must exit 0 (an unprofiled run that fails is
    INFRA_ERROR, a profiled one ``run_failed``, also when it printed bandwidth values first) and every profiled mode
    needs MIN_ROUNDS rounds with values; then bus bandwidth per message size at the larger half of the sizes: each
    profiled mode within 5% of unprofiled (rate metric, Student-t interval on the paired per-round ratios after a
    discarded warm-up run): FAIL when the interval lies above it at any size, INCONCLUSIVE when it straddles it; every
    profiled run must have written trace rows. The toggling mode needs the ROCTx library of the ROCm build under test:
    without it INFRA_ERROR."""

    def f(text):  # noqa: C901 - one rule after the other, as in the docstring
        if "c1b roctx_library_missing=1" in text:
            return "INFRA_ERROR", {"reason": "librocprofiler-sdk-roctx is missing from the ROCm build under test"}
        r = rows(text, "c1b mode=")
        if not r:
            return none_found("c1b")
        if hang_check:
            ctl = [f"run{c1b_round(ln)}(rc={d.get('rc')})" for ln, d in r if d["mode"] == "none" and d.get("rc") != 0]
            if ctl:
                return "INFRA_ERROR", {"runs": len(r), "reason": "unprofiled_runs_failed:" + ",".join(ctl)}
            bad = [
                (d["mode"], c1b_round(ln), rc_value(d.get("rc")))
                for ln, d in r
                if d["mode"] != "none" and d.get("rc") != 0
            ]
            ev = {"runs": len(r), "hung_or_failed": ",".join(f"{m}_run{n}(rc={rc})" for m, n, rc in bad) or "-"}
            # known only with the defect's signature: a collection-period job stopped at its time limit (a hang)
            hang = [b for b in bad if b[0] == "kt_cp" and b[2] in TIME_LIMIT_RCS]
            other = [exit_fail(f"{m}_run{n}", rc) for m, n, rc in bad if (m, n, rc) not in hang]
            if hang:
                ev["known"] = "collection_period_hang"
            if other:
                ev["new"] = ";".join(x for x in other if x)
            return ("FAIL" if bad else "PASS"), ev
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
        # system trace over the limit is the known all-reduce bandwidth loss under --sys-trace (that mode only)
        known = [m for m in bad if m == "sys"]
        bad = [m for m in bad if m != "sys"]
        if bad:
            new.append("bus_bandwidth_cost_over_5pct_under:" + ",".join(bad))
        if known:
            ev = dict(ev, known="sys_trace_allreduce_bandwidth")
            if band:
                ev["not_decided"] = "interval_straddles_the_5pct_limit:" + ",".join(band)
        if new:
            return "FAIL", dict(ev, new=";".join(new))
        if known:
            return "FAIL", ev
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
            return s09(text, r)
        if part == "mp11":
            return mp11(text)
        return "INFRA_ERROR", {}

    return f


S09_WINDOWS = 20


def section(text, tag):
    """The lines printed after the run's 'vllm <tag> rc=' line, up to the next run."""
    sec = re.search(rf"^vllm {tag} rc=.*?$(.*?)(?=^vllm |\Z)", text, re.M | re.S)
    return sec.group(1) if sec else ""


def s09(text, r):
    """20 start/stop windows of the vLLM engine profiler: the run exits 0 after the last window (VLLM_DONE), and the
    windows wrote at least one readable trace with GPU kernels each (20 files with kernels, one per worker and window).
    """
    ln = next((ln for ln, d in r if ln.startswith("vllm cycles20 ")), "")
    if not ln:
        return none_found("vllm_cycles20")
    d = kv(ln)
    tr = re.search(r"^VLLM_CYCLE_TRACES (.*)$", section(text, "cycles20"), re.M)
    t = kv(tr.group(1)) if tr else {}
    ev = {
        "cycles20_rc": d.get("rc"),
        "elapsed": d.get("elapsed"),
        "all_windows_done": "VLLM_DONE mode=cycles" in ln,
        "trace_files": t.get("files", "none"),
        "trace_files_with_kernels": t.get("with_kernels", "none"),
        "gpu_kernels": t.get("gpu_kernels", "none"),
    }
    new = [exit_fail("cycles20", d.get("rc", "None"))]
    if not new[0] and "VLLM_DONE mode=cycles" not in ln:  # printed after the last of the 20 windows
        new.append("windows_not_all_done")
    if not new[0] and not tr:
        new.append("printed_no_trace_count")
    elif tr:
        if not isinstance(t.get("files"), int) or t["files"] < S09_WINDOWS:
            new.append(f"trace_files_fewer_than_windows({t.get('files')}_of_{S09_WINDOWS})")
        if not isinstance(t.get("with_kernels"), int) or t["with_kernels"] < S09_WINDOWS:
            new.append(f"traces_without_gpu_kernels({t.get('with_kernels')}_with_kernels_of_{S09_WINDOWS})")
        if t.get("unreadable"):
            new.append(f"unreadable_trace_files({t['unreadable']})")
    return with_new("PASS", ev, new)


def mp11(text):
    """vLLM's engine torch.profiler trace alone (the reference: exits 0 with GPU kernels, else INFRA_ERROR) and under
    rocprofv3 --kernel-trace (profiled: exits 0 and writes the trace). Known only with the defect's signature: the run
    under rocprofv3 exited 0 and wrote a readable trace with 0 GPU kernels; no trace or a failed run is new."""

    def section_(tag):
        return section(text, tag)

    def trace_kernels(tag):
        return [int(x) for x in re.findall(r"VLLM_TRACE .*?gpu_kernels=(\d+)", section_(tag))]

    alone, under = trace_kernels("tprof"), trace_kernels("rpv3_kernel_tprof")
    rcs = {
        t: kv(ln).get("rc", "None")
        for t in ("tprof", "rpv3_kernel_tprof")
        for ln in re.findall(rf"^vllm {t} rc=.*$", text, re.M)
    }
    ev = {
        "engine_trace_gpu_kernels_alone": ",".join(map(str, alone)) or "none",
        "engine_trace_gpu_kernels_under_rocprofv3": ",".join(map(str, under)) or "none",
        "rc_alone": rcs.get("tprof", "not_run"),
        "rc_under_rocprofv3": rcs.get("rpv3_kernel_tprof", "not_run"),
    }
    if "tprof" not in rcs or exit_fail("tprof", rcs["tprof"], profiled=False):
        return "INFRA_ERROR", dict(ev, reason=f"engine_trace_run_without_rocprofv3_failed(rc={rcs.get('tprof')})")
    if "rpv3_kernel_tprof" not in rcs:
        return none_found("vllm_rpv3_kernel_tprof")
    died = exit_fail("rpv3_kernel_tprof", rcs["rpv3_kernel_tprof"])
    bad = [t for t in ("tprof", "rpv3_kernel_tprof") if re.search(r"^VLLM_TRACE .*\bunreadable=", section_(t), re.M)]
    if bad and not died and not (under and max(under) > 0 and alone and max(alone) > 0):
        return "INCONCLUSIVE", dict(ev, reason="trace_file_not_valid_JSON_in:" + ",".join(bad))
    if not alone or max(alone) == 0:
        return "INFRA_ERROR", dict(ev, reason="engine_trace_without_rocprofv3_has_no_kernels")
    if died:
        return "FAIL", dict(ev, new=died)
    if not under:
        return "FAIL", dict(ev, new="no_engine_trace_under_rocprofv3")
    if max(under) == 0:
        return "FAIL", dict(ev, known="kineto_under_rocprofv3")
    return "PASS", ev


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
    "t02": tp("cuda", limit=WHOLE_RUN_LIMIT, need_events=True, known="tprof_gpu_activity_cost"),
    "t03": tp("shapes"),
    "t05": t05,
    "t16": tp("cuda", wl="tiny", need_events=True),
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
    budget = re.findall(r"^spm_budget (\S+) (ok|exhausted) (\S+) container_local=(\d)", text, re.M)
    if (
        budget
    ):  # the shared SPM budget each SPM configuration took a session from (container_local: count per container)
        ev["spm_budget"] = ",".join(f"{n}:{st}:{c}:container_local={loc}" for n, st, c, loc in budget)
    fm = re.search(r"^feat_matrix rc=(\S+)", text, re.M)
    if fm and fm.group(1) != "0":
        return "INFRA_ERROR", dict(ev, reason=f"feat_matrix_driver_exited_{fm.group(1)}")
    kt = next((ln for ln in r if ln.split()[1] == "kt"), "")
    if not re.search(r"k_compute=1100(?!\d)", kt) or "kt" not in ok:
        return "FAIL", dict(ev, reason="kernel_trace_in_the_container_incomplete", kind="-")
    return "PASS", ev


ORACLES["cb09"] = cb09
