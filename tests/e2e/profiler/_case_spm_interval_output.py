# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Streaming performance monitor (SPM, beta) options and output.

pmc_fixed a 2000 20000 (2,000 compute dispatches) unprofiled, then under rocprofv3 --spm-beta-enabled with: SQ_WAVES and
no --spm-sample-interval; SQ_WAVES with --spm-sample-interval 8192 and no unit (the documented example gives none);
GRBM_GUI_ACTIVE with an interval (not SPM-capable where rocprofv3-avail list --spm does not list it); SQ_WAVES with the
interval; GRBM_GUI_ACTIVE,SQ_WAVES; SQ_WAVES at 40,000 sclk cycles (inside the advertised 32-65,504 range: must work)
and at 65,536 (outside it), gfx942 and gfx950 only; SQ_WAVES with the interval, --kernel-trace and rocpd output with
thread trace armed only on the second GPU of the case (ROCR_VISIBLE_DEVICES=<this GPU>,<other GPU> --att
--att-gpu-index <other GPU>): SPM rows per dispatch; --pmc SQ_WAVES on the same program (no SPM session): SPM's cost
against --pmc, reported. Oracle: a run without an interval or with an out-of-range interval works (exit 0 with SPM
output) or exits with a usage error (not an abort); a run that does not exit (900 s) is a new finding; every run with
an in-range interval and an SPM-capable counter exits 0 and writes SPM output (SPM sample rows in the rocpd database;
the database file alone is not SPM output); a counter without SPM support is refused
or named in a warning, alone and in a list; with thread trace on another GPU every dispatch has SPM rows. A fatal
error for invalid SPM input is the intended handling; the defect judged is that it aborts the running application
instead of refusing before it starts. Eight SPM sessions in all (repeated SPM sessions
can leave a process stuck in the driver until a reboot, so the case is risky and ROCM_TEST_PROFILER_SPM_CASES="name ..."
runs only those cases: no_interval interval_no_unit grbm sq_waves grbm_sq_waves interval_40000 interval_65536
spm_att_other_gpu pmc_cost; pmc_cost opens no SPM session). Each SPM session is counted against the node's per-boot
SPM budget first (``ProfilerNode.spm_budget``, the one budget of every SPM case in the area): BLOCKED when it is used
up before the first session (or the budget file cannot be written: ROCM_TEST_PROFILER_SPM_BUDGET_FILE names another),
the remaining SPM cases are reported as not run when it runs out later and a run with no finding is then INCONCLUSIVE.
"""

from __future__ import annotations

import os
import re

from tests.common.profiler.hw_profile import shell_rc, supports
from tests.common.profiler.verdict import (
    BLOCKED,
    INCONCLUSIVE,
    INFRA_ERROR,
    PASS,
    UNSUPPORTED,
    Finding,
    Verdict,
    missing_tool,
)
from tests.e2e.profiler._context import CaseContext

CASES_ENV = "ROCM_TEST_PROFILER_SPM_CASES"
# SPM run -> the known defect its check can show (grbm / grbm_sq_waves only where GRBM_GUI_ACTIVE is not SPM-capable)
GRBM_RUNS = ("grbm", "grbm_sq_waves")
MARKS = {
    "no_interval": "spm_options",
    "interval_no_unit": "spm_options",
    "grbm": "spm_options",
    "grbm_sq_waves": "spm_options",
    "interval_65536": "spm_interval_range",
    "spm_att_other_gpu": "spm_first_launch_only",
}


class SpmBudgetUsedError(Exception):
    """The node's per-boot SPM session budget is used up (node_helper spm_budget.py)."""


INTERVAL = ["--spm-sample-interval", "8192", "--spm-sample-interval-unit", "sclk_cycles"]
ABORT = {134, 136, 137, 139}
GRBM_NAMED = re.compile(
    r"not supported|unsupported|not available|not valid|invalid|ignor|skipp|does not support|no spm", re.I
)


def names_grbm(log: str) -> bool:
    """A warning or error names the dropped counter."""
    return any("GRBM_GUI_ACTIVE" in x.upper() and GRBM_NAMED.search(x) for x in log.splitlines())


def spm_samples(disp: str) -> int:
    """SPM sample rows of a run's database (profile_tools.py spm_dispatches: spm_counters or rocpd_pmc_event rows,
    whichever is larger); 0 without a database or when neither view could be read. Only these rows are SPM output:
    the database file alone is larger than 4 KB with no sample in it."""
    vals = [field(disp, k) for k in ("spm_rows", "pmc_events")]
    return max([0, *(int(v) for v in vals if v.isdigit())])


def judge_bounds(
    name: str, rc: int, log: str, files: int, samples: int, words: str, known: str, timed_out: bool = False
) -> list[tuple[str, str]]:
    """no_interval / interval_no_unit / interval_65536: works (exit 0 with SPM sample rows), or a usage error with a
    message; an abort is the known defect; a run that did not exit, or exit 0 without SPM sample rows, is new. Returns
    [(failure, known key or '')]."""
    if timed_out or rc == 124:
        return [(f"{name}_hung", "")]
    if rc == 0:
        if not (files > 0 and samples > 0):
            return [(f"{name}_rc0_no_spm_output(files{files},spm_rows{samples})", "")]
        return []
    if rc in ABORT:
        return [(f"{name}_aborts_rc{rc}", known)]
    return [] if re.search(words, log, re.I) else [(f"{name}_rc{rc}_without_message", "")]


def judge_counter(
    name: str, rc: int, log: str, files: int, samples: int, grbm_spm: str, timed_out: bool = False
) -> list[tuple[str, str]]:
    """grbm / sq_waves / grbm_sq_waves: SPM data = exit 0 with SPM sample rows (``spm_samples``)."""
    if timed_out or rc == 124:
        return [(f"{name}_hung", "")]
    data = rc == 0 and files > 0 and samples > 0
    if name == "sq_waves" or grbm_spm != "0":
        return [] if data else [(f"{name}_rc{rc}_files{files}_spm_rows{samples}", "")]
    if name == "grbm":
        if rc in ABORT:
            return [(f"grbm_aborts_rc{rc}", "")]
        return [] if names_grbm(log) else [(f"grbm_unsupported_counter_not_named(rc{rc},files{files})", "spm_options")]
    out = []
    if not data and rc == 0:
        out.append((f"grbm_sq_waves_rc{rc}_files{files}", ""))
    if rc == 0 and not names_grbm(log):
        out.append(("grbm_sq_waves_unsupported_counter_dropped_not_named", "spm_options"))
    return out


def field(text: str, key: str) -> str:
    m = re.search(rf"(?:^| ){key}=([^ ]*)", " " + text)
    return m.group(1) if m else ""


def judge_att_other(rc: int, disp: str) -> list[tuple[str, str]]:
    n, w = field(disp, "dispatches"), field(disp, "with_spm")
    if rc != 0:
        return [(f"spm_att_other_gpu_rc{rc}", "")]
    if not n or n == "0":
        return [(f"spm_att_other_gpu_no_kernel_records({disp})", "")]
    if w != n:
        return [
            (
                f"spm_att_other_gpu_spm_on_{w}_of_{n}_dispatches",
                "spm_first_launch_only" if field(disp, "first_launch_only") == "1" else "",
            )
        ]
    return []


def run(ctx: CaseContext) -> Verdict:  # noqa: C901 - the script's cases in order
    hw = ctx.hw()
    if hw.get("avail_ok") is False:
        return Verdict(INFRA_ERROR, reason=f"rocprofv3-avail failed ({hw.get('avail_error')})")
    if not supports("spm", hw):
        return Verdict(UNSUPPORTED, reason=f"SPM not supported on {hw.get('gfx')}")
    exe = ctx.binaries["pmc_fixed"]
    avail = ctx.facts().get("rocprofv3_avail") or ""
    if not avail:
        return missing_tool("rocprofv3-avail", rock=True, detail=f"no {ctx.node.rock_dir}/bin/rocprofv3-avail")
    gpus = (ctx.facts().get("rocr_visible_devices") or "0").split(",")
    g = gpus[0]
    one = {"ROCR_VISIBLE_DEVICES": g}  # the single-GPU runs use the case's first GPU only
    grbm_spm = ctx.tool("profile_tools.py", "spm_capable", avail, "GRBM_GUI_ACTIVE")
    if ctx.tool("profile_tools.py", "spm_capable", avail, "SQ_WAVES") == "0":
        return Verdict(UNSUPPORTED, reason=f"SQ_WAVES is not an SPM counter on {hw.get('gfx')}")
    only = os.environ.get(CASES_ENV, "").split()
    ev: dict = {"grbm_gui_active_spm_capable": grbm_spm, "spm_sessions": 0}
    if only:
        ev["only_cases"] = ",".join(only)

    def want(c: str) -> bool:
        return not only or c in only

    base_rr = ctx.run([exe, "a", "2000", "20000"], cwd=ctx.work, timeout=900, env=one, label="unprofiled")
    if base_rr.rc != 0:
        return Verdict(INFRA_ERROR, reason="the workload fails without a profiler")
    base = base_rr.duration
    state: dict = {}

    ran: list[str] = []

    def v(name: str, opts: list[str], env: dict | None = None) -> tuple[int, str, int, int, str]:
        """(rc, output, output files, SPM sample rows, spm_dispatches line) of one SPM session."""
        b = ctx.node.spm_budget("take", "profiler defect-regression tests")
        took = f"{'ok' if b.get('ok') else 'exhausted'} {b.get('count')}/{b.get('max')}"
        ctx.log(f"{name}: SPM session budget {took}")
        if b.get("error"):
            raise SpmBudgetUsedError(
                f"{b['error']} before {name}; set ROCM_TEST_PROFILER_SPM_BUDGET_FILE to a file this user can write"
            )
        if not b.get("ok"):
            raise SpmBudgetUsedError(f"{took} before {name}")
        d = ctx.path(name)
        rr = ctx.run(
            [ctx.rocprofv3, "--spm-beta-enabled", *opts, "-d", d, "-o", "run", "--", exe, "a", "2000", "20000"],
            cwd=ctx.work,
            timeout=900,
            env=env or one,
            scan=d,
            scan_opts={"kernel_names": False, "sizes": True},
            label=name,
        )
        sc = rr.scan or {}
        files, nbytes = len(sc.get("files", [])), sum((sc.get("sizes") or {}).values())
        disp = ctx.tool("profile_tools.py", "spm_dispatches", d)
        rc = 124 if rr.timed_out else shell_rc(rr.rc)
        if rr.stalled:
            ctx.claim_stall(rr)  # judged as <name>_hung
        ev["spm_sessions"] += 1
        first = next((x for x in rr.output.splitlines() if re.search(r"^F[0-9]{4}|what\(\)|Invalid|error", x)), "")[
            :110
        ]
        ctx.log(
            f"{name} rc={rc} wall_s={rr.duration} cost={rr.duration / base:.1f}x output_files={files} "
            f"output_bytes={nbytes} spm_rows={spm_samples(disp)} first_error='{first}'"
        )
        state[name] = rr.duration
        ran.append(name)
        ctx.rm(d)
        return rc, rr.output, files, spm_samples(disp), disp

    found: list[tuple[str, str]] = []
    try:
        if want("no_interval"):
            rc, log, f, b, _ = v("no_interval", ["--spm", "SQ_WAVES"])
            found += judge_bounds("no_interval", rc, log, f, b, "interval|usage|required", "spm_options")
            ev["no_interval_rc"] = rc
        if want("interval_no_unit"):
            rc, log, f, b, _ = v("interval_no_unit", ["--spm", "SQ_WAVES", "--spm-sample-interval", "8192"])
            found += judge_bounds("interval_no_unit", rc, log, f, b, "interval|unit|usage|required", "spm_options")
            ev["interval_no_unit_rc"] = rc
        for name, ctr in (
            ("grbm", "GRBM_GUI_ACTIVE"),
            ("sq_waves", "SQ_WAVES"),
            ("grbm_sq_waves", "GRBM_GUI_ACTIVE,SQ_WAVES"),
        ):
            if not want(name):
                continue
            rc, log, f, b, _ = v(name, ["--spm", ctr, *INTERVAL])
            ev.update({f"{name}_rc": rc, f"{name}_files": f, f"{name}_cost": f"{state[name] / base:.1f}x"})
            if name == "sq_waves" and rc == 0:
                state["spm_wall"] = state[name]
            found += judge_counter(name, rc, log, f, b, grbm_spm)
        if re.match(r"gfx9[45]", hw.get("gfx", "")):
            if want("interval_40000"):
                rc, _, f, b, _ = v(
                    "interval_40000",
                    [
                        "--spm",
                        "SQ_WAVES",
                        "--spm-sample-interval",
                        "40000",
                        "--spm-sample-interval-unit",
                        "sclk_cycles",
                    ],
                )
                ev.update(interval_40000_rc=rc, interval_40000_files=f)
                if not (rc == 0 and f > 0 and b > 0):
                    found.append((f"interval_40000_rc{rc}_files{f}_spm_rows{b}", ""))
            if want("interval_65536"):
                rc, log, f, b, _ = v(
                    "interval_65536",
                    [
                        "--spm",
                        "SQ_WAVES",
                        "--spm-sample-interval",
                        "65536",
                        "--spm-sample-interval-unit",
                        "sclk_cycles",
                    ],
                )
                ev["interval_65536_rc"] = rc
                found += judge_bounds("interval_65536", rc, log, f, b, "interval|range|usage", "spm_interval_range")
        else:
            ev["interval_range"] = "not_checked(range_known_for_gfx942_gfx950)"
        if want("spm_att_other_gpu"):
            if len(gpus) < 2:
                ev["spm_att_other_gpu"] = "skipped(needs_2_gpus)"
            elif not supports("att", hw):
                ev["spm_att_other_gpu"] = f"skipped(no_thread_trace_on_{hw.get('gfx')})"
            else:
                o = gpus[1]
                rc, _, _, _, disp = v(
                    "spm_att_other_gpu",
                    ["--kernel-trace", "-f", "rocpd", "--spm", "SQ_WAVES", *INTERVAL, "--att", "--att-gpu-index", o],
                    env={"ROCR_VISIBLE_DEVICES": f"{g},{o}"},
                )
                ctx.log(f"spm_att_other_gpu (program on GPU {g}, thread trace armed on GPU {o}): {disp}")
                ev.update(spm_att_other_gpu_rc=rc, spm_att_other_gpu=disp.replace(" ", ","))
                found += judge_att_other(rc, disp)
    except SpmBudgetUsedError as e:
        ev["spm_budget_used_up"] = str(e)
        if not ran:
            return Verdict(BLOCKED, reason=f"the SPM session budget of this boot is used up ({e})", evidence=ev)
    reported = []
    if want("pmc_cost"):
        d = ctx.path("pmc_cost")
        pr = ctx.run(
            [ctx.rocprofv3, "--pmc", "SQ_WAVES", "-d", d, "-o", "run", "--", exe, "a", "2000", "20000"],
            cwd=ctx.work,
            timeout=900,
            env=one,
            rm=[d],
            label="pmc_cost",
        )

        def per(wall: float) -> str:
            return f"{(wall - base) / 2000 * 1000:.3f}"

        ev.update(pmc_cost_rc=pr.rc, pmc_cost=f"{pr.duration / base:.1f}x", pmc_added_ms_per_dispatch=per(pr.duration))
        if pr.rc == 0 and "spm_wall" in state:
            s = state["spm_wall"]
            ev["spm_added_ms_per_dispatch"] = per(s)
            ev["spm_vs_pmc_added"] = f"{(s - base) / (pr.duration - base):.1f}x" if pr.duration > base else "n/a"
        reported.append(
            f"cost: --pmc {ev['pmc_cost']} of the unprofiled run, SPM "
            f"{ev.get('spm_vs_pmc_added', 'not run')} of what --pmc adds"
        )
    if "spm_budget_used_up" in ev:
        reported.append(
            f"SPM cases not run: the SPM session budget of this boot was used up ({ev['spm_budget_used_up']})"
        )
    verdict = Verdict.from_findings([Finding("", c, c, k or None) for c, k in found], reported=reported, evidence=ev)
    return marks(budget_gap(verdict, ev, ran), ran, hw.get("gfx", ""), grbm_spm)


def budget_gap(v: Verdict, ev: dict, ran: list[str]) -> Verdict:
    """A PASS with SPM configurations left out because the budget ran out midway is INCONCLUSIVE (the gap is not a
    pass); a FAIL or a known finding stays."""
    if "spm_budget_used_up" not in ev or v.status != PASS:
        return v
    return Verdict(
        INCONCLUSIVE,
        reason=f"SPM configurations not run: the SPM session budget ran out after {len(ran)} session(s) "
        f"({ev['spm_budget_used_up']})",
        evidence=ev,
        reported=list(v.reported),
    )


def marks(v: Verdict, ran: list[str], gfx: str, grbm_spm: str = "0") -> Verdict:
    """The known-defect checks that ran (by the SPM runs that completed), or why one cannot show here. The GRBM runs
    check spm_options (the dropped counter) only where GRBM_GUI_ACTIVE is not SPM-capable."""
    checks = {key for name, key in MARKS.items() if name in ran and not (name in GRBM_RUNS and grbm_spm != "0")}
    v.mark_checked(*checks)
    if "spm_options" not in checks and any(n in ran for n in GRBM_RUNS):
        v.mark_not_applicable("spm_options", "GRBM_GUI_ACTIVE is SPM-capable here: no counter is dropped")
    if not re.match(r"gfx9[45]", gfx):
        v.mark_not_applicable("spm_interval_range", "the advertised interval range is known for gfx942/gfx950 only")
    return v
