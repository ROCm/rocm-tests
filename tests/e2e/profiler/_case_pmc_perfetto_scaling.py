# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Perfetto output of per-dispatch counters against the dispatch count.

counter_dispatch launches N one-workgroup kernels; each runs under rocprofv3 --pmc SQ_WAVES with Perfetto output and, as
the control, with CSV output, for N = 250, 500 and 1,000. At N = 1,000 the recommended path is checked too: --pmc with
rocpd output, then rocpd convert -f pftrace with its defaults. Oracle: from N = 500 to 1,000 the Perfetto file grows at
most 3x and its counter samples (with a trace processor) stay below 20 N; the converted trace also stays below 20 N
samples, its largest counter value is no larger than the largest per-dispatch value in the CSV, and the trace processor
reports no data loss; in one run at N = 250 with CSV, rocpd and Perfetto output, every dispatch has the CSV's SQ_WAVES
value in the rocpd database, in the direct Perfetto file and in the rocpd convert of that database. Wall times are
reported. The trace processor is ROCM_TEST_PROFILER_TRACE_PROCESSOR (a trace_processor_shell on the node); without it
the sample, value and loss checks are not run (reported). Only the scaling defect's own symptoms are the known defect
(Perfetto growth and samples, whole-run totals and unreported loss after convert, per-dispatch values wrong only in
the Perfetto outputs); a failed run, a reported loss or wrong values in rocpd or CSV are new.
"""

from __future__ import annotations

import os
import re

from tests.common.profiler.command import join
from tests.common.profiler.verdict import FAIL, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler._counters import counter_stats, first_file, need_counters, stat_int

TP_ENV = "ROCM_TEST_PROFILER_TRACE_PROCESSOR"
KNOWN = "perfetto_counter_scaling"


def growth(mb500: float, mb1000: float) -> float:
    return round(mb1000 / mb500, 2) if mb500 > 0 else 0.0


def checks_scaling(g: float, samples_1000: str) -> list[str]:
    bad = []
    if g > 3:
        bad.append(f"file_growth_{g}x")
    if samples_1000.isdigit() and int(samples_1000) >= 20000:
        bad.append(f"counter_samples_{samples_1000}")
    return bad


def checks_convert(cs: str, cv: str, cmax: int, loss: str, loss_lines: int) -> list[str]:
    bad = []
    if cs.isdigit() and int(cs) >= 20000:
        bad.append(f"convert_counter_samples_{cs}")
    if cv.isdigit() and cmax >= 0 and int(cv) > cmax:
        bad.append(f"convert_values_are_whole_run_totals({cv}>{cmax})")
    if loss.isdigit() and int(loss) > 0:
        bad.append(f"convert_lost_packets_silently({loss})" if loss_lines == 0 else f"convert_lost_packets({loss})")
    return bad


LOSS_MSG = re.compile(r"\blost\b|\bloss\b|dropped|overrun|overflow|buffer (is )?full", re.I)
# Perfetto's session line names the buffer size ("total buffer size:1048576 KB"): configuration, not a loss report
LOSS_NOT = re.compile(r"Configured tracing session")


def loss_lines(text: str) -> int:
    """Lines of rocpd convert's console that tell the user about lost data."""
    return sum(1 for x in text.splitlines() if LOSS_MSG.search(x) and not LOSS_NOT.search(x))


KNOWN_PREFIXES = (
    "file_growth_",
    "counter_samples_",
    "convert_counter_samples_",
    "convert_values_are_whole_run_totals",
    "convert_lost_packets_silently",
)


def known_of(item: str) -> str | None:
    """The scaling defect's own symptoms: Perfetto growth and sample counts, whole-run totals and unreported packet
    loss in the converted trace, and per-dispatch values wrong only in the direct or converted Perfetto output. A failed
    run, a reported loss and wrong values in the rocpd database or the CSV are new."""
    if item.startswith(KNOWN_PREFIXES):
        return KNOWN
    m = re.fullmatch(r"per_dispatch_values_differ_in\((.*)\)", item)
    if m and m.group(1) and set(m.group(1).split(",")) <= {"direct", "convert"}:
        return KNOWN
    return None


def run(ctx: CaseContext) -> Verdict:  # noqa: C901 - the script's three stages in order
    v = need_counters(ctx, "SQ_WAVES")
    if v:
        return v
    exe = ctx.binaries["counter_dispatch"]
    tp = os.environ.get(TP_ENV, "")
    tp_ok = bool(tp) and ctx.sh(f"test -x {join([tp])}").ok
    rocpd = f"{ctx.node.rock_dir}/bin/rocpd"
    has_rocpd = ctx.sh(f"test -x {join([rocpd])}").ok

    def tpq(trace: str, sql: str) -> str:
        return ctx.tool("profile_tools.py", "tpq", tp, trace, sql)

    def prof(name: str, fmt: list[str], n: int):
        d = ctx.path(name)
        rr = ctx.run(
            [ctx.rocprofv3, "--pmc", "SQ_WAVES", "-f", *fmt, "-d", d, "-o", "run", "--", exe, str(n)],
            cwd=ctx.work,
            timeout=900,
            scan=d,
            scan_opts={"kernel_names": False, "sizes": True},
            label=name,
        )
        return d, rr

    mb, s, cmax, t = {}, {}, {}, {}
    ev: dict = {}
    for n in (250, 500, 1000):
        dpf, pf = prof(f"pf_{n}", ["pftrace"], n)
        dcsv, cs = prof(f"csv_{n}", ["csv"], n)
        f = first_file(pf.scan, ".pftrace")
        if pf.rc != 0 or cs.rc != 0 or not f:
            return Verdict(
                FAIL,
                findings=[
                    Finding(
                        f"n{n}", "run_failed_or_no_pftrace", f"rc_pftrace={pf.rc} rc_csv={cs.rc} pftrace={f or '-'}"
                    )
                ],
            )
        mb[n] = round(pf.scan["sizes"][f] / 1e6, 2)
        s[n] = tpq(f"{dpf}/{f}", "select count(*) from counter;") if tp_ok else "-"
        cmax[n] = stat_int(counter_stats(ctx, dcsv, "SQ_WAVES", ""), "max")
        t[n] = pf.duration
        ctx.log(
            f"N={n} pftrace_s={t[n]} pftrace_MB={mb[n]} counter_samples={s[n]} csv_s={cs.duration} "
            f"csv_max_per_dispatch={cmax[n]}"
        )
        ctx.rm(dpf, dcsv)
    g = growth(mb[500], mb[1000])
    ev.update(
        {
            "pftrace_MB_250": mb[250],
            "pftrace_MB_500": mb[500],
            "pftrace_MB_1000": mb[1000],
            "growth_500_to_1000": g,
            "pftrace_s_1000": t[1000],
            "counter_samples_1000": s[1000],
        }
    )
    bad = checks_scaling(g, s[1000])
    reported = []
    n = 1000
    if not has_rocpd:
        ev["convert"] = "not_run(rocpd_not_found)"
    else:
        ddb, rr = prof(f"db_{n}", ["rocpd"], n)
        db = first_file(rr.scan, ".db")
        if rr.rc != 0 or not db:
            return Verdict(
                FAIL, findings=[Finding(f"db_{n}", "rocpd_run_failed_or_no_database", f"rc {rr.rc}")], evidence=ev
            )
        dconv = ctx.path(f"conv_{n}")
        cr = ctx.run(
            [rocpd, "convert", "-i", f"{ddb}/{db}", "-f", "pftrace", "-d", dconv, "-o", "conv"],
            cwd=ctx.work,
            timeout=900,
            scan=dconv,
            scan_opts={"kernel_names": False, "sizes": True},
            label="convert",
        )
        c = first_file(cr.scan, ".pftrace")
        if cr.rc != 0 or not c:
            return Verdict(
                FAIL, findings=[Finding("convert", "rocpd_convert_failed_or_no_pftrace", f"rc {cr.rc}")], evidence=ev
            )
        ev.update(convert_s_1000=cr.duration, convert_MB_1000=round(cr.scan["sizes"][c] / 1e6, 2))
        if tp_ok:
            cs = tpq(f"{dconv}/{c}", "select count(*) from counter;")
            cv = tpq(f"{dconv}/{c}", "select cast(max(value) as int) from counter;")
            loss = tpq(
                f"{dconv}/{c}", "select ifnull(sum(value), 0) from stats where severity = 'data_loss' and value > 0;"
            )
            said = loss_lines(cr.output)
            ev.update(
                convert_counter_samples_1000=cs,
                convert_max_value=cv,
                csv_max_per_dispatch=cmax[1000],
                convert_data_loss=loss,
                convert_loss_lines=said,
            )
            bad += checks_convert(cs, cv, cmax[1000], loss, said)
        else:
            ev["convert_samples"] = "not_checked(no trace processor)"
        ctx.rm(ddb, dconv)
    n = 250
    if not tp_ok or not has_rocpd:
        ev["per_dispatch_values"] = "not_checked(needs a trace processor and rocpd)"
        reported.append("per-dispatch values across the four outputs not checked (needs a trace processor and rocpd)")
    else:
        o, rr = prof(f"one_{n}", ["csv", "pftrace", "rocpd"], n)
        db, pf, cc = (
            first_file(rr.scan, "results.db"),
            first_file(rr.scan, ".pftrace"),
            first_file(rr.scan, "counter_collection.csv"),
        )
        if rr.rc != 0 or not (db and pf and cc):
            bad.append(f"per_dispatch_run_failed_rc{rr.rc}")
        else:
            cvd = f"{o}/cv"
            cr = ctx.run(
                [rocpd, "convert", "-i", f"{o}/{db}", "-f", "pftrace", "-d", cvd, "-o", "run"],
                cwd=ctx.work,
                timeout=900,
                scan=cvd,
                scan_opts={"kernel_names": False},
                label="convert_250",
            )
            cf = first_file(cr.scan, ".pftrace")
            q = "select ts, value, count(*) copies from counter group by ts, value;"
            ctx.tool("profile_tools.py", "tpq", tp, f"{o}/{pf}", q, f"{o}/direct_points.csv")
            if cf:
                ctx.tool("profile_tools.py", "tpq", tp, f"{cvd}/{cf}", q, f"{o}/converted_points.csv")
            else:
                ctx.sh(f": > {join([o + '/converted_points.csv'])}")
            out = ctx.tool(
                "check_counter_rows.py",
                "--outputs",
                f"{o}/{cc}",
                f"{o}/{db}",
                f"{o}/direct_points.csv",
                f"{o}/converted_points.csv",
            )
            ctx.log("per-dispatch values at N=250:\n" + out)
            last = out.splitlines()[-1] if out else ""
            ev[f"per_dispatch_{n}"] = last.replace(" ", ",")
            w = re.search(r"(?:^| )wrong=(\S*)", last)
            if (w.group(1) if w else "") != "-":
                bad.append(f"per_dispatch_values_differ_in({w.group(1) if w else 'unparsed'})")
        ctx.rm(o)
    return Verdict.from_findings(
        [Finding("", b, b, known_of(b)) for b in bad], reported=reported, evidence=ev
    ).mark_checked(KNOWN)
