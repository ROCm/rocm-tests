# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Perfetto output of per-dispatch counters against the dispatch count.

counter_dispatch launches N one-workgroup kernels; each runs under rocprofv3 --pmc SQ_WAVES with Perfetto output and, as
the control, with CSV output, for N = 250, 500 and 1,000. At N = 1,000 the recommended path is checked too: --pmc with
rocpd output, then rocpd convert -f pftrace with its defaults. Oracle: from N = 500 to 1,000 the Perfetto file grows at
most 3x and its counter samples (with a trace processor) stay below 20 N; the converted trace also stays below 20 N
samples, its largest counter value is no larger than the largest per-dispatch value in the CSV, and the trace processor
reports no data loss; in one run at N = 250 with CSV, rocpd and Perfetto output, every dispatch has the CSV's SQ_WAVES
value in the rocpd database, in the direct Perfetto file and in the rocpd convert of that database; the CSV reference
itself holds one add_one row per dispatch (N) with SQ_WAVES = 64 threads / wave size (1 at wave64, 2 at wave32). Wall
times are reported. The trace processor is ROCM_TEST_PROFILER_TRACE_PROCESSOR (a trace_processor_shell on the node,
provisioned once per session by the area); without it the Perfetto sample, value and loss checks cannot run, while the
runs, the convert, the CSV reference and the rocpd per-dispatch values are still judged, and a run that would pass is
INCONCLUSIVE (never PASS); a query that fails on a file is reported and an otherwise passing run is INCONCLUSIVE (that
output's checks did not run). rocpd belongs to the ROCm build under test: without it the case is INFRA_ERROR. Only the
scaling defect's own symptoms are the known defect (Perfetto growth and samples, whole-run totals and unreported loss
after convert, per-dispatch values wrong only in the Perfetto outputs); a failed run or convert (also the N = 250
convert), a reported loss, a wrong CSV reference or wrong values in rocpd are new.
"""

from __future__ import annotations

import os
import re

from tests.common.profiler.command import join
from tests.common.profiler.verdict import FAIL, INCONCLUSIVE, PASS, Finding, Verdict, missing_tool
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


TPQ_FAILED = "TPQ_FAILED"


def tp_failure(out: str) -> str:
    """Why profile_tools.py tpq failed ('' when it did not)."""
    return (out[len(TPQ_FAILED) :].strip() or "failed") if out.startswith(TPQ_FAILED) else ""


def csv_reference_check(line: str, n: int, wave_size: int | None) -> str | None:
    """The CSV reference's finding ('rows=<k> values=<v>:<c>,...' of the add_one rows), None when it holds N rows of
    the right SQ_WAVES value (64 threads / wave size; 1 or 2 when the wave size is unknown)."""
    want = {float(-(-64 // wave_size))} if wave_size else {1.0, 2.0}
    m = re.search(r"rows=(\d+) values=(\S*)", line or "")
    if not m:
        return f"per_dispatch_csv_reference_unreadable({(line or 'no output')[:60]})"
    rows = int(m.group(1))
    vals = {float(v.split(":")[0]) for v in m.group(2).split(",") if ":" in v}
    if rows != n or len(vals) != 1 or not vals <= want:
        return f"per_dispatch_csv_reference_wrong(rows={rows}_of_{n},values={m.group(2)})"
    return None


def per_dispatch_items(wrong: str, invalid: set[str]) -> list[str]:
    """The per-dispatch finding from check_counter_rows' wrong= field, without the outputs whose input is not valid
    (a failed convert or trace-processor query writes an empty points file: every dispatch would differ)."""
    outs = [x for x in wrong.split(",") if x and x != "-" and x not in invalid] if wrong != "unparsed" else ["unparsed"]
    return [f"per_dispatch_values_differ_in({','.join(outs)})"] if outs else []


def finish(bad: list[str], reported: list[str], ev: dict, tp_failed: list[str], tp_missing: str = "") -> Verdict:
    """The verdict: findings from *bad*; a would-be PASS without a trace processor (*tp_missing*: why) or with a failed
    trace-processor query is INCONCLUSIVE."""
    v = Verdict.from_findings([Finding("", b, b, known_of(b)) for b in bad], reported=reported, evidence=ev)
    v.reported += [f"trace processor failed on {x}" for x in tp_failed]
    if v.status == PASS and tp_missing:
        return Verdict(
            INCONCLUSIVE,
            reason=f"no trace processor ({tp_missing}): the Perfetto sample, value and loss checks did not run; "
            "the runs, the convert, the CSV reference and the rocpd values passed",
            reported=v.reported,
            evidence=ev,
        )
    if v.status == PASS and tp_failed:
        return Verdict(
            INCONCLUSIVE,
            reason="the trace processor failed, so these checks did not run: " + "; ".join(tp_failed)[:300],
            reported=v.reported,
            evidence=ev,
        )
    return v.mark_checked(KNOWN)


def run(ctx: CaseContext) -> Verdict:  # noqa: C901 - the script's three stages in order
    v = need_counters(ctx, "SQ_WAVES")
    if v:
        return v
    exe = ctx.binaries["counter_dispatch"]
    tp = os.environ.get(TP_ENV, "")
    tp_ok = bool(tp) and ctx.sh(f"test -x {join([tp])}").ok
    tp_missing = "" if tp_ok else (f"{TP_ENV}={tp} is not executable on the node" if tp else f"{TP_ENV} not set")
    rocpd = f"{ctx.node.rock_dir}/bin/rocpd"
    if not ctx.sh(f"test -x {join([rocpd])}").ok:
        return missing_tool("rocpd", rock=True, detail=f"{rocpd} not found")

    tp_failed: list[str] = []

    def tpq(trace: str, sql: str, out: str | None = None) -> str:
        res = ctx.tool("profile_tools.py", "tpq", tp, trace, sql, *([out] if out else []))
        why = tp_failure(res)
        if why:
            tp_failed.append(f"{trace.rsplit('/', 1)[-1]} ({why})")
            return TPQ_FAILED
        return res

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
        s[n] = "" if s[n] == TPQ_FAILED else s[n]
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
        cs, cv, loss = (
            tpq(f"{dconv}/{c}", q)
            for q in (
                "select count(*) from counter;",
                "select cast(max(value) as int) from counter;",
                "select ifnull(sum(value), 0) from stats where severity = 'data_loss' and value > 0;",
            )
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
        invalid: set[str] = set()
        if cr.rc != 0 or not cf:
            bad.append(f"per_dispatch_convert_failed(rc{cr.rc},pftrace={'yes' if cf else 'no'})")
            invalid.add("convert")
        q = "select ts, value, count(*) copies from counter group by ts, value;"
        if not tp_ok:  # the Perfetto outputs cannot be read: CSV against rocpd only
            invalid |= {"direct", "convert"}
            ctx.sh(f": > {join([o + '/direct_points.csv'])}")
            ev[f"per_dispatch_perfetto_{n}"] = "not_checked(no trace processor)"
        elif tpq(f"{o}/{pf}", q, f"{o}/direct_points.csv") == TPQ_FAILED:
            invalid.add("direct")
        if "convert" not in invalid:
            if tpq(f"{cvd}/{cf}", q, f"{o}/converted_points.csv") == TPQ_FAILED:
                invalid.add("convert")
        else:
            ctx.sh(f": > {join([o + '/converted_points.csv'])}")
        ref = ctx.tool("check_counter_rows.py", "--csv-ref", f"{o}/{cc}", "add_one")
        ws = ctx.hw().get("wave_size")
        ref_bad = csv_reference_check(ref, n, int(ws) if str(ws or "").isdigit() else None)
        ev[f"csv_reference_{n}"] = ref.replace(" ", ",")
        if ref_bad:
            bad.append(ref_bad)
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
        bad += per_dispatch_items(w.group(1) if w else "unparsed", invalid)
    ctx.rm(o)
    return finish(bad, reported, ev, tp_failed, tp_missing)
