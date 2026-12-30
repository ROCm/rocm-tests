# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Output writing cost per short process (measurement).

A one-kernel program (opt_app many 1) without a profiler, then under --kernel-trace with rocpd and with CSV output, to
the test's work directory and to /dev/shm; with strace on the node, the fsync and fdatasync calls of each profiled run
are counted too. Seconds per process and fsync counts are reported as metrics. Passes when every configuration ran:
the unprofiled run exited 0 (else INFRA_ERROR), every profiled run exited 0 and wrote at least one output file into its
directory, and every strace run exited 0 (a profiled run that fails, writes nothing, or fails under strace is a new
failure; strace that cannot trace on this node, ptrace refused, leaves the fsync count out and is reported).
"""

from __future__ import annotations

import posixpath
import re

from tests.common.profiler.command import join
from tests.common.profiler.verdict import Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import measurement_verdict, opt_app_ok, run_problem, tail

SHM = "/dev/shm"  # nosec B108 - the tmpfs output target this case measures
PTRACE_REFUSED = re.compile(r"strace: .*(Operation not permitted|ptrace)", re.I)


def fsync_calls(strace_summary: str) -> int:
    """Calls (4th column) of the fsync and fdatasync rows of an `strace -c` summary."""
    n = 0
    for line in (strace_summary or "").splitlines():
        if re.search(r"fsync|fdatasync", line):
            f = line.split()
            if len(f) >= 4 and f[3].isdigit():
                n += int(f[3])
    return n


def run(ctx: CaseContext) -> Verdict:
    exe = ctx.binaries["opt_app"]
    app = [exe, "many", "1"]
    base = ctx.run(app, cwd=ctx.work, timeout=300, label="none")
    v = opt_app_ok(ctx, base.output, "none")
    if v:
        return v
    if base.rc != 0:
        return measurement_verdict(
            [run_problem("none", profiled=False, rc=base.rc, need_value=False)], evidence={}, metrics={}
        )
    has_strace = ctx.sh("command -v strace").ok
    ev, metrics = {"no_profiler_s": base.duration}, {"output_write_no_profiler_s": base.duration}
    problems, reported = [], []
    for f in ("rocpd", "csv"):
        for where in ("disk", "shm"):
            o = ctx.path(f"o_{f}") if where == "disk" else f"{SHM}/{posixpath.basename(ctx.work)}_{f}"
            ctx.sh(f"rm -rf {join([o, o + '_s'])}")
            rr = ctx.run(
                [ctx.rocprofv3, "--kernel-trace", "-f", f, "-d", o, "-o", "run", "--", *app],
                cwd=ctx.work,
                timeout=300,
                label=f"{f}_{where}",
            )
            v = opt_app_ok(ctx, rr.output, f"{f}_{where}", ["many", "1"])
            if v:
                ctx.sh(f"rm -rf {join([o])}")
                return v
            files = output_files(ctx, o)
            problems.append(
                run_problem(
                    f"{f}_{where}",
                    profiled=True,
                    rc=rr.rc,
                    need_value=False,
                    why="" if files else f"no output file in {o}",
                )
            )
            fs: int | str = "na"
            if has_strace:
                st = ctx.path(f"st_{f}_{where}.txt")
                sr = ctx.run(
                    [
                        "strace",
                        "-f",
                        "-c",
                        "-e",
                        "trace=fsync,fdatasync",
                        "-o",
                        st,
                        ctx.rocprofv3,
                        "--kernel-trace",
                        "-f",
                        f,
                        "-d",
                        o + "_s",
                        "-o",
                        "run",
                        "--",
                        *app,
                    ],
                    cwd=ctx.work,
                    timeout=300,
                    label=f"strace_{f}_{where}",
                )
                if sr.rc != 0 and PTRACE_REFUSED.search(sr.output or ""):
                    reported.append(
                        f"strace_{f}_{where}: strace cannot trace here, fsync not counted: {tail(sr.output, 200)}"
                    )
                else:
                    problems.append(run_problem(f"strace_{f}_{where}", profiled=True, rc=sr.rc, need_value=False))
                    r = ctx.sh(f"cat {join([st])}")
                    fs = fsync_calls(r.stdout) if r.ok and sr.rc == 0 else "na"
            ctx.log(f"format={f} fs={where} rc={rr.rc} files={files} seconds={rr.duration} fsyncs={fs}")
            ev[f"{f}_{where}_s"], ev[f"{f}_{where}_fsync"], ev[f"{f}_{where}_files"] = rr.duration, fs, files
            metrics[f"output_write_{f}_{where}_s"] = rr.duration
            if isinstance(fs, int):
                metrics[f"output_write_{f}_{where}_fsyncs"] = float(fs)
            ctx.sh(f"rm -rf {join([o, o + '_s'])}")
    return measurement_verdict(
        [x for x in problems if x], evidence={**ev, "kind": "measurement"}, metrics=metrics, reported=reported
    )


def output_files(ctx: CaseContext, d: str) -> int:
    """Number of files rocprofv3 wrote under d (0 when d is missing)."""
    r = ctx.sh(f"find {join([d])} -type f 2>/dev/null | wc -l")
    try:
        return int(r.stdout.strip() or 0) if r.ok else 0
    except ValueError:
        return 0
