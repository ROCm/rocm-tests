# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""--perfetto-buffer-fill-policy reaches the tool and gives a readable file.

rocprofv3 --output-config writes the tool configuration it used; with --perfetto-buffer-fill-policy ring_buffer it must
say ring_buffer. Control: the same setting through the SDK variable ROCPROF_PERFETTO_BUFFER_FILL_POLICY (when the
control's configuration does not say ring_buffer the check cannot be used: INFRA_ERROR). With a Perfetto trace
processor, also the data: 40,000 kernels into a 2 MB ring buffer must leave a readable file (at least one k_tiny
kernel slice). Every profiled run must exit 0 (a non-zero exit or a signal is a new failure, also when the file was
written); the 40,000-kernel ring-buffer run killed by SIGSEGV whose crash output names rocprofiler-sdk's
``pool<...>::release(`` is the known signal-pool crash (``signal_pool_release_crash``), that run and that frame only.
"""

from __future__ import annotations

from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler._constants import SIGNAL_POOL_RELEASE
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import (
    check,
    first_file,
    opt_app_ok,
    pftrace_kernels,
    run_exit,
    trace_processor,
    with_problems,
)

KNOWN = "perfetto_fill_policy"
ENV = {"ROCPROF_PERFETTO_BUFFER_FILL_POLICY": "ring_buffer"}


def judge(option: str, data: int | None, data_checked: bool) -> list[str]:
    bad = [] if option == "ring_buffer" else ["option_not_forwarded"]
    if data_checked and not data:
        bad.append("ring_buffer_file_unreadable")
    return bad


def run(ctx: CaseContext) -> Verdict:
    exe = ctx.binaries["opt_app"]
    cfg, problems = {}, []
    for name, opts, env in (
        ("opt", ["--perfetto-buffer-fill-policy", "ring_buffer"], None),
        ("env", [], ENV),
    ):
        d = ctx.path(name)
        rr = ctx.run(
            [
                ctx.rocprofv3,
                "--kernel-trace",
                "-f",
                "pftrace",
                *opts,
                "--output-config",
                "-d",
                d,
                "-o",
                "run",
                "--",
                exe,
                "many",
                "100",
            ],
            cwd=ctx.work,
            timeout=300,
            env=env,
            label=name,
        )
        v = opt_app_ok(ctx, rr.output, name, ["many", "100"])
        if v:
            return v
        problems.append(run_exit(rr, name))
        f = first_file(ctx, d, "config.json")
        cfg[name] = str(check(ctx, "find_key", f, "fill_policy").get("value") or "") if f else "none"
        ctx.rm(d)
    o, e = cfg["opt"], cfg["env"]
    ctx.log(f"config fill policy: option={o} sdk_variable={e}")
    ev = {"option": o, "sdk_variable": e}
    if e != "ring_buffer":
        v = Verdict(INFRA_ERROR, reason=f"config check not usable (option={o}, sdk_variable={e})", evidence=ev)
        return with_problems(v, problems)
    data, checked = None, False
    if trace_processor(ctx):
        checked = True
        d = ctx.path("ring")
        rr = ctx.run(
            [
                ctx.rocprofv3,
                "--kernel-trace",
                "-f",
                "csv",
                "pftrace",
                "--perfetto-buffer-size",
                "2048",
                "-d",
                d,
                "-o",
                "run",
                "--",
                exe,
                "many",
                "40000",
            ],
            cwd=ctx.work,
            timeout=600,
            env=ENV,
            label="ring",
        )
        v = opt_app_ok(ctx, rr.output, "ring", ["many", "40000"])
        if v:
            return v
        problems.append(run_exit(rr, "ring", known=(SIGNAL_POOL_RELEASE,)))
        k = pftrace_kernels(ctx, first_file(ctx, d, ".pftrace"), "k_tiny%")
        data = k.get("count")
        ev["ring_buffer_readable_kernels"] = data
        ctx.log(f"2 MB ring buffer, 40,000 kernels: {k}")
        ctx.rm(d)
    else:
        ev["data"] = "not_checked(no trace processor)"
    bad = judge(o, data, checked)
    v = Verdict.from_findings([Finding("", b, f"option={o} sdk_variable={e}", KNOWN) for b in bad], evidence=ev)
    return with_problems(v.mark_checked(KNOWN), problems)
