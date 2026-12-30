# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""rocprofv3 --attach: a target that exits while its detach output is being written, with and without
--attach-sync-output.

A process that exits while the detach still writes its output aborts, with or without --attach-sync-output; without the
option the detach returns at once and the output is written in the background inside the target, so rocprofv3 has
already printed "Detaching from PID ... :: success" and exits 0. The option adds the tree case: the detach of a process
tree is sequential, so later children are still being detached when they exit. That depends on the capture length and
the GPU's speed: tree_sync (4 s capture) is not required to fail; tree_sync_8s is the tree trigger on fast GPUs.
attach_target (ROCP_TOOL_ATTACH=1) runs <seconds> of short kernels; with children it forks and execs that many GPU
children and uses no GPU itself. rocprofv3 --pid <target> --attach-duration-msec <ms> <options> -f rocpd -o run_%pid%.
Configs (ROCM_TEST_PROFILER_REPEATS runs of the trigger configs, default 3; 2 of each control):
  single_exit         one process that exits 7 s after start (during its detach), 4 s capture, sync output, kernel+HIP
                      runtime trace, --pmc
  single_nosync_exit  the same without --attach-sync-output
  tree_sync           parent + 2 GPU children (12 s), 4 s capture, sync output, kernel+HIP runtime trace, --pmc
  tree_sync_8s        parent + 2 GPU children (16 s), 8 s capture, same options
  single_sync         one process running 12 s (detach output done before it exits), 4 s capture        control
  tree_nosync         the 8 s tree (16 s children) without --attach-sync-output                         control
A GPU process passes when it printed DONE, exited 0, printed no abort message and its database has kernel rows (and
counter rows with --pmc). A failed trigger config is the known defect only when every failed run's first abort line is
the rocpd schema check (generateRocpd.cpp read_schema_file) with no hang and rocprofv3 not killed; another abort line is
new (trigger_failed_with_other_abort). Target and rocprofv3 run as root (sudo -n) unless the node user is root. On
gfx1151 the tree_nosync control's timing does not hold (its background detach output is still written at the children's
exit), so there a tree_nosync failure with the known abort signature is the known defect; any other control failure is
new.
"""

from __future__ import annotations

import re

from tests.common.profiler.hw_profile import counter
from tests.common.profiler.priv import require_root_or_sudo
from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext

ATT = ["--attach-duration-msec", "4000"]
ATT8 = ["--attach-duration-msec", "8000"]
TRACE = ["--kernel-trace", "--hip-runtime-trace"]


def configs(n: int) -> dict:
    """name: (GPU processes, target seconds, rocprofv3 options, runs, trigger)."""
    return {
        "single_exit": (1, 7, [*ATT, "--attach-sync-output", *TRACE], n, True),
        "single_nosync_exit": (1, 7, [*ATT, *TRACE], n, True),
        "tree_sync": (2, 12, [*ATT, "--attach-sync-output", *TRACE], n, True),
        "tree_sync_8s": (2, 16, [*ATT8, "--attach-sync-output", *TRACE], n, True),
        "single_sync": (1, 12, [*ATT, "--attach-sync-output", *TRACE], 2, False),
        "tree_nosync": (2, 16, [*ATT8, *TRACE], 2, False),
    }


# Controls whose timing does not hold on some GPUs: tree_nosync assumes each child's background detach output (8 s
# capture) is written before the children exit at 16 s; on gfx1151 the rocpd write takes longer (9 of 10 runs abort at
# the children's exit with the known signature; with 24 s children none), so there it is the known defect in a control.
CONTROL_TIMING = {"tree_nosync": ("gfx1151",)}
SCHEMA_ABORT = re.compile(r"generateRocpd\.cpp:\d+\] \[read_schema_file\] rocpd_sql_load_schema")


def known_in_control(cfg: dict, name: str, runs: list[dict], gfx: str) -> bool:
    """Every failed run of a control listed for this GPU aborted with the rocpd schema check, did not hang, rocprofv3
    was not killed, and every GPU process printed DONE."""
    if gfx not in CONTROL_TIMING.get(name, ()):
        return False
    kids = cfg[name][0]
    return all(
        x["aborted"]
        and not x["hung"]
        and x["prof_rc"] not in (124, 137, -9)
        and x["done"] == f"{kids}/{kids}"
        and SCHEMA_ABORT.search(str(x["signature"]))
        for x in runs
    )


def known_trigger_failure(runs: list[dict]) -> bool:
    """Every failed run of a trigger config aborted with the rocpd schema check (the known defect's signature), did not
    hang, and rocprofv3 was not killed."""
    return all(
        SCHEMA_ABORT.search(str(x["signature"])) and not x["hung"] and x["prof_rc"] not in (124, 137, -9) for x in runs
    )


def judge(cfg: dict, fails: dict, gfx: str = "") -> list[Finding]:
    """A failed control is new (unless known_in_control); a trigger run that failed without an abort message (rocprofv3
    hung, output lost, a child failed) is not the known abort and is new; a failed trigger is the known defect only
    when every failed run carries the rocpd schema abort (known_trigger_failure), any other abort is new."""
    out = []
    for name, rs in fails.items():
        trigger = cfg[name][4]
        detail = f"{len(rs)} of {cfg[name][3]} runs; first: " + " ".join(
            f"{k}={rs[0].get(k)}"
            for k in ("prof_rc", "target_rc", "detach_success", "hung", "done", "aborted", "lost_output", "signature")
        )
        if not trigger:
            if known_in_control(cfg, name, rs, gfx):
                out.append(
                    Finding(
                        name,
                        f"target_aborted_during_detach_output_in_control_on_{gfx}",
                        detail,
                        "attach_exit_during_detach",
                    )
                )
            else:
                out.append(Finding(name, "fails_without_the_trigger", detail))
        elif any(not x["aborted"] for x in rs):
            out.append(Finding(name, "failed_without_abort_message", detail))
        elif known_trigger_failure(rs):
            out.append(Finding(name, "target_aborted_during_detach_output", detail, "attach_exit_during_detach"))
        else:
            out.append(Finding(name, "trigger_failed_with_other_abort", detail))
    return out


def run(ctx: CaseContext) -> Verdict:
    require_root_or_sudo(ctx.facts(), "rocprofv3 --attach under ptrace_scope=1")
    hw = ctx.hw()
    pmc = [c for c in (counter("SQ_WAVES", hw), counter("GRBM_GUI_ACTIVE", hw)) if c]
    exe = ctx.binaries["attach_target"]
    driver = f"{ctx.src}/attach_duration_driver.py"
    cfg = configs(repeats(3))
    fails: dict = {}
    for name, (kids, secs, opts, runs, _trigger) in cfg.items():
        for i in range(runs):
            args = [
                "--binary",
                exe,
                "--dir",
                ctx.path(name, str(i)),
                "--rocprofv3",
                ctx.rocprofv3,
                "--kids",
                str(kids),
                "--seconds",
                str(secs),
                *[x for c in pmc for x in ("--pmc", c)],
                "--",
                *opts,
            ]
            _, r = ctx.node.python_script(
                driver, args, timeout=secs * 2 + 360, stall=ctx.case.stall, label=f"{name}_{i}"
            )
            ctx.log(f"{name:18} run {i} " + " ".join(f"{k}={v}" for k, v in r.items() if not k.endswith("_tail")))
            if r["verdict"] == "no_start":
                return Verdict(INFRA_ERROR, reason=f"the target did not start ({name})")
            if r["verdict"] == "FAIL":
                fails.setdefault(name, []).append(r)
    ev = {
        "configs": len(cfg),
        "pmc": ",".join(pmc) or "-",
        **{f"{n}_failed": f"{len(fails.get(n, []))}/{cfg[n][3]}" for n in cfg},
    }
    return Verdict.from_findings(judge(cfg, fails, hw.get("gfx", "")), evidence=ev).mark_checked(
        "attach_exit_during_detach"
    )
