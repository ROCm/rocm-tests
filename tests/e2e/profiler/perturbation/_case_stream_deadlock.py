# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Stream create/destroy cycles under the queue-replacement path (heavy).

stream_cycle_repro creates a stream, runs one kernel, polls for completion and destroys the stream, 30 times. Under
--sys-trace and --hip-runtime-trace the profiler replaces each new HIP queue; a queue created while a HIP completion
callback of the destroyed stream is pending can deadlock the process. A run counts as hung when its output stops for
60 s; the hung process's thread stacks are saved with gdb (needs gdb and root or passwordless sudo) and matched to the
known deadlock: ROCr's async-events thread blocked on a lock inside HIP while another thread waits in hipStreamCreate.
A hang with other stacks is new; one without stacks cannot be classified (it counts as the known deadlock only next to
a classified one). On a node without gdb the stack capture is skipped with a note, and a hang under --sys-trace or
--hip-runtime-trace counts as the known deadlock (a hang under --kernel-trace stays new). Modes: no profiler and
--kernel-trace (2 runs each, controls), --sys-trace and --hip-runtime-trace (ROCM_TEST_PROFILER_REPEATS runs each,
default 20), --sys-trace with every stream kept alive (2 runs). Oracle: 0 hangs under --sys-trace, --hip-runtime-trace,
--kernel-trace and the kept-alive --sys-trace control, and every run there exits 0 with DONE; the unprofiled runs must
complete (else INFRA_ERROR). The kept-alive control destroys no stream, so a hang there counts as the known deadlock
only with the deadlock's own stacks (otherwise new: a second deadlock or a wrong classifier).
On gfx1151 a hang without stacks has a second explanation the stacks would separate: the open launch-loop hang of
that GPU under --hip-runtime-trace (the HIP stream's hardware queue fills up behind a packet whose header was never
published). There a --hip-runtime-trace hang counts as the known deadlock only with the deadlock's stacks; a stackless
one is reported as ``hip_runtime_trace_queue_stall``, not judged. Stackless --sys-trace hangs keep the rule above.
"""

from __future__ import annotations

from tests.common.profiler.verdict import INFRA_ERROR, PASS, Finding, Verdict
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import checked, drive, no_result

MODES = ("none", "kernel", "sys", "hip_runtime", "sys_keep")
KNOWN = "stream_cycle_deadlock"
LEGACY = ("sys", "hip_runtime")  # the modes on the queue-replacement path, where the known deadlock happens
NO_GDB = "gdb not installed: stack capture skipped, hangs not classified by their stacks"
STALL_KEY = "hip_runtime_trace_queue_stall"
STALL_GFX = ("gfx1151",)


def judge(res: dict, gfx: str = "") -> Verdict:
    runs = res.get("runs", [])
    h = {m: sum(1 for r in runs if r["mode"] == m and r.get("hung")) for m in MODES}
    x = {
        m: sum(1 for r in runs if r["mode"] == m and not r.get("hung") and (r.get("rc") != 0 or not r.get("done")))
        for m in MODES
    }
    nrun = {m: sum(1 for r in runs if r["mode"] == m) for m in MODES}
    ev = {f"hangs_{m}": f"{h[m]}/{nrun[m]}" for m in MODES}
    ev["failed_exits"] = ",".join(f"{m}:{x[m]}" for m in MODES)
    if h["none"]:
        return Verdict(INFRA_ERROR, reason="hangs without profiler", evidence=ev)
    if x["none"]:
        return Verdict(INFRA_ERROR, reason="the reproducer fails without profiler", evidence=ev)
    judged = ("kernel", "sys", "hip_runtime", "sys_keep")
    if not any(h[m] for m in judged):
        if not any(x[m] for m in judged):
            return Verdict(PASS, evidence=ev)
        return Verdict.from_findings(
            [Finding(m, "runs_exit_without_DONE_under_profiler", f"{x[m]} runs (not a hang)") for m in judged if x[m]],
            evidence=ev,
        )
    hung = [r for r in runs if r.get("hung")]
    classes = [r.get("stacks") for r in hung]
    sa = classes.count("async_callback_deadlock")
    ev["hang_stacks"] = f"known:{sa},other:{classes.count('other_stack')},none:{classes.count('no_stack')}"
    no_gdb = res.get("gdb") is False
    reported = [NO_GDB] if no_gdb else []
    findings = []
    stall_gpu = gfx in STALL_GFX
    for r in hung:
        where, c = f"{r['mode']}.{r['run']}", r.get("stacks")
        if c == "async_callback_deadlock":
            findings.append(Finding(where, "deadlock", r.get("detail", ""), KNOWN))
        elif r["mode"] == "sys_keep":
            # no stream is destroyed here: only the deadlock's own stacks make it the known deadlock
            findings.append(Finding(where, "hang_with_streams_kept_alive", r.get("detail") or c or "no gdb stacks"))
        elif c == "other_stack":
            findings.append(Finding(where, "hang_with_other_stacks", r.get("detail", "")))
        elif stall_gpu and r["mode"] == "hip_runtime":
            why = NO_GDB if no_gdb else "no gdb stacks"
            reported.append(
                f"{STALL_KEY}: {where} under --hip-runtime-trace on {gfx}: hang without stacks ({why}) (not judged)"
            )
        elif no_gdb:
            findings.append(Finding(where, "unclassified_hang", NO_GDB, KNOWN if r["mode"] in LEGACY else None))
        else:
            findings.append(
                Finding(
                    where,
                    "unclassified_hang",
                    "no gdb stacks (needs gdb and root or passwordless sudo)",
                    KNOWN if sa else None,
                )
            )
    return Verdict.from_findings(findings, evidence=ev, reported=reported)


def run(ctx: CaseContext) -> Verdict:
    n = repeats(20)
    res, tail = drive(
        ctx,
        "stream_deadlock.py",
        {"bin": ctx.binaries["stream_cycle_repro"], "runs": n},
        timeout=7200 + 700 * max(0, 2 * n - 40),
    )
    if res is None:
        return no_result("stream_deadlock.py", tail)
    return checked(judge(res, str(ctx.hw().get("gfx", ""))), "stream_cycle_deadlock")
