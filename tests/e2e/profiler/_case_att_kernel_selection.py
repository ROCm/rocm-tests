# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Thread-trace kernel selection on one GPU.

att_sel launches six kernels in a fixed order of 18 dispatches, one at a time, each filling the GPU:
  1:A 2:B 3:A 4:V 5:G1 6:A 7:B 8:G2 9:V 10:A 11:B 12:O 13:G1 14:A 15:V 16:B 17:G2 18:O
  (A alpha_kernel, V alpha_kernel_v2, B beta_kernel, G1/G2 gamma_kernel<1>/<2>, O omega_kernel)
Per-dispatch thread trace traces the first launch of each selected kernel unless --kernel-iteration-range says
otherwise (launches counted per kernel from 1); the regex is matched against the demangled name with arguments, or with
--mangled-kernels the symbol name. Checks, each a rocprofv3 --att run:
  selection: 18 regex, exclude, name-format and iteration-range cases trace exactly the expected dispatches;
  invalid input: an invalid regex and the ranges [4-2] and [0] are reported (an error or warning naming the regex or
    range), not an application abort or a silent run (the known defect: the regex run aborts with SIGABRT, the range
    runs exit 0 without a message; a hang, another crash or exit, or a silent regex run is new);
  consecutive kernels: --att-consecutive-kernels N, dispatches traced per targeted launch: reported, not judged (the
    documentation promises N dispatches will be in the trace, not only N).
Each run has ATT_RUN_LIMIT seconds (a normal run takes a few seconds). A default run killed at the limit is a failure
(the run hung; GPU page faults of the traced process in the kernel log are quoted) and ends the case, since every
later run would hang the same way. On gfx1151 the hang is the known multi-kernel thread-trace fault only with its
signature: a page fault of the traced process at the thread-trace address 0x700000000000 in the kernel log, or
rocprofv3's queue-sync timeout line in the run's console; a hang without either, or on another GPU, is new.
"""

from __future__ import annotations

import re

from tests.common.profiler.command import join
from tests.common.profiler.hw_profile import shell_rc, supports
from tests.common.profiler.verdict import FAIL, INFRA_ERROR, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext

SELECTION = [
    ("S01_default", "1 2 4 5 8 12", []),
    ("S02_include_substring", "1 4", ["--kernel-include-regex", "alpha"]),
    ("S03_include_with_paren", "1", ["--kernel-include-regex", r"alpha_kernel\("]),
    ("S04_anchored_full_name", "", ["--kernel-include-regex", "^alpha_kernel$"]),
    ("S05_anchored_truncated", "1", ["--kernel-include-regex", "^alpha_kernel$", "--truncate-kernels"]),
    ("S06_include_and_exclude", "1", ["--kernel-include-regex", "alpha", "--kernel-exclude-regex", "v2"]),
    ("S07_exclude_only", "2 5 8 12", ["--kernel-exclude-regex", "alpha"]),
    ("S08_template_family", "5 8", ["--kernel-include-regex", "gamma"]),
    ("S09_template_instance", "5", ["--kernel-include-regex", "gamma_kernel<1>"]),
    ("S10_mangled", "1", ["--kernel-include-regex", "_Z12alpha_kernelPfi", "--mangled-kernels"]),
    ("S11_alternation", "2 12", ["--kernel-include-regex", "beta|omega"]),
    ("S12_range", "3 6 10", ["--kernel-include-regex", r"alpha_kernel\(", "--kernel-iteration-range", "[2-4]"]),
    ("S13_range_two_kernels", "3 6 9 15", ["--kernel-include-regex", "alpha", "--kernel-iteration-range", "[2-3]"]),
    ("S14_range_past_last", "16", ["--kernel-include-regex", "beta", "--kernel-iteration-range", "[4-10]"]),
    (
        "S15_range_list",
        "1 3 10 14",
        ["--kernel-include-regex", r"alpha_kernel\(", "--kernel-iteration-range", "[1-2],[4-5]"],
    ),
    ("S16_range_every_kernel", "3 7 9 13 17 18", ["--kernel-iteration-range", "[2]"]),
    ("S17_range_no_brackets", "3 6", ["--kernel-include-regex", r"alpha_kernel\(", "--kernel-iteration-range", "2-3"]),
    ("S18_range_spaces", "3 10", ["--kernel-include-regex", r"alpha_kernel\(", "--kernel-iteration-range", "2", "4"]),
]
INVALID = [
    ("I01_invalid_regex", "regex|regular expression", ["--kernel-include-regex", "alpha_kernel("]),
    ("I02_reversed_range", "range|iteration", ["--kernel-include-regex", "beta", "--kernel-iteration-range", "[4-2]"]),
    ("I03_zero_range", "range|iteration", ["--kernel-include-regex", "beta", "--kernel-iteration-range", "[0]"]),
]
CONSECUTIVE = [  # (name, expected first ids, N, dispatches per output, options)
    ("C01_beta_n3", "2", 3, 3, ["--kernel-include-regex", "beta"]),
    (
        "C02_beta_every_launch_n3",
        "2 7 11 16",
        3,
        3,
        ["--kernel-include-regex", "beta", "--kernel-iteration-range", "[1-4]"],
    ),
    ("C03_omega_n1", "12", 1, 1, ["--kernel-include-regex", "omega"]),
    ("C04_last_dispatch_n3", "18", 3, 1, ["--kernel-include-regex", "omega", "--kernel-iteration-range", "[2]"]),
]
ABORT_RC = {134, 136, 137, 139}
ATT_RUN_LIMIT = 180.0
WARN = re.compile(r"warn|error|invalid|ignor", re.I)


def reported(rc: int, log: str, words: str) -> bool:
    """The run did not abort and a warning or error line (other than the abort's own) names one of the words."""
    if rc in ABORT_RC:
        return False
    lines = [x for x in log.splitlines() if not re.search(r"terminate called|what\(\)", x)]
    return any(WARN.search(x) and re.search(words, x, re.I) for x in lines)


def invalid_outcome(name: str, rc: int, timed_out: bool, log: str, words: str) -> tuple[str, str | None]:
    """(check, known key) of an invalid-input run; check "" when the input was reported. The known defect: the invalid
    regex (I01) aborts the application (SIGABRT), the ranges (I02, I03) run to exit 0 without a message; a hang, a
    crash or another exit is new."""
    if timed_out:
        return "invalid_input_hang", None
    if reported(rc, log, words):
        return "", None
    if rc in ABORT_RC:
        return "invalid_input_abort", "att_selection_invalid_input" if name.startswith("I01") and rc == 134 else None
    if rc == 0:
        return "invalid_input_silent", None if name.startswith("I01") else "att_selection_invalid_input"
    return f"invalid_input_failed_rc{rc}", None


def own_faults(lines: list[str], pids: list[int]) -> list[str]:
    """Kernel log lines of GPU page faults of the given processes: each '[gfxhub] page fault' line with the 'Process
    <name> pid <pid>' line after it."""
    out = []
    for i, x in enumerate(lines):
        if "page fault" in x and i + 1 < len(lines):
            m = re.search(r"Process \S+ pid (\d+)", lines[i + 1])
            if m and int(m.group(1)) in pids:
                out += [x.strip(), lines[i + 1].strip()]
    return out


ATT_FAULT_KEY = "att_multi_kernel_fault"
ATT_FAULT_ADDRESS = re.compile(r"page starting at address 0x0*700000000000\b")
QUEUE_SYNC_TIMEOUT = re.compile(r"Timeout while waiting for queue sync: \d+ kernels? still active")


def att_fault_lines(lines: list[str], pids: list[int]) -> list[str]:
    """Address lines of the traced processes' GPU page faults at the thread-trace address (the 'in page starting at
    address' line within three lines of the fault's 'Process <name> pid <pid>' line)."""
    out = []
    for i, x in enumerate(lines):
        m = re.search(r"Process \S+ pid (\d+)", x)
        if m and int(m.group(1)) in pids:
            out += [y.strip() for y in lines[i + 1 : i + 4] if ATT_FAULT_ADDRESS.search(y)]
    return out


def att_fault_known(gfx: str, att_faults: list[str], console: str) -> str | None:
    """The known key of a hung default run: gfx1151 with the thread-trace page fault or the queue-sync timeout."""
    if not str(gfx).startswith("gfx1151"):
        return None
    return ATT_FAULT_KEY if att_faults or QUEUE_SYNC_TIMEOUT.search(console or "") else None


def hung_default_run(rc: int, timed_out: bool, faults: list[str], known: str | None = None) -> Verdict | None:
    """The verdict when the default run was killed at the run limit, else None."""
    if not timed_out:
        return None
    seen = "; ".join(faults[:4]) if faults else "no GPU page fault of the process in the kernel log"
    return Verdict(
        FAIL,
        findings=[
            Finding(
                "S01_default",
                "default_run_hung",
                f"rocprofv3 --att with default settings did not finish in {ATT_RUN_LIMIT:g} s (rc {rc}); {seen}",
                known,
            )
        ],
        evidence={"S01_default_rc": rc, "gpu_page_fault_lines": len(faults) // 2},
    )


def run(ctx: CaseContext) -> Verdict:  # noqa: C901 - the script's three groups of runs in order
    if not supports("att", ctx.hw()):
        return Verdict(UNSUPPORTED, reason=f"thread trace not supported on {ctx.hw().get('gfx') or 'this GPU'}")
    exe = ctx.binaries["att_sel"]
    findings, n, n_ok = [], 0, 0

    last: dict = {}

    def att(name: str, opts: list[str]):
        d = ctx.path(name)
        rr = ctx.run(
            [ctx.rocprofv3, "--att", *opts, "-d", d, "-o", "run", "--", exe],
            cwd=ctx.work,
            timeout=ATT_RUN_LIMIT,
            label=name,
        )
        last.update(timed_out=rr.timed_out, pids=list(rr.pids))
        return d, shell_rc(rr.rc), rr.output

    def att_tool(*args: str) -> str:
        return ctx.tool("att_check.py", *args)

    ref = None
    mark = ctx.node.klog().get("mark")
    for name, want, opts in SELECTION:
        d, rc, console = att(name, opts)
        n += 1
        if name == "S01_default" and last["timed_out"]:
            lines = ctx.node.klog(since=mark).get("lines", []) if mark is not None else []
            faults = own_faults(lines, last["pids"])
            key = att_fault_known(ctx.hw().get("gfx") or "", att_fault_lines(lines, last["pids"]), console)
            sync = QUEUE_SYNC_TIMEOUT.search(console or "")
            ctx.log(
                f"{name} rc={rc} killed at the {ATT_RUN_LIMIT:g} s run limit; "
                + (" | ".join(faults) or "no fault")
                + (f"; console: {sync.group(0)}" if sync else "")
            )
            ctx.rm(d)
            return hung_default_run(rc, True, faults, key)
        r = att_tool("sel", d, want)
        ctx.log(f"{name} rc={rc} want=[{want or '-'}] {r} opts=[{' '.join(opts)}]")
        if rc == 0 and r.rsplit("match=", 1)[-1] == "1":
            n_ok += 1
        else:
            findings.append(Finding(name, "selection_differs_from_documented", f"rc {rc}, want [{want or '-'}], {r}"))
        ctx.sh(f"find {join([d])} -name '*.att' -delete")
        if name == "S01_default":
            ref = att_tool("ref", d)
            try:
                ok = float(ref) > 0
            except ValueError:
                ok = False
            if not ok:
                return Verdict(INFRA_ERROR, reason="no decoded thread trace in the default run (decoder missing?)")
    for name, words, opts in INVALID:
        d, rc, log = att(name, opts)
        n += 1
        traced = att_tool("sel", d, "").split(" match=")[0]
        first = next((x for x in log.splitlines() if re.search(r"what\(\)|^[EWF][0-9]{4}", x)), "")[:100]
        check, key = invalid_outcome(name, rc, last["timed_out"], log, words)
        if not check:
            n_ok += 1
        else:
            findings.append(Finding(name, check, f"rc {rc}, traced {traced}, first '{first}'", key))
        ctx.log(f"{name} rc={rc} {check or 'reported'} traced={traced} first='{first}'")
        ctx.rm(d)
    cons_rep = []
    for name, want, k, per, opts in CONSECUTIVE:
        d, rc, log = att(name, [*opts, "--att-consecutive-kernels", str(k)])
        r = att_tool("cons", d, want, str(per), ref or "0")
        ctx.log(
            f"{name} rc={rc} N={k} want_outputs=[{want}] want_dispatches_each={per} {r} "
            f"cutoff_lines={log.count('Wave incomplete')} (reported, not judged)"
        )
        disp = r.split("dispatches_per_output=", 1)[-1].split(" ")[0] if "dispatches_per_output=" in r else "-"
        cons_rep.append(f"{name.split('_')[0]}:N={k}:rc={rc}:dispatches={disp.replace(',', '+')}")
        if rc != 0:
            findings.append(Finding(name, f"rc_{rc}", f"--att-consecutive-kernels {k} run failed (rc {rc})"))
        ctx.rm(d)
    v = Verdict.from_findings(
        findings,
        reported=["consecutive kernels (documented as at least N dispatches): " + ",".join(cons_rep)],
        evidence={"checks": n, "as_documented": n_ok, "waves_per_dispatch": ref},
    ).mark_checked("att_selection_invalid_input")
    if str(ctx.hw().get("gfx") or "").startswith("gfx1151"):
        return v.mark_checked(ATT_FAULT_KEY)
    return v.mark_not_applicable(ATT_FAULT_KEY, "seen on gfx1151 only")
