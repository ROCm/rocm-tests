# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""How a profiler test judges the exit status of each run: the one rule every case uses.

A profiled run (rocprofv3, rocprof-sys, torch.profiler, ... on the program) that exits non-zero, is killed by a signal,
gives no exit status or hangs is a finding of the profiler test, even when the run printed its result line first (a
crash at exit is a defect too). The finding is tagged with a known-defect key only when the run's output carries that
defect's signature (and its exit status matches, when the signature names one); otherwise it is new. An unprofiled
(control) run that fails means the test cannot judge the profiler: the case reports INFRA_ERROR, never a profiler
finding.

  judge_exit(rc, profiled=..., where=..., text=..., hung=..., known=..., expected=...) -> ExitCheck | None
  judge_exits([...]) -> ExitReport (findings: profiled-run checks; control: unprofiled failures)
  crash_lines(text) -> the lines of a crashed run's output that name where it died (stack frames, glog F/E lines,
                       aborts, the rocprofiler-sdk pool release), for drivers to keep in the case output

``rc`` may be in shell form (128 + N for signal N, 124/137 for a time limit) or Python's negative form; ``None`` means
the run gave no exit status (it did not finish, or the driver did not record one). ``expected`` names the exit
statuses that are correct for this run (default: 0 only); a case whose run is documented to exit non-zero (a refusal,
an expected abort) lists that status there, or judges the run with ``refusal.refusal_outcome`` instead.

Checks: ``run_failed`` (profiled, non-zero exit or signal), ``hung`` (profiled, stopped at its time limit),
``no_exit_status`` (profiled, no status), ``control_failed`` / ``control_hung`` / ``control_no_exit_status``
(unprofiled).

Standard library only (staged to the GPU node and imported by the controller, Python 3.10 or newer).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
import re
import signal

TIME_LIMIT_RCS = frozenset({124, 137})


def shell_rc(rc: int | None) -> int | None:
    """rc in shell form: a negative (Python) status -N becomes 128 + N; None stays None."""
    if rc is None:
        return None
    return 128 - rc if rc < 0 else rc


def describe(rc: int | None) -> str:
    """'exit 1', 'signal 11 (SIGSEGV)', 'time limit (rc 124)' or 'no exit status'."""
    r = shell_rc(rc)
    if r is None:
        return "no exit status"
    if r in TIME_LIMIT_RCS:
        return f"time limit (rc {r})"
    if 128 < r <= 128 + 64:
        try:
            name = signal.Signals(r - 128).name
        except ValueError:
            name = "?"
        return f"signal {r - 128} ({name})"
    return f"exit {r}"


@dataclass(frozen=True)
class Signature:
    """A known defect's signature: the key of the area's defect table, a regex its output carries, and optionally the
    exit statuses (shell form) it shows up with."""

    key: str
    pattern: str
    rcs: frozenset[int] | None = None

    def matches(self, rc: int | None, text: str) -> bool:
        if self.rcs is not None and shell_rc(rc) not in self.rcs:
            return False
        return bool(re.search(self.pattern, text or "", re.M))


@dataclass(frozen=True)
class ExitCheck:
    """One failed exit-status check (same fields as verdict.Finding: where, check, detail, known)."""

    where: str
    check: str
    detail: str
    known: str | None = None
    profiled: bool = True


@dataclass
class ExitReport:
    findings: list[ExitCheck] = field(default_factory=list)  # profiled runs: profiler findings
    control: list[ExitCheck] = field(default_factory=list)  # unprofiled runs: the test cannot judge (INFRA_ERROR)

    @property
    def control_reason(self) -> str:
        """'' or one line naming the failed unprofiled runs (the INFRA_ERROR reason)."""
        if not self.control:
            return ""
        return "unprofiled run failed: " + "; ".join(f"{c.where}: {c.detail}" for c in self.control[:6])


CRASH_LINE = re.compile(
    r"^\s*#\d+\s|^[EF]\d{4} \d\d:\d\d|terminate called|what\(\)|Aborted|Segmentation fault|SIGSEGV|SIGABRT"
    r"|pool<.*>::release|Check failed|Fatal error|signal \d+|core dumped|HSA_STATUS_ERROR|Memory access fault"
    r"|^\s*PC: @|\*\*\* SIG[A-Z]+ received",
)
# rocprofv3 logs every output file it opens at error level: not where a run died, and it would crowd out the frames
NOT_CRASH_LINE = re.compile(r"\] Opened result file: ")


def crash_lines(text: str, last: int = 8, limit: int = 30) -> list[str]:
    """Lines of a run's output that name where it died (stack frames, the failure handler's signal and PC lines, glog
    error/fatal lines, aborts, the SDK's ``pool<>::release``), then its *last* lines: at most *limit* lines, each cut to
    300 characters."""
    lines = (text or "").splitlines()
    hits = [ln for ln in lines if CRASH_LINE.search(ln) and not NOT_CRASH_LINE.search(ln)]
    tail = [ln for ln in lines[-last:] if ln not in hits]
    return [ln[:300] for ln in (hits[-(limit - len(tail)) :] if hits else []) + tail][-limit:]


CRASH_PREFIX = "  crash: "


def crash_blocks(text: str) -> dict[str, list[str]]:
    """{driver line: the crash_lines a driver printed right after it, each as '  crash: <line>'} (controller side)."""
    out: dict[str, list[str]] = {}
    last = None
    for ln in (text or "").splitlines():
        if ln.startswith(CRASH_PREFIX):
            if last is not None:
                out.setdefault(last, []).append(ln[len(CRASH_PREFIX) :])
        else:
            last = ln
    return out


def _signatures(known: Iterable[Signature | tuple]) -> list[Signature]:
    out = []
    for k in known:
        if isinstance(k, Signature):
            out.append(k)
        else:
            key, pat, *rest = k
            rcs = rest[0] if rest else None
            out.append(Signature(key, pat, frozenset(rcs) if rcs is not None else None))
    return out


def judge_exit(
    rc: int | None,
    *,
    profiled: bool,
    where: str,
    text: str = "",
    hung: bool = False,
    known: Iterable[Signature | tuple] = (),
    expected: Iterable[int] = (0,),
) -> ExitCheck | None:
    """None when the run ended as expected; else the failed check (see the module docstring). *known*: Signature or
    (key, regex[, rcs]) tuples, matched against *text* in order; the first match tags a profiled run's check."""
    r = shell_rc(rc)
    if hung or (r in TIME_LIMIT_RCS and r not in set(expected)):
        check, detail = "hung", f"stopped at its time limit ({describe(rc) if r is not None else 'killed'})"
    elif r is None:
        check, detail = "no_exit_status", "the run gave no exit status"
    elif r in {shell_rc(e) for e in expected}:
        return None
    else:
        check, detail = "run_failed", describe(rc)
    if not profiled:
        return ExitCheck(where, f"control_{check}" if check != "run_failed" else "control_failed", detail, None, False)
    key = next((s.key for s in _signatures(known) if s.matches(rc, text)), None)
    return ExitCheck(where, check, detail, key, True)


def judge_exits(runs: Sequence[dict]) -> ExitReport:
    """Judge several runs; each dict holds judge_exit's keyword arguments plus ``rc``."""
    rep = ExitReport()
    for run in runs:
        kw = dict(run)
        c = judge_exit(kw.pop("rc", None), **kw)
        if c is None:
            continue
        (rep.findings if c.profiled else rep.control).append(c)
    return rep
