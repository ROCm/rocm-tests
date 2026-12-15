# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Validator base: the check collector, the effective-environment filter and the option-collapsing rules.

Replaces the legacy ``BaseValidator`` / ``FailureContext`` pair. Differences that matter to a test author:

- A failed check becomes a :class:`~tests.common.profiler.verdict.Finding` (``where`` = the output file or run,
  ``check`` = "<option> > <name>", ``detail`` = the evidence), so a known product defect can be tagged with its key and
  mapped to ``pytest.xfail`` by ``verdict.conclude``.
- A check that cannot run because an input is missing is BLOCKED (:class:`ValidatorBlockedError`), never a pass.
- pandas is optional: it is imported by :func:`require_pandas` when a validator needs it, and a node without it gives
  BLOCKED with the install hint. Nothing here imports pandas at module level.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import os
from typing import Any

from tests.common.profiler.verdict import BLOCKED, Finding, Verdict

# The visibility variables are here because a multi-GPU failure is undiagnosable without knowing which devices the
# test exposed to the workload; the hipFile and attach variables because a hipFile or attach failure is undiagnosable
# without them. One list for every suite: a variable a suite never sets is simply left out of its report.
IMPORTANT_ENV_KEYS = (
    "ROCM_PATH",
    "PATH",
    "LD_LIBRARY_PATH",
    "HIP_DEVICE_LIB_PATH",
    "ROCM_DEVICE_LIB_PATH",
    "LD_PRELOAD",
    "HIP_PLATFORM",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "HIPFILE_TEST_DIR",
    "HIPFILE_ALLOW_COMPAT_MODE",
    "ROCP_TOOL_ATTACH",
    "ROCPROF_ATTACH_TOOL_LIBRARY",
)

PANDAS_HINT = "pip install 'pandas>=2.2,<4' (the profiler validators read tables with it)"

# comparison operator name -> symbol used in the failure text (pandas Series method names)
_OP_SYMBOLS = {
    "ge": ">=",
    "gt": ">",
    "le": "<=",
    "lt": "<",
    "eq": "==",
    "ne": "!=",
    "isin": "in",
    "notna": "not null",
    "notnull": "not null",
}


class ValidatorBlockedError(Exception):
    """An input the validator needs is missing (no pandas, output file or trace processor): the verdict is BLOCKED."""


def require_pandas() -> Any:
    """Return the pandas module, or raise :class:`ValidatorBlockedError` with the install hint."""
    try:
        import pandas  # optional dependency, imported on use
    except ImportError as exc:
        raise ValidatorBlockedError(f"pandas is not installed: {PANDAS_HINT}") from exc
    return pandas


def effective_env(
    extra_env: Mapping[str, Any] | None = None, environ: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """The environment a command would see, filtered to :data:`IMPORTANT_ENV_KEYS` (for failure diagnostics).

    *extra_env* overrides *environ* (default ``os.environ``); string values with ``$`` are shell-expanded, as the shell
    would expand them when the command runs.
    """
    merged: dict[str, Any] = dict(os.environ if environ is None else environ)
    for key, value in (extra_env or {}).items():
        merged[key] = os.path.expandvars(value) if isinstance(value, str) and "$" in value else value
    return {k: merged[k] for k in IMPORTANT_ENV_KEYS if k in merged}


# Aggregate options rocprofv3 expands itself, and the plain options they stand for (the --sys-trace and
# --runtime-trace branches of $ROCM_PATH/bin/rocprofv3). hipfile-trace is in both expansions; a workload that makes no
# hipFile call produces an empty domain, which is why a validator treats it as optional data.
_SYS_TRACE_MEMBERS = (
    "marker-trace",
    "rccl-trace",
    "rocdecode-trace",
    "rocjpeg-trace",
    "memory-copy-trace",
    "memory-allocation-trace",
    "scratch-memory-trace",
    "kernel-trace",
    "hipfile-trace",
)


def options_to_validate(option_keys: Iterable[str]) -> list[str]:
    """The options whose output a validator must find, after rocprofv3's own aggregation is applied.

    - ``hip-compiler-trace`` + ``hip-runtime-trace`` -> ``hip-trace``
    - ``hsa-core-trace`` + ``hsa-amd-trace`` -> ``hsa-trace``
    - ``sys-trace`` -> ``hip-trace``, ``hsa-trace`` and the members of :data:`_SYS_TRACE_MEMBERS`
    - ``runtime-trace`` -> ``hip-runtime-trace`` and the same members (no compiler trace, no hsa trace)

    Order of first appearance is kept and nothing is listed twice.
    """
    options = list(option_keys)

    def append(option: str) -> None:
        if option not in options:
            options.append(option)

    has = set(options)
    if {"hip-compiler-trace", "hip-runtime-trace"} <= has:
        options.remove("hip-compiler-trace")
        options.remove("hip-runtime-trace")
        append("hip-trace")
    if {"hsa-core-trace", "hsa-amd-trace"} <= has:
        options.remove("hsa-core-trace")
        options.remove("hsa-amd-trace")
        append("hsa-trace")
    if "sys-trace" in has:
        options.remove("sys-trace")
        append("hip-trace")
        append("hsa-trace")
    if "runtime-trace" in has:
        options.remove("runtime-trace")
        append("hip-runtime-trace")
    if has & {"sys-trace", "runtime-trace"}:
        for member in _SYS_TRACE_MEMBERS:
            append(member)
    return options


@dataclass
class FailureReport:
    """What a failed command leaves for the reader: phase, command, directory, environment, exit status, output tail.

    Tool-agnostic (rocprofv3, rocprof-sys-*, rocprof-compute or the workload alone). ``format_report`` is the text that
    goes into a Finding's detail, so a failure reads the same in every suite.
    """

    phase: str
    command: str = ""
    cwd: str = ""
    env: dict[str, Any] = field(default_factory=dict)
    return_code: int | None = None
    output_tail: str = ""
    errors: list[str] = field(default_factory=list)

    @classmethod
    def from_run(
        cls,
        phase: str,
        command: str,
        return_code: int | None,
        output: str = "",
        *,
        cwd: str = "",
        env: Mapping[str, Any] | None = None,
        tail_chars: int = 500,
    ) -> FailureReport:
        """A report of one finished command: *env* is filtered to :data:`IMPORTANT_ENV_KEYS` (overlaid on the process
        environment), the output is cut to its last *tail_chars* characters."""
        return cls(
            phase=phase,
            command=command,
            cwd=cwd,
            env=effective_env(env),
            return_code=return_code,
            output_tail=(output or "")[-tail_chars:],
        )

    def add_error(self, message: str) -> None:
        self.errors.append(message)

    @staticmethod
    def summarize_errors(errors: Sequence[str]) -> str:
        """The first error, with the count of the others."""
        if not errors:
            return ""
        return f"{errors[0]} (+{len(errors) - 1} more)" if len(errors) > 1 else errors[0]

    def format_report(self) -> str:
        lines = [f"Phase: {self.phase}"]
        if self.command:
            lines.append(f"Command: {self.command}")
        if self.cwd:
            lines.append(f"Cwd: {self.cwd}")
        if self.env:
            lines.append("Env: " + ", ".join(f"{k}={v}" for k, v in self.env.items()))
        if self.return_code is not None:
            lines.append(f"Exit code: {self.return_code}")
        if self.output_tail:
            lines.append("Output (last lines):")
            lines.extend(f"  | {line}" for line in self.output_tail.splitlines())
        if self.errors:
            lines.append("Errors:")
            lines.extend(f"  - {err}" for err in self.errors)
        return "\n".join(lines)

    def finding(self, where: str, check: str = "command exit", known: str | None = None) -> Finding:
        """The report as a Finding (detail = the formatted report)."""
        return Finding(where, check, self.format_report(), known)


class Checks:
    """Collector of one validation pass: counts passes, records each failure as a Finding.

    ``where`` names the checked output (file or run). Use :meth:`option` to set the rocprofv3 option under which the
    next checks run (it prefixes the check name), then :meth:`check` / :meth:`check_field`. :meth:`verdict` gives the
    result; :meth:`blocked` gives a BLOCKED verdict when an input was missing.
    """

    def __init__(self, where: str, known: Mapping[str, str] | None = None) -> None:
        self.where = where
        self.findings: list[Finding] = []
        self.passed = 0
        self._option = ""
        self._known = dict(known or {})

    def option(self, name: str) -> Checks:
        """Prefix the following checks with *name* (an option or section); returns self."""
        self._option = name
        return self

    def _label(self, name: str) -> str:
        return f"{self._option} > {name}" if self._option else name

    def check(self, name: str, passed: bool, detail: str = "", known: str | None = None) -> bool:
        """Record one check. *known*: the known-defect key a failure of this check shows (None: a new finding)."""
        if passed:
            self.passed += 1
            return True
        if known is not None and known not in self._known:
            raise KeyError(f"check {name!r}: known-defect key {known!r} is not in this validator's table")
        self.findings.append(Finding(self.where, self._label(name), detail, known))
        return False

    def check_field(
        self,
        name: str,
        series: Any,
        op: Callable[..., Any],
        value: Any = None,
        description: str | None = None,
        known: str | None = None,
    ) -> bool:
        """Check a pandas Series with a boolean mask; ``mask.all()`` passes.

        Two forms: *op* is a Series method and *value* its argument (``pd.Series.ge, 0``: the text is generated), or
        *op* is a function of the series returning the mask and *description* says what was expected.
        """
        try:
            if description is not None:
                mask, desc = op(series), description
            else:
                symbol = _OP_SYMBOLS.get(getattr(op, "__name__", ""), getattr(op, "__name__", ""))
                mask = op(series, value) if value is not None else op(series)
                desc = f"{symbol} {value}" if value is not None else symbol
            if bool(mask.all()):
                self.passed += 1
                return True
            failing = int((~mask).sum())
            sample = series[~mask].head(3).tolist()
            detail = f"expected {desc}, but {failing} row(s) failed. Sample values: {sample}"
            return self.check(name, False, detail, known)
        except Exception as exc:  # a broken check is a finding, not a crash of the validator
            return self.check(name, False, f"check raised {type(exc).__name__}: {exc}", known)

    def execution_failed(self, report: FailureReport, check: str = "command exit", known: str | None = None) -> bool:
        """Record a failed command (always a failure) with its report as the evidence; returns False."""
        if known is not None and known not in self._known:
            raise KeyError(f"check {check!r}: known-defect key {known!r} is not in this validator's table")
        self.findings.append(report.finding(self.where, self._label(check), known))
        return False

    def verdict(self, **kw: Any) -> Verdict:
        """PASS without findings, FAIL with them; *kw* goes to the Verdict (reason, evidence, metrics)."""
        kw.setdefault("evidence", {})["checks_passed"] = self.passed
        return Verdict.from_findings(self.findings, **kw)

    def blocked(self, reason: str) -> Verdict:
        """The validation could not run: BLOCKED with *reason* (the findings so far are kept)."""
        return Verdict(BLOCKED, reason=reason, findings=list(self.findings))
